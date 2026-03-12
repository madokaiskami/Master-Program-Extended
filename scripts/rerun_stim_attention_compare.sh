#!/usr/bin/env bash
set -euo pipefail

# Avoid OpenMP shared-memory initialization issues in restricted environments.
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export NUMEXPR_MAX_THREADS=1
export KMP_USE_SHM=FALSE
export KMP_AFFINITY=disabled
export KMP_DUPLICATE_LIB_OK=TRUE

PYTHON_BIN="${PYTHON_BIN:-python}"
ENTRYPOINT="eeg_audio_benchmark.bin.run_emotion_baseline"
HF_ROOT="${HF_ROOT:-data/hf_eeg_audio}"
EVENTS_RELABELLED="${EVENTS_RELABELLED:-${HF_ROOT}/events_relabelled.csv}"
OUT_ROOT="${OUT_ROOT:-out}"

if [[ ! -f "${EVENTS_RELABELLED}" ]]; then
  echo "[ERROR] Missing relabelled events file: ${EVENTS_RELABELLED}"
  exit 1
fi

COMMON_ARGS=(
  --events-csv "${EVENTS_RELABELLED}"
  --eeg-root "${HF_ROOT}"
  --label-column trainable_arousal
  --drop-empty-labels 1
  --task-type auto
  --cv-group-by stim_id
  --n-splits 5
  --class-weight balanced
  --target quadrant
  --model riemann
  --train-level stimulus
  --optimize-threshold 1
  --threshold-metric balanced_accuracy
)

run_exp() {
  local out_dir="$1"
  shift
  echo "[RUN ] ${out_dir}"
  OMP_NUM_THREADS=1 \
  MKL_NUM_THREADS=1 \
  OPENBLAS_NUM_THREADS=1 \
  NUMEXPR_NUM_THREADS=1 \
  NUMEXPR_MAX_THREADS=1 \
  KMP_USE_SHM=FALSE \
  KMP_AFFINITY=disabled \
  KMP_DUPLICATE_LIB_OK=TRUE \
  "${PYTHON_BIN}" -m "${ENTRYPOINT}" \
    "${COMMON_ARGS[@]}" \
    "$@" \
    --out "${out_dir}"
}

RIEMANN_MEAN_DIR="${OUT_ROOT}/trainable_arousal_stim_eeg_riemann_mean"
RIEMANN_ATTN_DIR="${OUT_ROOT}/trainable_arousal_stim_eeg_riemann_attention"
FBCSP_MEAN_DIR="${OUT_ROOT}/trainable_arousal_stim_eeg_fbcsp_mean"
FBCSP_ATTN_DIR="${OUT_ROOT}/trainable_arousal_stim_eeg_fbcsp_attention"

run_exp "${RIEMANN_MEAN_DIR}" \
  --eeg-model riemannfbts \
  --riemann-classifier tslogreg \
  --stim-pooling mean

run_exp "${RIEMANN_ATTN_DIR}" \
  --eeg-model riemannfbts \
  --riemann-classifier tslogreg \
  --stim-pooling attention

run_exp "${FBCSP_MEAN_DIR}" \
  --eeg-model fbcsp_lda \
  --fbcsp-oversample random \
  --stim-pooling mean

run_exp "${FBCSP_ATTN_DIR}" \
  --eeg-model fbcsp_lda \
  --fbcsp-oversample random \
  --stim-pooling attention

SUMMARY_PATH="${OUT_ROOT}/pooling_comparison_summary.csv"
"${PYTHON_BIN}" - <<'PY'
from __future__ import annotations

import os
from pathlib import Path
import pandas as pd

out_root = Path(os.environ.get("OUT_ROOT", "out"))
configs = [
    (
        "riemannfbts",
        out_root / "trainable_arousal_stim_eeg_riemann_mean" / "metrics.csv",
        out_root / "trainable_arousal_stim_eeg_riemann_attention" / "metrics.csv",
    ),
    (
        "fbcsp_lda",
        out_root / "trainable_arousal_stim_eeg_fbcsp_mean" / "metrics.csv",
        out_root / "trainable_arousal_stim_eeg_fbcsp_attention" / "metrics.csv",
    ),
]

rows: list[dict[str, object]] = []
for backbone, mean_path, attn_path in configs:
    mean_df = pd.read_csv(mean_path)
    attn_df = pd.read_csv(attn_path)
    keep_cols = ["fold", "accuracy", "macro_f1", "balanced_accuracy"]
    mean_df = mean_df[keep_cols].rename(
        columns={
            "accuracy": "mean_pooling_accuracy",
            "macro_f1": "mean_pooling_macro_f1",
            "balanced_accuracy": "mean_pooling_balanced_accuracy",
        }
    )
    attn_df = attn_df[keep_cols].rename(
        columns={
            "accuracy": "attention_pooling_accuracy",
            "macro_f1": "attention_pooling_macro_f1",
            "balanced_accuracy": "attention_pooling_balanced_accuracy",
        }
    )
    merged = mean_df.merge(attn_df, on="fold", how="inner")
    merged["model_backbone"] = backbone
    merged["fold_id"] = merged["fold"].astype(int)
    merged["delta_accuracy"] = (
        merged["attention_pooling_accuracy"] - merged["mean_pooling_accuracy"]
    )
    merged["delta_macro_f1"] = (
        merged["attention_pooling_macro_f1"] - merged["mean_pooling_macro_f1"]
    )
    merged["delta_balanced_accuracy"] = (
        merged["attention_pooling_balanced_accuracy"]
        - merged["mean_pooling_balanced_accuracy"]
    )
    rows.extend(
        merged[
            [
                "model_backbone",
                "fold_id",
                "mean_pooling_accuracy",
                "mean_pooling_macro_f1",
                "mean_pooling_balanced_accuracy",
                "attention_pooling_accuracy",
                "attention_pooling_macro_f1",
                "attention_pooling_balanced_accuracy",
                "delta_accuracy",
                "delta_macro_f1",
                "delta_balanced_accuracy",
            ]
        ].to_dict(orient="records")
    )

    summary_row = {
        "model_backbone": backbone,
        "fold_id": "mean±std",
    }
    for col in [
        "mean_pooling_accuracy",
        "mean_pooling_macro_f1",
        "mean_pooling_balanced_accuracy",
        "attention_pooling_accuracy",
        "attention_pooling_macro_f1",
        "attention_pooling_balanced_accuracy",
        "delta_accuracy",
        "delta_macro_f1",
        "delta_balanced_accuracy",
    ]:
        summary_row[col] = f"{merged[col].mean():.4f}±{merged[col].std(ddof=0):.4f}"
    rows.append(summary_row)

summary = pd.DataFrame(rows)
summary_path = out_root / "pooling_comparison_summary.csv"
summary.to_csv(summary_path, index=False)
print(f"[OK ] wrote {summary_path}")
PY

echo "[DONE] pooling comparison summary: ${SUMMARY_PATH}"
