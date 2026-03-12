#!/usr/bin/env bash
set -euo pipefail

DEFAULT_PYTHON_BIN="python"
if [[ -x "/home/aurelian/anaconda3/bin/python" ]]; then
  DEFAULT_PYTHON_BIN="/home/aurelian/anaconda3/bin/python"
fi
PYTHON_BIN="${PYTHON_BIN:-${DEFAULT_PYTHON_BIN}}"
ENTRYPOINT="eeg_audio_benchmark.bin.run_emotion_baseline"
HF_ROOT="${HF_ROOT:-data/hf_eeg_audio}"
EVENTS_RELABELLED="${EVENTS_RELABELLED:-${HF_ROOT}/events_relabelled.csv}"
OUT_ROOT="${OUT_ROOT:-out}"
TRIM_RATIO="${TRIM_RATIO:-0.2}"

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
  --trim-ratio "${TRIM_RATIO}"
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

run_exp "${OUT_ROOT}/trainable_arousal_stim_eeg_riemann_mean" \
  --eeg-model riemannfbts \
  --riemann-classifier tslogreg \
  --stim-pooling mean

run_exp "${OUT_ROOT}/trainable_arousal_stim_eeg_riemann_median" \
  --eeg-model riemannfbts \
  --riemann-classifier tslogreg \
  --stim-pooling median

run_exp "${OUT_ROOT}/trainable_arousal_stim_eeg_riemann_trimmed_mean" \
  --eeg-model riemannfbts \
  --riemann-classifier tslogreg \
  --stim-pooling trimmed_mean

run_exp "${OUT_ROOT}/trainable_arousal_stim_eeg_fbcsp_mean" \
  --eeg-model fbcsp_lda \
  --fbcsp-oversample random \
  --stim-pooling mean

run_exp "${OUT_ROOT}/trainable_arousal_stim_eeg_fbcsp_median" \
  --eeg-model fbcsp_lda \
  --fbcsp-oversample random \
  --stim-pooling median

run_exp "${OUT_ROOT}/trainable_arousal_stim_eeg_fbcsp_trimmed_mean" \
  --eeg-model fbcsp_lda \
  --fbcsp-oversample random \
  --stim-pooling trimmed_mean

OUT_ROOT="${OUT_ROOT}" "${PYTHON_BIN}" - <<'PY'
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

out_root = Path(os.environ.get("OUT_ROOT", "out"))
backbones = [
    (
        "riemannfbts",
        out_root / "trainable_arousal_stim_eeg_riemann_mean" / "metrics.csv",
        out_root / "trainable_arousal_stim_eeg_riemann_median" / "metrics.csv",
        out_root / "trainable_arousal_stim_eeg_riemann_trimmed_mean" / "metrics.csv",
    ),
    (
        "fbcsp_lda",
        out_root / "trainable_arousal_stim_eeg_fbcsp_mean" / "metrics.csv",
        out_root / "trainable_arousal_stim_eeg_fbcsp_median" / "metrics.csv",
        out_root / "trainable_arousal_stim_eeg_fbcsp_trimmed_mean" / "metrics.csv",
    ),
]

rows: list[dict[str, object]] = []
for backbone, mean_path, median_path, trimmed_path in backbones:
    mean_df = pd.read_csv(mean_path)[["fold", "accuracy", "macro_f1", "balanced_accuracy"]].rename(
        columns={
            "accuracy": "mean_accuracy",
            "macro_f1": "mean_macro_f1",
            "balanced_accuracy": "mean_balanced_accuracy",
        }
    )
    median_df = pd.read_csv(median_path)[["fold", "accuracy", "macro_f1", "balanced_accuracy"]].rename(
        columns={
            "accuracy": "median_accuracy",
            "macro_f1": "median_macro_f1",
            "balanced_accuracy": "median_balanced_accuracy",
        }
    )
    trimmed_df = pd.read_csv(trimmed_path)[["fold", "accuracy", "macro_f1", "balanced_accuracy"]].rename(
        columns={
            "accuracy": "trimmed_mean_accuracy",
            "macro_f1": "trimmed_mean_macro_f1",
            "balanced_accuracy": "trimmed_mean_balanced_accuracy",
        }
    )

    merged = mean_df.merge(median_df, on="fold", how="inner").merge(trimmed_df, on="fold", how="inner")
    merged["model_backbone"] = backbone
    merged["fold_id"] = merged["fold"].astype(int)
    merged["delta_median_vs_mean_accuracy"] = merged["median_accuracy"] - merged["mean_accuracy"]
    merged["delta_median_vs_mean_macro_f1"] = merged["median_macro_f1"] - merged["mean_macro_f1"]
    merged["delta_median_vs_mean_balanced_accuracy"] = (
        merged["median_balanced_accuracy"] - merged["mean_balanced_accuracy"]
    )
    merged["delta_trimmed_vs_mean_accuracy"] = (
        merged["trimmed_mean_accuracy"] - merged["mean_accuracy"]
    )
    merged["delta_trimmed_vs_mean_macro_f1"] = (
        merged["trimmed_mean_macro_f1"] - merged["mean_macro_f1"]
    )
    merged["delta_trimmed_vs_mean_balanced_accuracy"] = (
        merged["trimmed_mean_balanced_accuracy"] - merged["mean_balanced_accuracy"]
    )

    ordered_cols = [
        "model_backbone",
        "fold_id",
        "mean_accuracy",
        "mean_macro_f1",
        "mean_balanced_accuracy",
        "median_accuracy",
        "median_macro_f1",
        "median_balanced_accuracy",
        "trimmed_mean_accuracy",
        "trimmed_mean_macro_f1",
        "trimmed_mean_balanced_accuracy",
        "delta_median_vs_mean_accuracy",
        "delta_median_vs_mean_macro_f1",
        "delta_median_vs_mean_balanced_accuracy",
        "delta_trimmed_vs_mean_accuracy",
        "delta_trimmed_vs_mean_macro_f1",
        "delta_trimmed_vs_mean_balanced_accuracy",
    ]
    rows.extend(merged[ordered_cols].to_dict(orient="records"))

    summary_row: dict[str, object] = {"model_backbone": backbone, "fold_id": "mean±std"}
    for col in ordered_cols[2:]:
        summary_row[col] = f"{merged[col].mean():.4f}±{merged[col].std(ddof=0):.4f}"
    rows.append(summary_row)

summary = pd.DataFrame(rows)
summary_path = out_root / "pooling_comparison_summary.csv"
summary.to_csv(summary_path, index=False)
print(f"[OK ] wrote {summary_path}")

for backbone in ["riemannfbts", "fbcsp_lda"]:
    sub = summary[(summary["model_backbone"] == backbone) & (summary["fold_id"] != "mean±std")].copy()
    for col in [
        "mean_accuracy",
        "mean_macro_f1",
        "mean_balanced_accuracy",
        "median_accuracy",
        "median_macro_f1",
        "median_balanced_accuracy",
        "trimmed_mean_accuracy",
        "trimmed_mean_macro_f1",
        "trimmed_mean_balanced_accuracy",
        "delta_median_vs_mean_accuracy",
        "delta_median_vs_mean_macro_f1",
        "delta_median_vs_mean_balanced_accuracy",
        "delta_trimmed_vs_mean_accuracy",
        "delta_trimmed_vs_mean_macro_f1",
        "delta_trimmed_vs_mean_balanced_accuracy",
    ]:
        sub[col] = pd.to_numeric(sub[col], errors="coerce")
    print(f"[SUMMARY] backbone={backbone}")
    print(
        "  mean: acc={:.4f}±{:.4f} macro_f1={:.4f}±{:.4f} bal_acc={:.4f}±{:.4f}".format(
            sub["mean_accuracy"].mean(),
            sub["mean_accuracy"].std(ddof=0),
            sub["mean_macro_f1"].mean(),
            sub["mean_macro_f1"].std(ddof=0),
            sub["mean_balanced_accuracy"].mean(),
            sub["mean_balanced_accuracy"].std(ddof=0),
        )
    )
    print(
        "  median: acc={:.4f}±{:.4f} macro_f1={:.4f}±{:.4f} bal_acc={:.4f}±{:.4f}".format(
            sub["median_accuracy"].mean(),
            sub["median_accuracy"].std(ddof=0),
            sub["median_macro_f1"].mean(),
            sub["median_macro_f1"].std(ddof=0),
            sub["median_balanced_accuracy"].mean(),
            sub["median_balanced_accuracy"].std(ddof=0),
        )
    )
    print(
        "  trimmed_mean: acc={:.4f}±{:.4f} macro_f1={:.4f}±{:.4f} bal_acc={:.4f}±{:.4f}".format(
            sub["trimmed_mean_accuracy"].mean(),
            sub["trimmed_mean_accuracy"].std(ddof=0),
            sub["trimmed_mean_macro_f1"].mean(),
            sub["trimmed_mean_macro_f1"].std(ddof=0),
            sub["trimmed_mean_balanced_accuracy"].mean(),
            sub["trimmed_mean_balanced_accuracy"].std(ddof=0),
        )
    )
    print(
        "  delta median-mean: acc={:.4f} macro_f1={:.4f} bal_acc={:.4f}".format(
            sub["delta_median_vs_mean_accuracy"].mean(),
            sub["delta_median_vs_mean_macro_f1"].mean(),
            sub["delta_median_vs_mean_balanced_accuracy"].mean(),
        )
    )
    print(
        "  delta trimmed-mean: acc={:.4f} macro_f1={:.4f} bal_acc={:.4f}".format(
            sub["delta_trimmed_vs_mean_accuracy"].mean(),
            sub["delta_trimmed_vs_mean_macro_f1"].mean(),
            sub["delta_trimmed_vs_mean_balanced_accuracy"].mean(),
        )
    )
PY

echo "[DONE] pooling comparison summary: ${OUT_ROOT}/pooling_comparison_summary.csv"
