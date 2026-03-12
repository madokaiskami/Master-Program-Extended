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
RUN_OPTIONAL_FBCSP_DEEPSETS="${RUN_OPTIONAL_FBCSP_DEEPSETS:-0}"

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
  --optimize-threshold 1
  --threshold-metric balanced_accuracy
)

run_exp() {
  local out_dir="$1"
  shift
  echo "[RUN ] ${out_dir}"
  "${PYTHON_BIN}" -m "${ENTRYPOINT}" \
    "${COMMON_ARGS[@]}" \
    "$@" \
    --out "${out_dir}"
}

run_exp "${OUT_ROOT}/trainable_arousal_stim_riemann_linear" \
  --train-level stimulus \
  --eeg-model riemannfbts \
  --riemann-classifier tslogreg \
  --stim-pooling mean \
  --stim-classifier linear \
  --eeg-dl-model none

run_exp "${OUT_ROOT}/trainable_arousal_stim_riemann_mlp" \
  --train-level stimulus \
  --eeg-model riemannfbts \
  --riemann-classifier tslogreg \
  --stim-pooling mean \
  --stim-classifier mlp \
  --eeg-dl-model none

run_exp "${OUT_ROOT}/trainable_arousal_stim_fbcsp_linear" \
  --train-level stimulus \
  --eeg-model fbcsp_lda \
  --fbcsp-oversample random \
  --stim-pooling mean \
  --stim-classifier linear \
  --eeg-dl-model none

run_exp "${OUT_ROOT}/trainable_arousal_stim_fbcsp_mlp" \
  --train-level stimulus \
  --eeg-model fbcsp_lda \
  --fbcsp-oversample random \
  --stim-pooling mean \
  --stim-classifier mlp \
  --eeg-dl-model none

run_exp "${OUT_ROOT}/trainable_arousal_eegnet" \
  --train-level row \
  --eeg-model riemannfbts \
  --eeg-dl-model eegnet \
  --eegnet-input raw

run_exp "${OUT_ROOT}/trainable_arousal_deepsets_riemann" \
  --train-level stimulus \
  --eeg-model riemannfbts \
  --eeg-dl-model deepsets \
  --set-pooling mean

if [[ "${RUN_OPTIONAL_FBCSP_DEEPSETS}" == "1" ]]; then
  run_exp "${OUT_ROOT}/trainable_arousal_deepsets_fbcsp" \
    --train-level stimulus \
    --eeg-model fbcsp_lda \
    --fbcsp-oversample random \
    --eeg-dl-model deepsets \
    --set-pooling mean
fi

OUT_ROOT="${OUT_ROOT}" RUN_OPTIONAL_FBCSP_DEEPSETS="${RUN_OPTIONAL_FBCSP_DEEPSETS}" "${PYTHON_BIN}" - <<'PY'
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

out_root = Path(os.environ.get("OUT_ROOT", "out"))
run_optional = os.environ.get("RUN_OPTIONAL_FBCSP_DEEPSETS", "0") == "1"

runs = [
    ("trainable_arousal_stim_riemann_linear", out_root / "trainable_arousal_stim_riemann_linear" / "metrics.csv"),
    ("trainable_arousal_stim_riemann_mlp", out_root / "trainable_arousal_stim_riemann_mlp" / "metrics.csv"),
    ("trainable_arousal_stim_fbcsp_linear", out_root / "trainable_arousal_stim_fbcsp_linear" / "metrics.csv"),
    ("trainable_arousal_stim_fbcsp_mlp", out_root / "trainable_arousal_stim_fbcsp_mlp" / "metrics.csv"),
    ("trainable_arousal_eegnet", out_root / "trainable_arousal_eegnet" / "metrics.csv"),
    ("trainable_arousal_deepsets_riemann", out_root / "trainable_arousal_deepsets_riemann" / "metrics.csv"),
]
if run_optional:
    runs.append(
        ("trainable_arousal_deepsets_fbcsp", out_root / "trainable_arousal_deepsets_fbcsp" / "metrics.csv")
    )

rows: list[dict[str, object]] = []
for model_name, metrics_path in runs:
    if not metrics_path.exists():
        raise FileNotFoundError(f"Missing metrics.csv for {model_name}: {metrics_path}")
    df = pd.read_csv(metrics_path)
    needed = ["fold", "accuracy", "macro_f1", "balanced_accuracy"]
    missing = [col for col in needed if col not in df.columns]
    if missing:
        raise ValueError(f"{metrics_path} missing columns: {missing}")
    fold_df = df[needed].copy()
    fold_df["model_name"] = model_name
    fold_df.rename(columns={"fold": "fold_id"}, inplace=True)
    rows.extend(fold_df[["model_name", "fold_id", "accuracy", "macro_f1", "balanced_accuracy"]].to_dict(orient="records"))

    summary = {
        "model_name": model_name,
        "fold_id": "mean±std",
        "accuracy": f"{fold_df['accuracy'].mean():.4f}±{fold_df['accuracy'].std(ddof=0):.4f}",
        "macro_f1": f"{fold_df['macro_f1'].mean():.4f}±{fold_df['macro_f1'].std(ddof=0):.4f}",
        "balanced_accuracy": f"{fold_df['balanced_accuracy'].mean():.4f}±{fold_df['balanced_accuracy'].std(ddof=0):.4f}",
    }
    rows.append(summary)

summary_df = pd.DataFrame(rows)
summary_path = out_root / "dl_comparison_summary.csv"
summary_df.to_csv(summary_path, index=False)
print(f"[OK ] wrote {summary_path}")

for model_name, metrics_path in runs:
    df = pd.read_csv(metrics_path)
    print(
        "[SUMMARY] {} acc={:.4f}±{:.4f} macro_f1={:.4f}±{:.4f} bal_acc={:.4f}±{:.4f}".format(
            model_name,
            df["accuracy"].mean(),
            df["accuracy"].std(ddof=0),
            df["macro_f1"].mean(),
            df["macro_f1"].std(ddof=0),
            df["balanced_accuracy"].mean(),
            df["balanced_accuracy"].std(ddof=0),
        )
    )
PY

echo "trainable_arousal DL comparison reruns completed."
