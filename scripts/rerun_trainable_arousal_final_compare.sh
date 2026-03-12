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
RUN_CNN_TCN="${RUN_CNN_TCN:-0}"

if [[ ! -f "${EVENTS_RELABELLED}" ]]; then
  echo "[ERROR] Missing relabelled events file: ${EVENTS_RELABELLED}"
  exit 1
fi

echo "[INFO] Graph baseline skipped in this round: current pipeline is optimized for strict, low-risk feature/CNN comparisons without stable channel-graph construction."

COMMON_ARGS=(
  --events-csv "${EVENTS_RELABELLED}"
  --eeg-root "${HF_ROOT}"
  --label-column trainable_arousal
  --drop-empty-labels 1
  --task-type auto
  --cv-group-by stim_id
  --n-splits 5
  --seed 7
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

run_exp "${OUT_ROOT}/stim_eeg_riemann_mean_linear" \
  --train-level stimulus \
  --eeg-model riemannfbts \
  --riemann-classifier tslogreg \
  --stim-pooling mean \
  --stim-classifier linear \
  --stim-enhancer none \
  --eeg-dl-model none

run_exp "${OUT_ROOT}/stim_eeg_riemann_mean_enhanced" \
  --train-level stimulus \
  --eeg-model riemannfbts \
  --riemann-classifier tslogreg \
  --stim-pooling mean \
  --stim-classifier linear \
  --stim-enhancer channel_gate \
  --enhancer-hidden-dim 32 \
  --enhancer-dropout 0.1 \
  --eeg-dl-model none

run_exp "${OUT_ROOT}/stim_eeg_fbcsp_mean_mlp" \
  --train-level stimulus \
  --eeg-model fbcsp_lda \
  --fbcsp-oversample random \
  --stim-pooling mean \
  --stim-classifier mlp \
  --eeg-dl-model none

run_exp "${OUT_ROOT}/trainable_arousal_cnn_gru" \
  --train-level row \
  --eeg-model riemannfbts \
  --eeg-dl-model cnn_gru \
  --batch-size 8 \
  --dl-hidden-dim 64 \
  --dl-dropout 0.25 \
  --dl-epochs 80 \
  --dl-lr 1e-3 \
  --dl-weight-decay 1e-4 \
  --dl-patience 12

if [[ "${RUN_CNN_TCN}" == "1" ]]; then
  run_exp "${OUT_ROOT}/trainable_arousal_cnn_tcn" \
    --train-level row \
    --eeg-model riemannfbts \
    --eeg-dl-model cnn_tcn \
    --batch-size 8 \
    --dl-hidden-dim 64 \
    --dl-dropout 0.25 \
    --dl-epochs 80 \
    --dl-lr 1e-3 \
    --dl-weight-decay 1e-4 \
    --dl-patience 12
fi

OUT_ROOT="${OUT_ROOT}" RUN_CNN_TCN="${RUN_CNN_TCN}" "${PYTHON_BIN}" - <<'PY'
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

out_root = Path(os.environ.get("OUT_ROOT", "out"))
run_cnn_tcn = os.environ.get("RUN_CNN_TCN", "0") == "1"

riemann_linear = "stim_eeg_riemann_mean_linear"
riemann_enhanced = "stim_eeg_riemann_mean_enhanced"
fbcsp_mlp = "stim_eeg_fbcsp_mean_mlp"
cnn_gru = "trainable_arousal_cnn_gru"
cnn_tcn = "trainable_arousal_cnn_tcn"


def _assert_no_overlap(run_name: str) -> None:
    overlap_path = out_root / run_name / "cv_stim_overlap.csv"
    if not overlap_path.exists():
        raise FileNotFoundError(f"Missing cv_stim_overlap.csv for {run_name}: {overlap_path}")
    overlap_df = pd.read_csv(overlap_path)
    if overlap_df.empty:
        raise ValueError(f"{run_name} cv_stim_overlap.csv is empty")
    max_overlap = float(overlap_df["stim_overlap_ratio"].max())
    if max_overlap > 0.0:
        raise RuntimeError(f"{run_name} has leakage: max_overlap={max_overlap:.6f}")


def _load_fold_table(run_name: str) -> pd.DataFrame:
    metrics_path = out_root / run_name / "metrics.csv"
    if not metrics_path.exists():
        raise FileNotFoundError(f"Missing metrics.csv for {run_name}: {metrics_path}")
    metrics_df = pd.read_csv(metrics_path)
    required = ["fold", "accuracy", "macro_f1", "balanced_accuracy"]
    missing = [col for col in required if col not in metrics_df.columns]
    if missing:
        raise ValueError(f"{metrics_path} missing columns: {missing}")

    per_class_candidates = sorted((out_root / run_name).glob("per_class_report_*.csv"))
    if not per_class_candidates:
        raise FileNotFoundError(f"Missing per_class_report_*.csv for {run_name}")
    per_class_df = pd.read_csv(per_class_candidates[0])
    recall_pivot = (
        per_class_df.loc[per_class_df["label"].isin(["HIGH_A", "LOW_A"]), ["fold", "label", "recall"]]
        .pivot_table(index="fold", columns="label", values="recall", aggfunc="mean")
        .reset_index()
    )
    for col in ["HIGH_A", "LOW_A"]:
        if col not in recall_pivot.columns:
            recall_pivot[col] = np.nan

    merged = metrics_df.merge(recall_pivot, on="fold", how="left")
    merged = merged.rename(
        columns={
            "fold": "fold_id",
            "HIGH_A": "recall_HIGH_A",
            "LOW_A": "recall_LOW_A",
        }
    )
    merged["model_name"] = run_name
    return merged[
        [
            "model_name",
            "fold_id",
            "accuracy",
            "macro_f1",
            "balanced_accuracy",
            "recall_HIGH_A",
            "recall_LOW_A",
        ]
    ].copy()


def _summary_mean_std(df: pd.DataFrame, model_name: str) -> dict[str, object]:
    metrics = ["accuracy", "macro_f1", "balanced_accuracy", "recall_HIGH_A", "recall_LOW_A"]
    row: dict[str, object] = {
        "model_name": model_name,
        "summary_type": "mean±std",
    }
    for metric in metrics:
        values = pd.to_numeric(df[metric], errors="coerce").to_numpy(dtype=float)
        row[metric] = f"{np.nanmean(values):.4f}±{np.nanstd(values, ddof=0):.4f}"
    return row


for run in [riemann_linear, riemann_enhanced, fbcsp_mlp, cnn_gru]:
    _assert_no_overlap(run)
if run_cnn_tcn:
    _assert_no_overlap(cnn_tcn)

head_linear_df = _load_fold_table(riemann_linear)
head_fbcsp_df = _load_fold_table(fbcsp_mlp)
head_to_head_df = pd.concat([head_linear_df, head_fbcsp_df], axis=0, ignore_index=True)
head_to_head_path = out_root / "final_eeg_head_to_head_comparison.csv"
head_to_head_df.to_csv(head_to_head_path, index=False)

summary_rows: list[dict[str, object]] = [
    _summary_mean_std(head_linear_df, riemann_linear),
    _summary_mean_std(head_fbcsp_df, fbcsp_mlp),
]
metrics = ["accuracy", "macro_f1", "balanced_accuracy", "recall_HIGH_A", "recall_LOW_A"]
delta_row: dict[str, object] = {
    "model_name": "delta_fbcsp_mlp_minus_riemann_linear",
    "summary_type": "delta",
}
for metric in metrics:
    delta_row[metric] = float(
        pd.to_numeric(head_fbcsp_df[metric], errors="coerce").mean()
        - pd.to_numeric(head_linear_df[metric], errors="coerce").mean()
    )
summary_rows.append(delta_row)
summary_df = pd.DataFrame(summary_rows)
summary_path = out_root / "final_eeg_head_to_head_summary.csv"
summary_df.to_csv(summary_path, index=False)

enh_base_df = _load_fold_table(riemann_linear)
enh_new_df = _load_fold_table(riemann_enhanced)
enh_cmp = enh_base_df.merge(
    enh_new_df,
    on="fold_id",
    how="inner",
    suffixes=("_baseline", "_enhanced"),
)
for metric in ["accuracy", "macro_f1", "balanced_accuracy"]:
    enh_cmp[f"delta_{metric}"] = enh_cmp[f"{metric}_enhanced"] - enh_cmp[f"{metric}_baseline"]
enhancer_cmp_path = out_root / "riemann_enhancer_comparison.csv"
enh_cmp[
    [
        "fold_id",
        "model_name_baseline",
        "model_name_enhanced",
        "accuracy_baseline",
        "accuracy_enhanced",
        "delta_accuracy",
        "macro_f1_baseline",
        "macro_f1_enhanced",
        "delta_macro_f1",
        "balanced_accuracy_baseline",
        "balanced_accuracy_enhanced",
        "delta_balanced_accuracy",
    ]
].to_csv(enhancer_cmp_path, index=False)

dl_tables = [
    _load_fold_table(riemann_linear),
    _load_fold_table(fbcsp_mlp),
    _load_fold_table(cnn_gru),
]
if run_cnn_tcn and (out_root / cnn_tcn / "metrics.csv").exists():
    dl_tables.append(_load_fold_table(cnn_tcn))
dl_df = pd.concat(dl_tables, axis=0, ignore_index=True)

summary_append: list[pd.DataFrame] = []
for model_name, model_df in dl_df.groupby("model_name", dropna=False):
    row = _summary_mean_std(model_df, str(model_name))
    summary_append.append(pd.DataFrame([{
        "model_name": row["model_name"],
        "fold_id": "mean±std",
        "accuracy": row["accuracy"],
        "macro_f1": row["macro_f1"],
        "balanced_accuracy": row["balanced_accuracy"],
        "recall_HIGH_A": row["recall_HIGH_A"],
        "recall_LOW_A": row["recall_LOW_A"],
    }]))
dl_with_summary = pd.concat([dl_df] + summary_append, axis=0, ignore_index=True)
dl_compare_path = out_root / "dl_vs_feature_baselines.csv"
dl_with_summary.to_csv(dl_compare_path, index=False)

print(f"[OK ] wrote {head_to_head_path}")
print(f"[OK ] wrote {summary_path}")
print(f"[OK ] wrote {enhancer_cmp_path}")
print(f"[OK ] wrote {dl_compare_path}")
PY

echo "trainable_arousal final comparison reruns completed."
