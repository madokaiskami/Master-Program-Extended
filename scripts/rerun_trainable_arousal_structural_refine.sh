#!/usr/bin/env bash
set -u -o pipefail

# Avoid OpenMP shared-memory initialization issues in restricted environments.
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export NUMEXPR_MAX_THREADS=1
export KMP_USE_SHM=0
export KMP_AFFINITY=disabled
export KMP_DUPLICATE_LIB_OK=TRUE
export KMP_INIT_AT_FORK=FALSE

PYTHON_BIN="${PYTHON_BIN:-python}"
ENTRYPOINT="eeg_audio_benchmark.bin.run_emotion_baseline"
HF_ROOT="${HF_ROOT:-data/hf_eeg_audio}"
EVENTS_RELABELLED="${EVENTS_RELABELLED:-${HF_ROOT}/events_relabelled.csv}"
OUT_ROOT="${OUT_ROOT:-out}"
RUN_GRAPH_BASELINE="${RUN_GRAPH_BASELINE:-0}"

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
  --seed 7
  --class-weight balanced
  --target quadrant
  --model riemann
  --optimize-threshold 1
  --threshold-metric balanced_accuracy
)

declare -a FAILED_RUNS=()

run_exp() {
  local out_dir="$1"
  shift
  echo "[RUN ] ${out_dir}"
  if ! OMP_NUM_THREADS=1 \
      MKL_NUM_THREADS=1 \
      OPENBLAS_NUM_THREADS=1 \
      NUMEXPR_NUM_THREADS=1 \
      NUMEXPR_MAX_THREADS=1 \
      KMP_USE_SHM=0 \
      KMP_AFFINITY=disabled \
      KMP_DUPLICATE_LIB_OK=TRUE \
      KMP_INIT_AT_FORK=FALSE \
      "${PYTHON_BIN}" -m "${ENTRYPOINT}" \
      "${COMMON_ARGS[@]}" \
      "$@" \
      --out "${out_dir}"; then
    echo "[FAIL] ${out_dir}"
    FAILED_RUNS+=("${out_dir}")
  fi
}

run_exp "${OUT_ROOT}/stim_eeg_riemann_mean_linear" \
  --train-level stimulus \
  --eeg-model riemannfbts \
  --riemann-classifier tslogreg \
  --stim-pooling mean \
  --stim-classifier linear \
  --stim-enhancer none \
  --eeg-dl-model none

run_exp "${OUT_ROOT}/stim_eeg_fbcsp_mean_old_mlp" \
  --train-level stimulus \
  --eeg-model fbcsp_lda \
  --fbcsp-oversample random \
  --stim-pooling mean \
  --stim-classifier mlp \
  --fbcsp-head mlp \
  --loss-type ce \
  --class-balance none \
  --eeg-dl-model none

run_exp "${OUT_ROOT}/stim_eeg_fbcsp_bottleneck_mlp" \
  --train-level stimulus \
  --eeg-model fbcsp_lda \
  --fbcsp-oversample random \
  --stim-pooling mean \
  --fbcsp-head bottleneck_mlp \
  --fbcsp-bottleneck-dim 32 \
  --fbcsp-dropout 0.2 \
  --loss-type ce \
  --class-balance none \
  --eeg-dl-model none

run_exp "${OUT_ROOT}/stim_eeg_fbcsp_gated_mlp" \
  --train-level stimulus \
  --eeg-model fbcsp_lda \
  --fbcsp-oversample random \
  --stim-pooling mean \
  --fbcsp-head gated_mlp \
  --fbcsp-dropout 0.2 \
  --loss-type ce \
  --class-balance none \
  --eeg-dl-model none

run_exp "${OUT_ROOT}/stim_eeg_fbcsp_class_balanced_head" \
  --train-level stimulus \
  --eeg-model fbcsp_lda \
  --fbcsp-oversample random \
  --stim-pooling mean \
  --fbcsp-head mlp \
  --loss-type focal \
  --focal-gamma 2.0 \
  --class-balance effective_num \
  --eeg-dl-model none

run_exp "${OUT_ROOT}/trainable_arousal_cnn_tcn" \
  --train-level row \
  --eeg-model riemannfbts \
  --eeg-dl-model cnn_tcn \
  --batch-size 8 \
  --tcn-hidden-dim 64 \
  --tcn-dropout 0.25 \
  --tcn-epochs 80 \
  --tcn-lr 1e-3 \
  --tcn-weight-decay 1e-4 \
  --tcn-patience 12

if [[ "${RUN_GRAPH_BASELINE}" == "1" ]]; then
  echo "[WARN] Graph baseline requested but skipped: current pipeline does not expose a stable channel-topology tensor interface for strict low-risk GCN/GAT without structural refactor."
else
  echo "[INFO] Graph baseline skipped in this round (RUN_GRAPH_BASELINE=0)."
fi

if [[ "${#FAILED_RUNS[@]}" -gt 0 ]]; then
  echo "[WARN] Some runs failed and will be excluded from comparison:"
  printf '  - %s\n' "${FAILED_RUNS[@]}"
fi

FAILED_RUNS_CSV="$(IFS=,; echo "${FAILED_RUNS[*]:-}")"
OUT_ROOT="${OUT_ROOT}" FAILED_RUNS="${FAILED_RUNS_CSV}" RUN_GRAPH_BASELINE="${RUN_GRAPH_BASELINE}" "${PYTHON_BIN}" - <<'PY'
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

out_root = Path(os.environ.get("OUT_ROOT", "out"))
failed_runs = {item for item in os.environ.get("FAILED_RUNS", "").split(",") if item}
run_graph_baseline = os.environ.get("RUN_GRAPH_BASELINE", "0") == "1"

riemann_linear = "stim_eeg_riemann_mean_linear"
fbcsp_old_mlp = "stim_eeg_fbcsp_mean_old_mlp"
fbcsp_bottleneck = "stim_eeg_fbcsp_bottleneck_mlp"
fbcsp_gated = "stim_eeg_fbcsp_gated_mlp"
fbcsp_balanced = "stim_eeg_fbcsp_class_balanced_head"
cnn_tcn = "trainable_arousal_cnn_tcn"
graph_run_name = "trainable_arousal_gcn_or_gat"

fbcsp_models = [fbcsp_old_mlp, fbcsp_bottleneck, fbcsp_gated, fbcsp_balanced]
required_for_head = [riemann_linear, fbcsp_old_mlp, fbcsp_bottleneck, fbcsp_gated, fbcsp_balanced]


def _assert_no_overlap(run_name: str) -> None:
    overlap_path = out_root / run_name / "cv_stim_overlap.csv"
    if not overlap_path.exists():
        raise FileNotFoundError(f"Missing cv_stim_overlap.csv for {run_name}: {overlap_path}")
    overlap_df = pd.read_csv(overlap_path)
    if overlap_df.empty:
        raise ValueError(f"{run_name} cv_stim_overlap.csv is empty")
    if "stim_overlap_ratio" not in overlap_df.columns:
        raise ValueError(f"{run_name} cv_stim_overlap.csv missing column stim_overlap_ratio")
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


def _model_stats(df: pd.DataFrame) -> dict[str, float]:
    result: dict[str, float] = {}
    for metric in ["accuracy", "macro_f1", "balanced_accuracy", "recall_HIGH_A", "recall_LOW_A"]:
        values = pd.to_numeric(df[metric], errors="coerce").to_numpy(dtype=float)
        result[f"{metric}_mean"] = float(np.nanmean(values))
        result[f"{metric}_std"] = float(np.nanstd(values, ddof=0))
    return result


available_runs = []
for run_name in [riemann_linear, *fbcsp_models, cnn_tcn]:
    if run_name in failed_runs:
        continue
    metrics_path = out_root / run_name / "metrics.csv"
    if metrics_path.exists():
        _assert_no_overlap(run_name)
        available_runs.append(run_name)

missing_required = [name for name in required_for_head if name not in available_runs]
if missing_required:
    raise RuntimeError(
        "Cannot build FBCSP head comparisons because required run outputs are missing: "
        + ", ".join(missing_required)
    )

head_tables = [_load_fold_table(run_name) for run_name in [riemann_linear, *fbcsp_models]]
head_df = pd.concat(head_tables, axis=0, ignore_index=True)
head_path = out_root / "fbcsp_head_comparison.csv"
head_df.to_csv(head_path, index=False)

summary_rows: list[dict[str, object]] = []
riemann_stats = _model_stats(head_df[head_df["model_name"] == riemann_linear])
old_mlp_stats = _model_stats(head_df[head_df["model_name"] == fbcsp_old_mlp])

for model_name, model_df in head_df.groupby("model_name", dropna=False):
    stats = _model_stats(model_df)
    row: dict[str, object] = {
        "model_name": str(model_name),
        "summary_type": "mean±std",
    }
    for metric in ["accuracy", "macro_f1", "balanced_accuracy", "recall_HIGH_A", "recall_LOW_A"]:
        mean_val = float(stats[f"{metric}_mean"])
        std_val = float(stats[f"{metric}_std"])
        row[f"{metric}_mean"] = mean_val
        row[f"{metric}_std"] = std_val
        row[f"{metric}_mean_std"] = f"{mean_val:.4f}±{std_val:.4f}"
        row[f"delta_vs_riemann_linear_{metric}"] = mean_val - float(riemann_stats[f"{metric}_mean"])
        row[f"delta_vs_fbcsp_old_mlp_{metric}"] = mean_val - float(old_mlp_stats[f"{metric}_mean"])
    summary_rows.append(row)

summary_df = pd.DataFrame(summary_rows).sort_values("model_name").reset_index(drop=True)
summary_path = out_root / "fbcsp_head_summary.csv"
summary_df.to_csv(summary_path, index=False)

# Choose best FBCSP head by Macro-F1 mean, then Balanced-Acc mean.
fbcsp_summary = summary_df[summary_df["model_name"].isin(fbcsp_models)].copy()
fbcsp_summary = fbcsp_summary.sort_values(
    by=["macro_f1_mean", "balanced_accuracy_mean", "accuracy_mean"],
    ascending=[False, False, False],
).reset_index(drop=True)
best_fbcsp_model = str(fbcsp_summary.loc[0, "model_name"])

dl_run_names = [riemann_linear, best_fbcsp_model, cnn_tcn]
if run_graph_baseline and (out_root / graph_run_name / "metrics.csv").exists():
    _assert_no_overlap(graph_run_name)
    dl_run_names.append(graph_run_name)

dl_tables = []
for run_name in dl_run_names:
    if run_name in available_runs or run_name == graph_run_name:
        if (out_root / run_name / "metrics.csv").exists():
            dl_tables.append(_load_fold_table(run_name))
if not dl_tables:
    raise RuntimeError("No runs available for dl_vs_feature_baselines.csv")
dl_df = pd.concat(dl_tables, axis=0, ignore_index=True)
dl_df["row_type"] = "fold"
dl_df["selection_note"] = ""
dl_df.loc[dl_df["model_name"] == best_fbcsp_model, "selection_note"] = "best_fbcsp_by_macro_f1"

summary_append: list[pd.DataFrame] = []
for model_name, model_df in dl_df.groupby("model_name", dropna=False):
    stats = _model_stats(model_df)
    summary_append.append(
        pd.DataFrame(
            [
                {
                    "model_name": str(model_name),
                    "fold_id": "mean±std",
                    "accuracy": f"{stats['accuracy_mean']:.4f}±{stats['accuracy_std']:.4f}",
                    "macro_f1": f"{stats['macro_f1_mean']:.4f}±{stats['macro_f1_std']:.4f}",
                    "balanced_accuracy": f"{stats['balanced_accuracy_mean']:.4f}±{stats['balanced_accuracy_std']:.4f}",
                    "recall_HIGH_A": f"{stats['recall_HIGH_A_mean']:.4f}±{stats['recall_HIGH_A_std']:.4f}",
                    "recall_LOW_A": f"{stats['recall_LOW_A_mean']:.4f}±{stats['recall_LOW_A_std']:.4f}",
                    "row_type": "summary",
                    "selection_note": "best_fbcsp_by_macro_f1"
                    if str(model_name) == best_fbcsp_model
                    else "",
                }
            ]
        )
    )

dl_out = pd.concat([dl_df] + summary_append, axis=0, ignore_index=True)
dl_out_path = out_root / "dl_vs_feature_baselines.csv"
dl_out.to_csv(dl_out_path, index=False)

print(f"[OK ] wrote {head_path}")
print(f"[OK ] wrote {summary_path}")
print(f"[OK ] wrote {dl_out_path}")
print(f"[INFO] selected best FBCSP head by macro_f1: {best_fbcsp_model}")
PY

echo "trainable_arousal structural refine reruns completed."
