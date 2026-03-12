#!/usr/bin/env bash
set -u -o pipefail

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

run_exp "${OUT_ROOT}/trainable_arousal_prosody_only" \
  --model logreg \
  --prosody-only 1

run_exp "${OUT_ROOT}/trainable_arousal_current_stacking" \
  --model stacking \
  --eeg-model riemannfbts \
  --stacking-eeg-expert riemannfbts \
  --calibration temperature

run_exp "${OUT_ROOT}/trainable_arousal_stim_eeg_riemann_linear" \
  --model riemann \
  --train-level stimulus \
  --eeg-model riemannfbts \
  --riemann-classifier tslogreg \
  --stim-pooling mean \
  --stim-classifier linear \
  --stim-enhancer none \
  --eeg-dl-model none

run_exp "${OUT_ROOT}/trainable_arousal_residual_gate" \
  --model riemann \
  --eeg-model riemannfbts \
  --fusion-model residual_gate \
  --gate-hidden-dim 16 \
  --gate-dropout 0.1 \
  --gate-zero-init 1

run_exp "${OUT_ROOT}/trainable_arousal_token_transformer" \
  --model riemann \
  --eeg-model riemannfbts \
  --fusion-model token_transformer \
  --transformer-hidden-dim 32 \
  --transformer-heads 2 \
  --transformer-layers 1 \
  --transformer-dropout 0.1 \
  --gate-zero-init 1

run_exp "${OUT_ROOT}/trainable_arousal_crnn_residual" \
  --model riemann \
  --eeg-model riemannfbts \
  --fusion-model crnn_residual \
  --crnn-hidden-dim 64 \
  --crnn-dropout 0.25 \
  --crnn-epochs 80 \
  --crnn-lr 1e-3 \
  --crnn-weight-decay 1e-4 \
  --crnn-patience 12 \
  --gate-hidden-dim 16 \
  --gate-dropout 0.1 \
  --gate-zero-init 1

run_exp "${OUT_ROOT}/trainable_arousal_two_stage_gate" \
  --model riemann \
  --eeg-model riemannfbts \
  --fusion-model two_stage_gate \
  --two-stage-mode residual \
  --wrong-detector-hidden-dim 16 \
  --wrong-detector-threshold 0.5

if [[ "${#FAILED_RUNS[@]}" -gt 0 ]]; then
  echo "[WARN] Some runs failed and will be excluded from comparison:"
  printf '  - %s\n' "${FAILED_RUNS[@]}"
fi

FAILED_RUNS_CSV="$(IFS=,; echo "${FAILED_RUNS[*]:-}")"
OUT_ROOT="${OUT_ROOT}" FAILED_RUNS="${FAILED_RUNS_CSV}" "${PYTHON_BIN}" - <<'PY'
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

out_root = Path(os.environ.get("OUT_ROOT", "out"))
failed_runs = {item for item in os.environ.get("FAILED_RUNS", "").split(",") if item}

run_order = [
    "trainable_arousal_prosody_only",
    "trainable_arousal_current_stacking",
    "trainable_arousal_stim_eeg_riemann_linear",
    "trainable_arousal_residual_gate",
    "trainable_arousal_token_transformer",
    "trainable_arousal_crnn_residual",
    "trainable_arousal_two_stage_gate",
]


def _assert_no_overlap(run_name: str) -> None:
    overlap_path = out_root / run_name / "cv_stim_overlap.csv"
    if not overlap_path.exists():
        raise FileNotFoundError(f"Missing cv_stim_overlap.csv for {run_name}: {overlap_path}")
    overlap_df = pd.read_csv(overlap_path)
    if overlap_df.empty or "stim_overlap_ratio" not in overlap_df.columns:
        raise ValueError(f"{run_name} invalid cv_stim_overlap.csv")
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

    merged = metrics_df.merge(recall_pivot, on="fold", how="left").rename(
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
    out: dict[str, float] = {}
    for metric in ["accuracy", "macro_f1", "balanced_accuracy", "recall_HIGH_A", "recall_LOW_A"]:
        vals = pd.to_numeric(df[metric], errors="coerce").to_numpy(dtype=float)
        out[f"{metric}_mean"] = float(np.nanmean(vals))
        out[f"{metric}_std"] = float(np.nanstd(vals, ddof=0))
    return out


available_runs: list[str] = []
for run_name in run_order:
    if run_name in failed_runs:
        continue
    if (out_root / run_name / "metrics.csv").exists():
        _assert_no_overlap(run_name)
        available_runs.append(run_name)

if not available_runs:
    raise RuntimeError("No successful runs available for fusion comparison.")

summary_tables = [_load_fold_table(run_name) for run_name in available_runs]
summary_df = pd.concat(summary_tables, axis=0, ignore_index=True)
summary_path = out_root / "fusion_compare_summary.csv"
summary_df.to_csv(summary_path, index=False)

overall_rows: list[dict[str, object]] = []
prosody_ref = summary_df[summary_df["model_name"] == "trainable_arousal_prosody_only"]
prosody_stats = _model_stats(prosody_ref) if not prosody_ref.empty else {}
for model_name, model_df in summary_df.groupby("model_name", dropna=False):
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
        if prosody_stats:
            row[f"delta_vs_prosody_only_{metric}"] = mean_val - float(prosody_stats[f"{metric}_mean"])
        else:
            row[f"delta_vs_prosody_only_{metric}"] = np.nan
    overall_rows.append(row)
overall_df = pd.DataFrame(overall_rows).sort_values("model_name").reset_index(drop=True)
overall_path = out_root / "fusion_compare_overall.csv"
overall_df.to_csv(overall_path, index=False)

gate_frames = []
for run_name in available_runs:
    gate_path = out_root / run_name / "gate_usage_report.csv"
    if gate_path.exists():
        frame = pd.read_csv(gate_path)
        if "model_name" not in frame.columns:
            frame["model_name"] = run_name
        frame["source_run"] = run_name
        gate_frames.append(frame)
gate_out_path = out_root / "gate_usage_report.csv"
if gate_frames:
    pd.concat(gate_frames, axis=0, ignore_index=True).to_csv(gate_out_path, index=False)
else:
    pd.DataFrame(
        columns=[
            "model_name",
            "fold_id",
            "mean_alpha",
            "median_alpha",
            "proportion_alpha_gt_0.1",
            "proportion_alpha_gt_0.3",
            "proportion_alpha_gt_0.5",
            "source_run",
        ]
    ).to_csv(gate_out_path, index=False)

detector_frames = []
conditional_frames = []
for run_name in available_runs:
    detector_path = out_root / run_name / "prosody_wrong_detector_report.csv"
    conditional_path = out_root / run_name / "conditional_fusion_report.csv"
    if detector_path.exists():
        frame = pd.read_csv(detector_path)
        frame["source_run"] = run_name
        detector_frames.append(frame)
    if conditional_path.exists():
        frame = pd.read_csv(conditional_path)
        frame["source_run"] = run_name
        conditional_frames.append(frame)

detector_out_path = out_root / "prosody_wrong_detector_report.csv"
if detector_frames:
    pd.concat(detector_frames, axis=0, ignore_index=True).to_csv(detector_out_path, index=False)
else:
    pd.DataFrame(
        columns=[
            "fold_id",
            "detector_auc",
            "detector_balanced_accuracy",
            "detector_precision",
            "detector_recall",
            "proportion_flagged_wrong",
            "source_run",
        ]
    ).to_csv(detector_out_path, index=False)

conditional_out_path = out_root / "conditional_fusion_report.csv"
if conditional_frames:
    pd.concat(conditional_frames, axis=0, ignore_index=True).to_csv(conditional_out_path, index=False)
else:
    pd.DataFrame(
        columns=[
            "fold_id",
            "n_flagged",
            "accuracy_on_flagged",
            "macro_f1_on_flagged",
            "balanced_accuracy_on_flagged",
            "overall_accuracy",
            "overall_macro_f1",
            "overall_balanced_accuracy",
            "source_run",
        ]
    ).to_csv(conditional_out_path, index=False)

print(f"[OK ] wrote {summary_path}")
print(f"[OK ] wrote {overall_path}")
print(f"[OK ] wrote {gate_out_path}")
print(f"[OK ] wrote {detector_out_path}")
print(f"[OK ] wrote {conditional_out_path}")
PY

echo "trainable_arousal fusion refine reruns completed."
