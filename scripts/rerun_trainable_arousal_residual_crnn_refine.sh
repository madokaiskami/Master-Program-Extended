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

# Step 1 (always run)
run_exp "${OUT_ROOT}/trainable_arousal_prosody_only" \
  --model logreg \
  --prosody-only 1

run_exp "${OUT_ROOT}/trainable_arousal_current_residual_gate" \
  --model riemann \
  --eeg-model riemannfbts \
  --fusion-model residual_gate \
  --gate-hidden-dim 16 \
  --gate-dropout 0.1 \
  --gate-zero-init 1

run_exp "${OUT_ROOT}/trainable_arousal_residual_gate_crnn" \
  --model riemann \
  --eeg-model riemannfbts \
  --fusion-model residual_gate_crnn \
  --gate-hidden-dim 16 \
  --gate-dropout 0.1 \
  --gate-zero-init 1 \
  --crnn-hidden-dim 64 \
  --crnn-dropout 0.25 \
  --crnn-epochs 80 \
  --crnn-lr 1e-3 \
  --crnn-weight-decay 1e-4 \
  --crnn-patience 12

if [[ "${#FAILED_RUNS[@]}" -gt 0 ]]; then
  echo "[WARN] Some Step-1 runs failed:"
  printf '  - %s\n' "${FAILED_RUNS[@]}"
fi

FAILED_RUNS_CSV="$(IFS=,; echo "${FAILED_RUNS[*]:-}")"
OUT_ROOT="${OUT_ROOT}" FAILED_RUNS="${FAILED_RUNS_CSV}" "${PYTHON_BIN}" - <<'PY'
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

out_root = Path(os.environ.get("OUT_ROOT", "out"))
failed_runs = {item for item in os.environ.get("FAILED_RUNS", "").split(",") if item}

step1_run_order = [
    "trainable_arousal_prosody_only",
    "trainable_arousal_current_residual_gate",
    "trainable_arousal_residual_gate_crnn",
]

model_alias = {
    "trainable_arousal_prosody_only": "prosody_only",
    "trainable_arousal_current_residual_gate": "current_residual_gate",
    "trainable_arousal_residual_gate_crnn": "residual_gate_crnn",
}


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
    merged["model_name"] = model_alias.get(run_name, run_name)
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
    metrics = ["accuracy", "macro_f1", "balanced_accuracy", "recall_HIGH_A", "recall_LOW_A"]
    for metric in metrics:
        vals = pd.to_numeric(df[metric], errors="coerce").to_numpy(dtype=float)
        out[f"{metric}_mean"] = float(np.nanmean(vals))
        out[f"{metric}_std"] = float(np.nanstd(vals, ddof=0))
    return out


available_runs: list[str] = []
for run_name in step1_run_order:
    if run_name in failed_runs:
        continue
    if (out_root / run_name / "metrics.csv").exists():
        _assert_no_overlap(run_name)
        available_runs.append(run_name)

if not available_runs:
    raise RuntimeError("No successful Step-1 runs available for residual-CRNN comparison.")

summary_tables = [_load_fold_table(run_name) for run_name in available_runs]
summary_df = pd.concat(summary_tables, axis=0, ignore_index=True)
head_to_head_path = out_root / "residual_crnn_head_to_head.csv"
summary_df.to_csv(head_to_head_path, index=False)

baseline_name = "current_residual_gate"
baseline_df = summary_df.loc[summary_df["model_name"] == baseline_name]
baseline_stats = _model_stats(baseline_df) if not baseline_df.empty else {}

summary_rows: list[dict[str, object]] = []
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
        if baseline_stats:
            row[f"delta_vs_current_residual_gate_{metric}"] = (
                mean_val - float(baseline_stats[f"{metric}_mean"])
            )
        else:
            row[f"delta_vs_current_residual_gate_{metric}"] = np.nan
    summary_rows.append(row)
summary_table = pd.DataFrame(summary_rows).sort_values("model_name").reset_index(drop=True)
summary_path = out_root / "residual_crnn_summary.csv"
summary_table.to_csv(summary_path, index=False)

# Prosody-wrong subset comparison (current_residual_gate vs residual_gate_crnn).
prosody_wrong_rows: list[pd.DataFrame] = []
for run_name in ["trainable_arousal_current_residual_gate", "trainable_arousal_residual_gate_crnn"]:
    model_name = model_alias[run_name]
    path = out_root / run_name / "prosody_wrong_analysis.csv"
    if not path.exists():
        frame = pd.DataFrame(
            [
                {
                    "model_name": model_name,
                    "fold_id": np.nan,
                    "subset": "all",
                    "n_samples": np.nan,
                    "accuracy": np.nan,
                    "macro_f1": np.nan,
                    "balanced_accuracy": np.nan,
                    "reason": "missing prosody_wrong_analysis.csv",
                }
            ]
        )
        prosody_wrong_rows.append(frame)
        continue
    frame = pd.read_csv(path)
    if frame.empty:
        frame = pd.DataFrame(
            [
                {
                    "fold_id": np.nan,
                    "subset": "all",
                    "model_name": model_name,
                    "n_samples": np.nan,
                    "accuracy": np.nan,
                    "macro_f1": np.nan,
                    "balanced_accuracy": np.nan,
                    "reason": "empty prosody_wrong_analysis.csv",
                }
            ]
        )
    else:
        frame["model_name"] = model_name
        frame["reason"] = ""
    needed = ["model_name", "fold_id", "subset", "n_samples", "accuracy", "macro_f1", "balanced_accuracy", "reason"]
    for col in needed:
        if col not in frame.columns:
            frame[col] = np.nan
    prosody_wrong_rows.append(frame[needed].copy())

prosody_wrong_compare = pd.concat(prosody_wrong_rows, axis=0, ignore_index=True)
prosody_wrong_path = out_root / "residual_crnn_prosody_wrong_compare.csv"
prosody_wrong_compare.to_csv(prosody_wrong_path, index=False)

# Acceptance gate for Step-2.
delta_macro = float("nan")
delta_bal = float("nan")
delta_acc = float("nan")
delta_high = float("nan")
delta_low = float("nan")

curr_df = summary_df.loc[summary_df["model_name"] == "current_residual_gate"]
crnn_df = summary_df.loc[summary_df["model_name"] == "residual_gate_crnn"]
if (not curr_df.empty) and (not crnn_df.empty):
    curr_stats = _model_stats(curr_df)
    crnn_stats = _model_stats(crnn_df)
    delta_acc = float(crnn_stats["accuracy_mean"] - curr_stats["accuracy_mean"])
    delta_macro = float(crnn_stats["macro_f1_mean"] - curr_stats["macro_f1_mean"])
    delta_bal = float(crnn_stats["balanced_accuracy_mean"] - curr_stats["balanced_accuracy_mean"])
    delta_high = float(crnn_stats["recall_HIGH_A_mean"] - curr_stats["recall_HIGH_A_mean"])
    delta_low = float(crnn_stats["recall_LOW_A_mean"] - curr_stats["recall_LOW_A_mean"])

subset_curr = prosody_wrong_compare[
    (prosody_wrong_compare["model_name"] == "current_residual_gate")
    & (prosody_wrong_compare["subset"] == "prosody_wrong")
]
subset_crnn = prosody_wrong_compare[
    (prosody_wrong_compare["model_name"] == "residual_gate_crnn")
    & (prosody_wrong_compare["subset"] == "prosody_wrong")
]
subset_improved = False
if (not subset_curr.empty) and (not subset_crnn.empty):
    curr_macro = float(pd.to_numeric(subset_curr["macro_f1"], errors="coerce").mean())
    curr_bal = float(pd.to_numeric(subset_curr["balanced_accuracy"], errors="coerce").mean())
    crnn_macro = float(pd.to_numeric(subset_crnn["macro_f1"], errors="coerce").mean())
    crnn_bal = float(pd.to_numeric(subset_crnn["balanced_accuracy"], errors="coerce").mean())
    subset_improved = (
        (np.isfinite(crnn_macro) and np.isfinite(curr_macro) and crnn_macro > curr_macro)
        or (np.isfinite(crnn_bal) and np.isfinite(curr_bal) and crnn_bal > curr_bal)
    )

accept_step2 = bool(
    np.isfinite(delta_macro)
    and np.isfinite(delta_bal)
    and (delta_macro >= 0.0)
    and (delta_bal >= 0.0)
    and subset_improved
)

if accept_step2:
    reason = "accepted"
else:
    reason = (
        "CRNN correction did not pass acceptance criteria; tiny token transformer route skipped."
    )

acceptance = {
    "accept_step2": bool(accept_step2),
    "reason": reason,
    "delta_accuracy": delta_acc,
    "delta_macro_f1": delta_macro,
    "delta_balanced_accuracy": delta_bal,
    "delta_recall_HIGH_A": delta_high,
    "delta_recall_LOW_A": delta_low,
}
acceptance_path = out_root / "_residual_crnn_acceptance.json"
acceptance_path.write_text(json.dumps(acceptance, indent=2))

print(f"[OK ] wrote {head_to_head_path}")
print(f"[OK ] wrote {summary_path}")
print(f"[OK ] wrote {prosody_wrong_path}")
print(f"[OK ] wrote {acceptance_path}")
print(f"[INFO] accept_step2={accept_step2} reason={reason}")
PY

STEP2_ACCEPT=0
if [[ -f "${OUT_ROOT}/_residual_crnn_acceptance.json" ]]; then
  STEP2_ACCEPT=$("${PYTHON_BIN}" - <<'PY'
from pathlib import Path
import json
import os
path = Path(os.environ.get("OUT_ROOT", "out")) / "_residual_crnn_acceptance.json"
if not path.exists():
    print("0")
else:
    payload = json.loads(path.read_text())
    print("1" if bool(payload.get("accept_step2", False)) else "0")
PY
)
fi

if [[ "${STEP2_ACCEPT}" == "1" ]]; then
  run_exp "${OUT_ROOT}/trainable_arousal_token_transformer_crnn" \
    --model riemann \
    --eeg-model riemannfbts \
    --fusion-model token_transformer_crnn \
    --gate-zero-init 1 \
    --transformer-hidden-dim 32 \
    --transformer-heads 2 \
    --transformer-layers 1 \
    --transformer-dropout 0.1 \
    --crnn-hidden-dim 64 \
    --crnn-dropout 0.25 \
    --crnn-epochs 80 \
    --crnn-lr 1e-3 \
    --crnn-weight-decay 1e-4 \
    --crnn-patience 12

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
    "trainable_arousal_current_residual_gate",
    "trainable_arousal_residual_gate_crnn",
    "trainable_arousal_token_transformer_crnn",
]
model_alias = {
    "trainable_arousal_current_residual_gate": "current_residual_gate",
    "trainable_arousal_residual_gate_crnn": "residual_gate_crnn",
    "trainable_arousal_token_transformer_crnn": "token_transformer_crnn",
}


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
    merged["model_name"] = model_alias.get(run_name, run_name)
    return merged[
        ["model_name", "fold_id", "accuracy", "macro_f1", "balanced_accuracy", "recall_HIGH_A", "recall_LOW_A"]
    ].copy()


def _model_stats(df: pd.DataFrame) -> dict[str, float]:
    out: dict[str, float] = {}
    for metric in ["accuracy", "macro_f1", "balanced_accuracy", "recall_HIGH_A", "recall_LOW_A"]:
        vals = pd.to_numeric(df[metric], errors="coerce").to_numpy(dtype=float)
        out[f"{metric}_mean"] = float(np.nanmean(vals))
        out[f"{metric}_std"] = float(np.nanstd(vals, ddof=0))
    return out


available: list[str] = []
for run_name in run_order:
    if run_name in failed_runs:
        continue
    if (out_root / run_name / "metrics.csv").exists():
        _assert_no_overlap(run_name)
        available.append(run_name)

if not available:
    raise RuntimeError("No successful Step-2 runs available for transformer-CRNN comparison.")

compare_df = pd.concat([_load_fold_table(run_name) for run_name in available], axis=0, ignore_index=True)
compare_path = out_root / "transformer_crnn_compare.csv"
compare_df.to_csv(compare_path, index=False)

baseline_name = "residual_gate_crnn"
baseline_df = compare_df.loc[compare_df["model_name"] == baseline_name]
baseline_stats = _model_stats(baseline_df) if not baseline_df.empty else {}

summary_rows: list[dict[str, object]] = []
for model_name, model_df in compare_df.groupby("model_name", dropna=False):
    stats = _model_stats(model_df)
    row: dict[str, object] = {"model_name": str(model_name), "summary_type": "mean±std"}
    for metric in ["accuracy", "macro_f1", "balanced_accuracy", "recall_HIGH_A", "recall_LOW_A"]:
        mean_val = float(stats[f"{metric}_mean"])
        std_val = float(stats[f"{metric}_std"])
        row[f"{metric}_mean"] = mean_val
        row[f"{metric}_std"] = std_val
        row[f"{metric}_mean_std"] = f"{mean_val:.4f}±{std_val:.4f}"
        if baseline_stats:
            row[f"delta_vs_residual_gate_crnn_{metric}"] = mean_val - float(baseline_stats[f"{metric}_mean"])
        else:
            row[f"delta_vs_residual_gate_crnn_{metric}"] = np.nan
    summary_rows.append(row)
summary_df = pd.DataFrame(summary_rows).sort_values("model_name").reset_index(drop=True)
summary_path = out_root / "transformer_crnn_summary.csv"
summary_df.to_csv(summary_path, index=False)

print(f"[OK ] wrote {compare_path}")
print(f"[OK ] wrote {summary_path}")
PY
else
  "${PYTHON_BIN}" - <<'PY'
from pathlib import Path
import json
import os

out_root = Path(os.environ.get("OUT_ROOT", "out"))
reason = "CRNN correction did not pass acceptance criteria; tiny token transformer route skipped."
acceptance_path = out_root / "_residual_crnn_acceptance.json"
if acceptance_path.exists():
    payload = json.loads(acceptance_path.read_text())
    reason = str(payload.get("reason", reason))
skip_path = out_root / "transformer_crnn_skipped.txt"
skip_path.write_text(reason + "\n")
print(f"[OK ] wrote {skip_path}")
print(f"[INFO] {reason}")
PY
fi

echo "trainable_arousal residual+CRNN refine reruns completed."
