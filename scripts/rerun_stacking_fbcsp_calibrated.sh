#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
ENTRYPOINT="eeg_audio_benchmark.bin.run_emotion_baseline"
HF_ROOT="${HF_ROOT:-data/hf_eeg_audio}"
EVENTS_SRC="${EVENTS_SRC:-${HF_ROOT}/events_emotion.csv}"
EVENTS_CLEAN4="${EVENTS_CLEAN4:-${HF_ROOT}/events_clean4.csv}"

if [[ ! -f "${EVENTS_CLEAN4}" ]]; then
  echo "[INFO] Building clean4 events: ${EVENTS_CLEAN4}"
  "${PYTHON_BIN}" scripts/build_clean4_events.py \
    --input-csv "${EVENTS_SRC}" \
    --output-csv "${EVENTS_CLEAN4}"
fi

COMMON_ARGS=(
  --events "${EVENTS_CLEAN4}"
  --eeg-root "${HF_ROOT}"
  --label-column quadrant_clean4
  --label-scheme quadrant
  --target quadrant
  --cv-group-by stim_id
  --n-splits 5
  --time-window full
  --calibration temperature
  --calibration-min-samples 100
)

run_exp() {
  local out_dir="$1"
  shift
  if [[ -f "${out_dir}/metrics.csv" && -f "${out_dir}/diagnostics.csv" && -f "${out_dir}/calibration_report.csv" ]]; then
    echo "[SKIP] ${out_dir} already has metrics.csv + diagnostics.csv + calibration_report.csv"
    return 0
  fi
  echo "[RUN ] ${out_dir}"
  "${PYTHON_BIN}" -m "${ENTRYPOINT}" \
    "${COMMON_ARGS[@]}" \
    "$@" \
    --out "${out_dir}"
}

run_exp out/clean4_prosody_logreg_calibrated \
  --model logreg \
  --use-prosody 1 \
  --prosody-only 1

run_exp out/clean4_stacking_riemann_calibrated \
  --model stacking \
  --stacking-eeg-expert riemannfbts

run_exp out/clean4_stacking_fbcsp_lda_calibrated \
  --model stacking \
  --stacking-eeg-expert fbcsp_lda \
  --fbcsp-oversample random

run_exp out/clean4_stacking_riemann_plus_fbcsp_calibrated \
  --model stacking \
  --stacking-eeg-experts riemannfbts,fbcsp_lda \
  --fbcsp-oversample random

run_exp out/clean4_moe_gating_fbcsp_lda_calibrated \
  --model moe_gating \
  --eeg-model fbcsp_lda \
  --fbcsp-oversample random

echo "Stacking/FBCSP calibrated reruns completed."
