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
  --class-weight balanced
  --uncertainty-metric maxprob
  --uncertainty-threshold 0.6
)

run_exp() {
  local out_dir="$1"
  shift
  if [[ -f "${out_dir}/metrics.csv" && -f "${out_dir}/diagnostics.csv" ]]; then
    echo "[SKIP] ${out_dir} already has metrics.csv + diagnostics.csv"
    return 0
  fi
  echo "[RUN ] ${out_dir}"
  "${PYTHON_BIN}" -m "${ENTRYPOINT}" \
    "${COMMON_ARGS[@]}" \
    "$@" \
    --out "${out_dir}"
}

for window in full early late; do
  run_exp "out/clean4_eeg_riemannfbts_${window}" \
    --model riemann \
    --eeg-model riemannfbts \
    --riemann-classifier tslogreg \
    --time-window "${window}"
done

for window in full early late; do
  run_exp "out/clean4_eeg_fbcsp_lda_${window}" \
    --model riemann \
    --eeg-model fbcsp_lda \
    --time-window "${window}"
done

for window in full early late; do
  run_exp "out/clean4_eeg_fbcsp_logreg_${window}" \
    --model riemann \
    --eeg-model fbcsp_logreg \
    --time-window "${window}"
done

run_exp out/clean4_moe_gating_riemannfbts \
  --model moe_gating \
  --eeg-model riemannfbts \
  --time-window full

run_exp out/clean4_moe_gating_fbcsp_lda \
  --model moe_gating \
  --eeg-model fbcsp_lda \
  --time-window full

echo "EEG FBCSP ablation reruns completed."
