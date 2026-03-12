#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
ENTRYPOINT="eeg_audio_benchmark.bin.run_emotion_baseline"

COMMON_ARGS=(
  --use-hf-data 1
  --label-scheme quadrant
  --label-column quadrant
  --target quadrant
  --cv-group-by stim_id
  --n-splits 5
  --diagnostics 1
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

run_exp out/incremental_prosody_only \
  --model logreg --use-prosody 1 --prosody-only 1

run_exp out/incremental_eeg_only \
  --model riemann --riemann-classifier tslogreg

run_exp out/incremental_correction \
  --model correction

echo "Incremental diagnostics reruns completed."

