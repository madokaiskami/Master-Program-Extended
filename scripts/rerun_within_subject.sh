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
  --eval-protocol within_subject_stim
)

run_exp() {
  local out_dir="$1"
  shift
  if [[ -f "${out_dir}/metrics.csv" && -f "${out_dir}/per_subject_metrics.csv" ]]; then
    echo "[SKIP] ${out_dir} already has metrics.csv + per_subject_metrics.csv"
    return 0
  fi
  echo "[RUN ] ${out_dir}"
  "${PYTHON_BIN}" -m "${ENTRYPOINT}" \
    "${COMMON_ARGS[@]}" \
    "$@" \
    --out "${out_dir}"
}

run_exp out/within_subject_prosody_only \
  --model logreg --use-prosody 1 --prosody-only 1

run_exp out/within_subject_eeg_only \
  --model riemann --riemann-classifier tslogreg --adapt none

run_exp out/within_subject_eeg_kshot5 \
  --model riemann --riemann-classifier tslogreg --adapt kshot --adapt-k 5

run_exp out/within_subject_eeg_kshot10 \
  --model riemann --riemann-classifier tslogreg --adapt kshot --adapt-k 10

echo "Within-subject reruns completed."

