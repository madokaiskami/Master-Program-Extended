#!/usr/bin/env bash
set -euo pipefail

# Avoid OpenMP shared-memory initialization issues in restricted environments.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"
export NUMEXPR_MAX_THREADS="${NUMEXPR_MAX_THREADS:-1}"
export KMP_USE_SHM="${KMP_USE_SHM:-0}"
export KMP_AFFINITY="${KMP_AFFINITY:-disabled}"

PYTHON_BIN="${PYTHON_BIN:-python}"
ENTRYPOINT="eeg_audio_benchmark.bin.run_emotion_baseline"
HF_ROOT="${HF_ROOT:-data/hf_eeg_audio}"
EVENTS_RELABELLED="${EVENTS_RELABELLED:-${HF_ROOT}/events_relabelled.csv}"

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

run_exp out/trainable_arousal_stim_eeg_riemann \
  --model riemann \
  --eeg-model riemannfbts \
  --riemann-classifier tslogreg \
  --train-level stimulus

run_exp out/trainable_arousal_stim_eeg_fbcsp \
  --model riemann \
  --eeg-model fbcsp_lda \
  --fbcsp-oversample random \
  --train-level stimulus

run_exp out/trainable_arousal_prosody_logreg_thresholded \
  --model logreg \
  --use-prosody 1 \
  --prosody-only 1 \
  --train-level row

run_exp out/trainable_arousal_stacking_riemann_thresholded \
  --model stacking \
  --stacking-eeg-expert riemannfbts \
  --calibration temperature \
  --train-level row

run_exp out/trainable_arousal_stacking_riemann_plus_fbcsp_thresholded \
  --model stacking \
  --stacking-eeg-experts riemannfbts,fbcsp_lda \
  --fbcsp-oversample random \
  --calibration temperature \
  --train-level row

echo "trainable_arousal deep-analysis reruns completed."
