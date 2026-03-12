#!/usr/bin/env bash
set -euo pipefail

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
  --label-column trainable_relaxed
  --drop-empty-labels 1
  --task-type multiclass
  --cv-group-by stim_id
  --n-splits 5
  --class-weight balanced
  --target quadrant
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

run_exp out/trainable_relaxed_prosody_logreg \
  --model logreg \
  --use-prosody 1 \
  --prosody-only 1

run_exp out/trainable_relaxed_eeg_riemannfbts \
  --model riemann \
  --eeg-model riemannfbts

run_exp out/trainable_relaxed_eeg_fbcsp_lda \
  --model riemann \
  --eeg-model fbcsp_lda \
  --fbcsp-oversample random

run_exp out/trainable_relaxed_stacking_riemann \
  --model stacking \
  --stacking-eeg-expert riemannfbts \
  --calibration temperature

run_exp out/trainable_relaxed_stacking_riemann_plus_fbcsp \
  --model stacking \
  --stacking-eeg-experts riemannfbts,fbcsp_lda \
  --fbcsp-oversample random \
  --calibration temperature

echo "trainable_relaxed reruns completed."
