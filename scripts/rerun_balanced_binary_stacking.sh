#!/usr/bin/env bash
set -euo pipefail

# Idempotent behavior:
# - If OUT_DIR/metrics.csv already exists, skip that run.

PYTHON_BIN="${PYTHON_BIN:-python}"
ENTRYPOINT="eeg_audio_benchmark.bin.run_emotion_baseline"
COMMON_ARGS=(
  --use-hf-data 1
  --label-scheme quadrant
  --cv-group-by stim_id
  --n-splits 5
  --class-weight balanced
)

run_exp() {
  local out_dir="$1"
  shift
  if [[ -f "${out_dir}/metrics.csv" ]]; then
    echo "[SKIP] ${out_dir} already has metrics.csv"
    return 0
  fi
  echo "[RUN ] ${out_dir}"
  "${PYTHON_BIN}" -m "${ENTRYPOINT}" \
    "${COMMON_ARGS[@]}" \
    "$@" \
    --out "${out_dir}"
}

# 1-3) Prosody-only LogReg
run_exp out/rerun_balanced_prosody_quadrant \
  --model logreg --use-prosody 1 --prosody-only 1 --target quadrant
run_exp out/rerun_balanced_prosody_valence \
  --model logreg --use-prosody 1 --prosody-only 1 --target valence
run_exp out/rerun_balanced_prosody_arousal \
  --model logreg --use-prosody 1 --prosody-only 1 --target arousal

# 4-6) EEG-only RiemannFBTSLogReg
run_exp out/rerun_balanced_riemannfbts_quadrant \
  --model riemann --riemann-classifier tslogreg --target quadrant
run_exp out/rerun_balanced_riemannfbts_valence \
  --model riemann --riemann-classifier tslogreg --target valence
run_exp out/rerun_balanced_riemannfbts_arousal \
  --model riemann --riemann-classifier tslogreg --target arousal

# 7-9) Leakage-safe stacking
run_exp out/rerun_balanced_stacking_quadrant \
  --model stacking --target quadrant
run_exp out/rerun_balanced_stacking_valence \
  --model stacking --target valence
run_exp out/rerun_balanced_stacking_arousal \
  --model stacking --target arousal

echo "All requested reruns finished."
