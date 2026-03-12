#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
ENTRYPOINT="eeg_audio_benchmark.bin.run_emotion_baseline"
HF_ROOT="${HF_ROOT:-data/hf_eeg_audio}"
EVENTS_SRC="${EVENTS_SRC:-${HF_ROOT}/events_emotion.csv}"
PROSODY_CACHE="${PROSODY_CACHE:-cache/prosody_egemaps.parquet}"
EVENTS_PSEUDO="${EVENTS_PSEUDO:-${HF_ROOT}/events_pseudolabel.csv}"
CONF_THR="${CONF_THR:-0.7}"

if [[ ! -f "${PROSODY_CACHE}" ]]; then
  echo "[INFO] Extracting prosody cache: ${PROSODY_CACHE}"
  "${PYTHON_BIN}" scripts/extract_prosody_egemaps.py \
    --events-csv "${EVENTS_SRC}" \
    --hf-root "${HF_ROOT}" \
    --output "${PROSODY_CACHE}"
fi

if [[ ! -f "${EVENTS_PSEUDO}" ]]; then
  echo "[INFO] Building pseudo-label events: ${EVENTS_PSEUDO}"
  "${PYTHON_BIN}" scripts/build_pseudolabel_events.py \
    --events-csv "${EVENTS_SRC}" \
    --prosody-cache "${PROSODY_CACHE}" \
    --output-csv "${EVENTS_PSEUDO}" \
    --confidence-threshold "${CONF_THR}"
fi

COMMON_ARGS=(
  --use-hf-data 1
  --hf-local-root "${HF_ROOT}"
  --events-csv "${EVENTS_PSEUDO}"
  --label-column quadrant_proxy
  --label-scheme quadrant
  --target quadrant
  --cv-group-by stim_id
  --n-splits 5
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

run_exp out/pseudolabel_prosody_only \
  --model logreg --use-prosody 1 --prosody-only 1

run_exp out/pseudolabel_eeg_riemannfbts \
  --model riemann --riemann-classifier tslogreg

run_exp out/pseudolabel_stacking \
  --model stacking

echo "Pseudo-label reruns completed."

