# EEG Audio Benchmark

EEG/audio benchmark toolkit with two maintained workflows:
- TRF regression pipeline
- Emotion classification pipeline

## Installation

```bash
pip install -e .
```

Optional extras:

```bash
pip install -e .[transformers]
pip install -e .[emotion_deep]
```

## Workflow 1: TRF Regression

1. Sync HF data and derivatives:

```bash
python -m eeg_audio_benchmark.bin.sync_hf_data \
  --preproc-config configs/preproc_on_hf.yaml
```

2. Run preprocessing directly (when you want explicit step execution):

```bash
python -m eeg_audio_benchmark.bin.run_preprocessing \
  --config configs/preproc_on_hf.yaml
```

3. Run TRF regression:

```bash
python -m eeg_audio_benchmark.bin.run_trf \
  --allow-regression \
  --config configs/trf_envelope.yaml
```

## Workflow 2: Emotion Classification

Run emotion baseline training:

```bash
python -m eeg_audio_benchmark.bin.run_emotion_baseline \
  --events <path/to/events.csv> \
  --eeg-root <path/to/eeg_root> \
  --out results/emotion_baseline
```

By default, emotion CV now groups by `stim_id` to avoid stimulus leakage across train/test folds.
You can override this with `--cv-group-by audio_file` or `--cv-group-by subject_id`.

Run emotion baseline directly on HuggingFace data (auto-download + auto-build events CSV):

```bash
python -m eeg_audio_benchmark.bin.run_emotion_baseline \
  --use-hf-data 1 \
  --hf-local-root data/hf_eeg_audio \
  --out results/emotion_hf_logreg_quadrant \
  --model logreg \
  --label-scheme quadrant
```

```bash
python -m eeg_audio_benchmark.bin.run_emotion_baseline \
  --use-hf-data 1 \
  --hf-local-root data/hf_eeg_audio \
  --out results/emotion_hf_crossattn_quadrant \
  --model crossattn \
  --label-scheme quadrant
```

### Reproducibility Notes

For the `trainable_arousal` fusion-refine chain, historical headline results

- EEG-only (`trainable_arousal_stim_eeg_riemann_linear`): `0.7000`
- Prosody-only (`trainable_arousal_prosody_only`): `0.9117`
- Residual-gate fusion (`trainable_arousal_residual_gate`): `0.9264`

are reproduced in the `base` Anaconda environment, not in the `DL` environment.

Use the rerun script with an explicit interpreter and output directory:

```bash
MKL_THREADING_LAYER=GNU \
PYTHON_BIN=/home/aurelian/anaconda3/bin/python \
OUT_ROOT=out/<rerun_dir> \
bash scripts/rerun_trainable_arousal_fusion_refine.sh
```

`MKL_THREADING_LAYER=GNU` is required for this repository in the `base`
environment; without it, the script can abort during module import with an
OpenMP shared-memory error.

The `DL` environment currently uses newer `numpy`/`scikit-learn` versions and
produces a different `GroupKFold` assignment for the `stim_id`-grouped
evaluation. As a result, `DL` reruns are valid, but they should not be compared
numerically against the historical `base`-environment tables as if they were
the same fold split.

For the residual-CRNN refinement chain, use:

```bash
OUT_ROOT=out/<rerun_dir> \
bash scripts/rerun_trainable_arousal_residual_crnn_refine.sh
```

Shell-launched runs in the `DL` environment now default `NUMBA_CACHE_DIR` to a
writable temp directory inside the package, so an extra manual export is no
longer required.

## Main CLI Entrypoints

- `python -m eeg_audio_benchmark.bin.sync_hf_data`
- `python -m eeg_audio_benchmark.bin.run_preprocessing`
- `python -m eeg_audio_benchmark.bin.run_trf`
- `python -m eeg_audio_benchmark.bin.run_emotion_baseline`
