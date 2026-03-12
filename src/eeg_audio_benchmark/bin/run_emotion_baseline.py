"""Train EEG emotion classification baselines."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train EEG emotion classification baselines")
    from eeg_audio_benchmark.hf_data import LOCAL_DATA_ROOT

    parser.add_argument(
        "--events",
        type=Path,
        default=None,
        help="Path to events CSV (ignored when --use-hf-data=1)",
    )
    parser.add_argument(
        "--events-csv",
        type=Path,
        default=None,
        help="Optional events CSV override (e.g., events_clean4.csv / events_pseudolabel.csv)",
    )
    parser.add_argument(
        "--eeg-root",
        type=Path,
        default=None,
        help="Root directory with EEG files (ignored when --use-hf-data=1)",
    )
    parser.add_argument("--out", type=Path, required=True, help="Output directory for metrics")
    parser.add_argument("--n-splits", type=int, default=5, help="Number of GroupKFold splits")
    parser.add_argument(
        "--cv-group-by",
        choices=("stim_id", "audio_file", "subject_id"),
        default="stim_id",
        help=(
            "Grouping key for CV splits. Default stim_id prevents train/test stimulus overlap; "
            "use subject_id to reproduce legacy behavior."
        ),
    )
    parser.add_argument("--seed", type=int, default=7, help="Random seed")
    parser.add_argument(
        "--model",
        choices=(
            "logreg",
            "svm",
            "riemann",
            "stacking",
            "eegnet",
            "deepconv",
            "latefusion",
            "gating",
            "crossattn",
            "correction",
            "moe_gating",
        ),
        default="logreg",
        help="Classifier backend to train",
    )
    parser.add_argument(
        "--eeg-model",
        choices=("riemannfbts", "fbcsp_lda", "fbcsp_logreg"),
        default="riemannfbts",
        help=(
            "EEG expert backend for EEG-only/fusion pipelines. "
            "riemannfbts uses existing filterbank tangent-space logreg."
        ),
    )
    parser.add_argument(
        "--stacking-eeg-expert",
        choices=("riemannfbts", "fbcsp_lda", "fbcsp_logreg"),
        default=None,
        help="Single EEG expert for model=stacking; default follows --eeg-model",
    )
    parser.add_argument(
        "--stacking-eeg-experts",
        type=str,
        default=None,
        help=(
            "Comma-separated EEG experts for model=stacking, e.g. "
            "riemannfbts,fbcsp_lda. Overrides --stacking-eeg-expert when provided."
        ),
    )
    parser.add_argument(
        "--class-weight",
        choices=("none", "balanced"),
        default="none",
        help="Class weighting for sklearn classifiers",
    )
    parser.add_argument(
        "--target",
        choices=("quadrant", "valence", "arousal"),
        default="quadrant",
        help="Prediction target: 4-class quadrant or binary diagnostics",
    )
    parser.add_argument(
        "--label-column",
        type=str,
        default="quadrant",
        help=(
            "Label source column. 'quadrant' uses built-in mapping from stim_id; "
            "custom columns (e.g. quadrant_clean4, quadrant_proxy) are read from events CSV."
        ),
    )
    parser.add_argument(
        "--drop-empty-labels",
        type=int,
        choices=(0, 1),
        default=1,
        help="Drop rows with empty/NaN labels when using a direct --label-column (0/1)",
    )
    parser.add_argument(
        "--task-type",
        choices=("auto", "multiclass", "binary"),
        default="auto",
        help="Task type for direct-label mode: auto infers from retained class count",
    )
    parser.add_argument(
        "--train-level",
        choices=("row", "stimulus"),
        default="row",
        help="Training sample level: per-row (default) or per-stimulus aggregation",
    )
    parser.add_argument(
        "--optimize-threshold",
        type=int,
        choices=(0, 1),
        default=0,
        help="Enable inner-CV threshold optimization for binary tasks (0/1)",
    )
    parser.add_argument(
        "--threshold-metric",
        choices=("balanced_accuracy", "macro_f1"),
        default="balanced_accuracy",
        help="Metric used to pick binary decision threshold when --optimize-threshold=1",
    )
    parser.add_argument(
        "--threshold-grid",
        type=str,
        default=None,
        help=(
            "Comma-separated threshold candidates for binary optimization, "
            "e.g. 0.10,0.15,0.20,...,0.90. Uses default grid when omitted."
        ),
    )
    parser.add_argument(
        "--fixed-threshold",
        type=float,
        default=0.5,
        help="Fixed binary decision threshold used when --optimize-threshold=0",
    )
    parser.add_argument(
        "--stim-pooling",
        choices=("mean", "median", "trimmed_mean", "attention"),
        default="mean",
        help="Stimulus-level pooling method for --train-level stimulus EEG runs",
    )
    parser.add_argument(
        "--trim-ratio",
        type=float,
        default=0.2,
        help="Trim ratio for --stim-pooling trimmed_mean (fraction removed per tail)",
    )
    parser.add_argument(
        "--stim-classifier",
        choices=("linear", "mlp"),
        default="linear",
        help="Classifier head on pooled stimulus features (linear or small MLP)",
    )
    parser.add_argument(
        "--fbcsp-head",
        choices=("linear", "mlp", "bottleneck_mlp", "gated_mlp"),
        default="linear",
        help="Stimulus classifier head variant for FBCSP stimulus-level mean pooling runs",
    )
    parser.add_argument(
        "--fbcsp-bottleneck-dim",
        type=int,
        default=32,
        help="Hidden bottleneck dimension for --fbcsp-head bottleneck_mlp",
    )
    parser.add_argument(
        "--fbcsp-dropout",
        type=float,
        default=0.2,
        help="Dropout for FBCSP stimulus heads (mlp/bottleneck_mlp/gated_mlp)",
    )
    parser.add_argument(
        "--loss-type",
        choices=("ce", "weighted_ce", "focal"),
        default="ce",
        help="Loss for trainable stimulus heads",
    )
    parser.add_argument(
        "--focal-gamma",
        type=float,
        default=2.0,
        help="Focal-loss gamma when --loss-type focal",
    )
    parser.add_argument(
        "--class-balance",
        choices=("none", "inverse_freq", "effective_num"),
        default="none",
        help="Class balancing scheme for weighted_ce/focal losses",
    )
    parser.add_argument(
        "--stim-enhancer",
        choices=("none", "channel_gate", "residual_mlp"),
        default="none",
        help="Optional tiny residual enhancer for stimulus pooled features",
    )
    parser.add_argument(
        "--enhancer-hidden-dim",
        type=int,
        default=32,
        help="Hidden dimension for stimulus enhancer block",
    )
    parser.add_argument(
        "--enhancer-dropout",
        type=float,
        default=0.1,
        help="Dropout for stimulus enhancer block",
    )
    parser.add_argument(
        "--mlp-hidden-dim",
        type=int,
        default=64,
        help="Hidden dimension for stimulus MLP head / DeepSets MLP blocks",
    )
    parser.add_argument(
        "--mlp-dropout",
        type=float,
        default=0.2,
        help="Dropout for stimulus MLP head / DeepSets",
    )
    parser.add_argument(
        "--mlp-epochs",
        type=int,
        default=60,
        help="Max training epochs for stimulus MLP head / DeepSets",
    )
    parser.add_argument(
        "--mlp-lr",
        type=float,
        default=1e-3,
        help="Learning rate for stimulus MLP head / DeepSets",
    )
    parser.add_argument(
        "--mlp-weight-decay",
        type=float,
        default=1e-4,
        help="Weight decay for stimulus MLP head / DeepSets",
    )
    parser.add_argument(
        "--mlp-patience",
        type=int,
        default=10,
        help="Early stopping patience for stimulus MLP head / DeepSets",
    )
    parser.add_argument(
        "--eeg-dl-model",
        choices=("none", "eegnet", "deepsets", "cnn_gru", "cnn_tcn"),
        default="none",
        help="Optional EEG DL baseline mode used with --model riemann",
    )
    parser.add_argument(
        "--eegnet-input",
        choices=("raw", "psd"),
        default="raw",
        help="Input representation for EEGNet baseline",
    )
    parser.add_argument(
        "--eegnet-epochs",
        type=int,
        default=80,
        help="Max training epochs for EEGNet baseline",
    )
    parser.add_argument(
        "--eegnet-lr",
        type=float,
        default=1e-3,
        help="Learning rate for EEGNet baseline",
    )
    parser.add_argument(
        "--eegnet-weight-decay",
        type=float,
        default=1e-4,
        help="Weight decay for EEGNet baseline",
    )
    parser.add_argument(
        "--eegnet-dropout",
        type=float,
        default=0.25,
        help="Dropout for EEGNet baseline",
    )
    parser.add_argument(
        "--eegnet-patience",
        type=int,
        default=12,
        help="Early stopping patience for EEGNet baseline",
    )
    parser.add_argument(
        "--dl-hidden-dim",
        type=int,
        default=64,
        help="Hidden dimension for CNN+GRU/TCN temporal DL baselines",
    )
    parser.add_argument(
        "--dl-dropout",
        type=float,
        default=0.25,
        help="Dropout for CNN+GRU/TCN temporal DL baselines",
    )
    parser.add_argument(
        "--dl-epochs",
        type=int,
        default=80,
        help="Max training epochs for CNN+GRU/TCN temporal DL baselines",
    )
    parser.add_argument(
        "--dl-lr",
        type=float,
        default=1e-3,
        help="Learning rate for CNN+GRU/TCN temporal DL baselines",
    )
    parser.add_argument(
        "--dl-weight-decay",
        type=float,
        default=1e-4,
        help="Weight decay for CNN+GRU/TCN temporal DL baselines",
    )
    parser.add_argument(
        "--dl-patience",
        type=int,
        default=12,
        help="Early stopping patience for CNN+GRU/TCN temporal DL baselines",
    )
    parser.add_argument(
        "--tcn-hidden-dim",
        type=int,
        default=64,
        help="Hidden dimension for cnn_tcn baseline",
    )
    parser.add_argument(
        "--tcn-dropout",
        type=float,
        default=0.25,
        help="Dropout for cnn_tcn baseline",
    )
    parser.add_argument(
        "--tcn-epochs",
        type=int,
        default=80,
        help="Max training epochs for cnn_tcn baseline",
    )
    parser.add_argument(
        "--tcn-lr",
        type=float,
        default=1e-3,
        help="Learning rate for cnn_tcn baseline",
    )
    parser.add_argument(
        "--tcn-weight-decay",
        type=float,
        default=1e-4,
        help="Weight decay for cnn_tcn baseline",
    )
    parser.add_argument(
        "--tcn-patience",
        type=int,
        default=12,
        help="Early stopping patience for cnn_tcn baseline",
    )
    parser.add_argument(
        "--set-pooling",
        choices=("mean", "sum"),
        default="mean",
        help="Pooling mode for DeepSets over row-level stimulus bags",
    )
    parser.add_argument(
        "--attn-hidden-dim",
        type=int,
        default=32,
        help="Hidden dimension for stimulus attention pooling scorer",
    )
    parser.add_argument(
        "--attn-dropout",
        type=float,
        default=0.1,
        help="Dropout for attention pooling model",
    )
    parser.add_argument(
        "--attn-epochs",
        type=int,
        default=50,
        help="Max epochs for attention pooling training",
    )
    parser.add_argument(
        "--attn-lr",
        type=float,
        default=1e-3,
        help="Learning rate for attention pooling training",
    )
    parser.add_argument(
        "--attn-weight-decay",
        type=float,
        default=1e-4,
        help="Weight decay for attention pooling training",
    )
    parser.add_argument(
        "--attn-patience",
        type=int,
        default=8,
        help="Early stopping patience for attention pooling training",
    )
    parser.add_argument(
        "--eeg-feature-set",
        type=str,
        default="bandpower",
        help=(
            "EEG feature set for traditional models. "
            "Examples: bandpower, bandpower+faa, bandpower+roi, bandpower+roi+faa"
        ),
    )
    parser.add_argument(
        "--channel-names",
        type=Path,
        default=None,
        help=(
            "Optional channel names txt/csv. txt: one channel name per line. "
            "csv: one per line or column ch_name."
        ),
    )
    parser.add_argument(
        "--faa-pairs",
        type=str,
        default=None,
        help="Optional FAA channel pairs, format: F3:F4,F7:F8 (left:right pairs)",
    )
    parser.add_argument(
        "--roi-map",
        type=Path,
        default=None,
        help="Optional ROI channel map file (JSON or YAML) overriding default ROI map",
    )
    parser.add_argument(
        "--riemann-classifier",
        choices=("tslogreg", "mdm", "fgmdm"),
        default="tslogreg",
        help="Riemann backend when --model riemann",
    )
    parser.add_argument(
        "--riemann-cov-estimator",
        choices=("oas", "ledoit_wolf", "scm"),
        default="oas",
        help="Covariance estimator for Riemann models",
    )
    parser.add_argument(
        "--riemann-pre-bandpass-low-hz",
        type=float,
        default=1.0,
        help="Pre-filter lower cutoff (Hz) before filterbank for Riemann models",
    )
    parser.add_argument(
        "--riemann-pre-bandpass-high-hz",
        type=float,
        default=40.0,
        help="Pre-filter upper cutoff (Hz) before filterbank for Riemann models",
    )
    parser.add_argument(
        "--riemann-notch-hz",
        type=float,
        default=0.0,
        help="Optional notch frequency (Hz) for Riemann preprocessing; 0 disables",
    )
    parser.add_argument(
        "--riemann-notch-q",
        type=float,
        default=30.0,
        help="Q-factor for Riemann notch filter",
    )
    parser.add_argument(
        "--riemann-train-channel-zscore",
        type=int,
        choices=(0, 1),
        default=1,
        help="Apply train-only channel z-score normalization for Riemann models (0/1)",
    )
    parser.add_argument(
        "--split-strategy",
        choices=("groupkfold", "loso"),
        default="groupkfold",
        help="Split strategy for evaluation",
    )
    parser.add_argument(
        "--label-scheme",
        choices=("fine", "four", "va", "quadrant"),
        default="fine",
        help=(
            "Label mapping scheme. quadrant=HVHA/HVLA/LVHA/LVLA. "
            "For va, if --va-mapping is omitted, built-in quadrant mapping is used."
        ),
    )
    parser.add_argument(
        "--use-hf-data",
        type=int,
        choices=(0, 1),
        default=0,
        help="Use HuggingFace dataset (download if needed) and auto-generate events CSV (0/1)",
    )
    parser.add_argument(
        "--hf-local-root",
        type=Path,
        default=LOCAL_DATA_ROOT,
        help="Local root for HuggingFace dataset cache",
    )
    parser.add_argument(
        "--use-prosody",
        type=int,
        choices=(0, 1),
        default=0,
        help="Whether to include audio prosody features (0/1)",
    )
    parser.add_argument(
        "--prosody-only",
        type=int,
        choices=(0, 1),
        default=0,
        help="Use prosody features only (valid for logreg/svm only)",
    )
    parser.add_argument(
        "--va-mapping",
        type=Path,
        default=None,
        help="Optional CSV mapping for valence/arousal labels",
    )
    parser.add_argument(
        "--diagnostics",
        type=int,
        choices=(0, 1),
        default=0,
        help="Enable diagnostics subsets based on prosody uncertainty (0/1)",
    )
    parser.add_argument(
        "--uncertainty-metric",
        choices=("maxprob", "margin", "entropy"),
        default="maxprob",
        help="Prosody uncertainty metric for diagnostics/correction",
    )
    parser.add_argument(
        "--uncertainty-threshold",
        type=float,
        default=0.6,
        help="Confidence threshold for diagnostics/correction routing",
    )
    parser.add_argument(
        "--eval-protocol",
        choices=("cross_stim", "within_subject_stim"),
        default="cross_stim",
        help="Evaluation protocol: default cross-stimulus or within-subject stimulus-disjoint CV",
    )
    parser.add_argument(
        "--adapt",
        choices=("none", "kshot"),
        default="none",
        help="Subject adaptation mode (used in within_subject_stim)",
    )
    parser.add_argument(
        "--adapt-k",
        type=int,
        default=5,
        help="k for k-shot adaptation (number of train stimulus groups used for calibration)",
    )
    parser.add_argument(
        "--fbcsp-n-components",
        type=int,
        default=4,
        help="Number of CSP components per class and band for FBCSP models",
    )
    parser.add_argument(
        "--fbcsp-oversample",
        choices=("none", "random"),
        default=None,
        help=(
            "FBCSP train-fold oversampling mode. Default is random for fbcsp_lda and "
            "none for other EEG backends."
        ),
    )
    parser.add_argument(
        "--calibration",
        choices=("none", "temperature", "isotonic"),
        default="temperature",
        help="Probability calibration before stacking/moe gating",
    )
    parser.add_argument(
        "--calibration-min-samples",
        type=int,
        default=100,
        help="Minimum calibration samples required before isotonic is allowed",
    )
    parser.add_argument(
        "--eeg-bands",
        type=str,
        default=None,
        help=(
            "Optional EEG filterbank definition. Format: "
            "delta:1-4,theta:4-8,alpha:8-13,beta:13-30,gamma:30-45"
        ),
    )
    parser.add_argument(
        "--time-window",
        choices=("full", "early", "late"),
        default="full",
        help="Epoch time-window preset: full=0-4s, early=0.2-2.2s, late=1.0-4.0s",
    )
    parser.add_argument(
        "--tmin",
        type=float,
        default=0.0,
        help="Epoch start time (seconds) before EEG feature extraction",
    )
    parser.add_argument(
        "--tmax",
        type=float,
        default=4.0,
        help="Epoch end time (seconds) before EEG feature extraction",
    )
    parser.add_argument(
        "--fusion-model",
        choices=(
            "none",
            "residual_gate",
            "residual_gate_crnn",
            "token_transformer_crnn",
            "token_transformer",
            "crnn_residual",
            "two_stage_gate",
        ),
        default="none",
        help="Prosody+EEG fusion refinement mode for trainable_arousal experiments",
    )
    parser.add_argument(
        "--gate-hidden-dim",
        type=int,
        default=16,
        help="Hidden dimension for residual gate MLP",
    )
    parser.add_argument(
        "--gate-dropout",
        type=float,
        default=0.1,
        help="Dropout for residual gate MLP",
    )
    parser.add_argument(
        "--gate-zero-init",
        type=int,
        choices=(0, 1),
        default=1,
        help="Use zero/identity-friendly initialization for residual gate (0/1)",
    )
    parser.add_argument(
        "--transformer-hidden-dim",
        type=int,
        default=32,
        help="Hidden dimension for token transformer correction model",
    )
    parser.add_argument(
        "--transformer-heads",
        type=int,
        default=2,
        help="Number of attention heads for token transformer correction model",
    )
    parser.add_argument(
        "--transformer-layers",
        type=int,
        default=1,
        help="Number of encoder layers for token transformer correction model",
    )
    parser.add_argument(
        "--transformer-dropout",
        type=float,
        default=0.1,
        help="Dropout for token transformer correction model",
    )
    parser.add_argument(
        "--crnn-hidden-dim",
        type=int,
        default=64,
        help="Hidden dimension for CRNN EEG encoder in residual fusion",
    )
    parser.add_argument(
        "--crnn-dropout",
        type=float,
        default=0.25,
        help="Dropout for CRNN EEG encoder in residual fusion",
    )
    parser.add_argument(
        "--crnn-epochs",
        type=int,
        default=80,
        help="Max training epochs for CRNN residual fusion",
    )
    parser.add_argument(
        "--crnn-lr",
        type=float,
        default=1e-3,
        help="Learning rate for CRNN residual fusion",
    )
    parser.add_argument(
        "--crnn-weight-decay",
        type=float,
        default=1e-4,
        help="Weight decay for CRNN residual fusion",
    )
    parser.add_argument(
        "--crnn-patience",
        type=int,
        default=12,
        help="Early stopping patience for CRNN residual fusion",
    )
    parser.add_argument(
        "--two-stage-mode",
        choices=("replace", "residual"),
        default="residual",
        help="Correction mode for two-stage fusion",
    )
    parser.add_argument(
        "--wrong-detector-hidden-dim",
        type=int,
        default=16,
        help="Hidden dimension for prosody_wrong detector in two-stage fusion",
    )
    parser.add_argument(
        "--wrong-detector-threshold",
        type=float,
        default=0.5,
        help="Decision threshold for prosody_wrong detector",
    )
    parser.add_argument("--max-epochs", type=int, default=50, help="Maximum epochs for deep models")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size for deep models")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate for deep models")
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-4,
        help="Weight decay for deep models",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=10,
        help="Early stopping patience (epochs) for deep models",
    )
    parser.add_argument(
        "--val-fraction",
        type=float,
        default=0.2,
        help="Validation split fraction from training data",
    )
    parser.add_argument(
        "--use-dann",
        type=int,
        choices=(0, 1),
        default=0,
        help="Enable domain adversarial head (0/1)",
    )
    parser.add_argument(
        "--dann-lambda",
        type=float,
        default=0.1,
        help="Domain adversarial loss weight",
    )
    parser.add_argument(
        "--dann-hidden",
        type=int,
        default=128,
        help="Hidden dimension for domain adversarial head",
    )
    parser.add_argument("--log-level", default="INFO", help="Logging level")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=getattr(logging, str(args.log_level).upper(), logging.INFO))
    from eeg_audio_benchmark.emotion_classification.evaluation import (
        run_emotion_baseline,
        run_label_parsing_checks,
    )

    run_label_parsing_checks()

    va_mapping = None
    if args.va_mapping is not None:
        import pandas as pd

        mapping_df = pd.read_csv(args.va_mapping)
        if not {"emotion", "label"} <= set(mapping_df.columns):
            raise ValueError("--va-mapping CSV must include 'emotion' and 'label' columns")
        va_mapping = dict(zip(mapping_df["emotion"].astype(str), mapping_df["label"].astype(str)))

    events_path = args.events_csv if args.events_csv is not None else args.events
    eeg_root = args.eeg_root
    if bool(args.use_hf_data):
        from eeg_audio_benchmark.hf_data import ensure_local_dataset
        from eeg_audio_benchmark.emotion_classification.hf_events import (
            build_emotion_events_from_hf,
        )

        if args.eeg_root is not None:
            logging.info("Ignoring --eeg-root because --use-hf-data is enabled.")
        hf_root = ensure_local_dataset(local_root=args.hf_local_root)
        if events_path is None:
            events_path = build_emotion_events_from_hf(
                hf_root=hf_root,
                output_path=hf_root / "events_emotion.csv",
            )
        else:
            candidate = events_path if events_path.is_absolute() else hf_root / events_path
            if candidate.exists():
                events_path = candidate
            elif not events_path.exists():
                raise FileNotFoundError(
                    f"Provided --events-csv/--events path not found: {events_path}"
                )
        eeg_root = hf_root
        logging.info("Using HF dataset root: %s", hf_root)
        logging.info("Using emotion events CSV: %s", events_path)
    elif events_path is None or eeg_root is None:
        raise ValueError("--events and --eeg-root are required unless --use-hf-data=1")

    run_emotion_baseline(
        events_path=events_path,
        eeg_root=eeg_root,
        output_dir=args.out,
        n_splits=args.n_splits,
        seed=args.seed,
        label_scheme=args.label_scheme,
        use_prosody=bool(args.use_prosody),
        prosody_only=bool(args.prosody_only),
        va_mapping=va_mapping,
        model=args.model,
        split_strategy=args.split_strategy,
        max_epochs=args.max_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        patience=args.patience,
        val_fraction=args.val_fraction,
        use_dann=bool(args.use_dann),
        dann_lambda=args.dann_lambda,
        dann_hidden=args.dann_hidden,
        cv_group_by=args.cv_group_by,
        eeg_feature_set=args.eeg_feature_set,
        channel_names_path=args.channel_names,
        faa_pairs=args.faa_pairs,
        roi_map_path=args.roi_map,
        riemann_classifier=args.riemann_classifier,
        riemann_cov_estimator=args.riemann_cov_estimator,
        riemann_pre_bandpass_low_hz=args.riemann_pre_bandpass_low_hz,
        riemann_pre_bandpass_high_hz=args.riemann_pre_bandpass_high_hz,
        riemann_notch_hz=args.riemann_notch_hz,
        riemann_notch_q=args.riemann_notch_q,
        riemann_train_channel_zscore=bool(args.riemann_train_channel_zscore),
        class_weight=args.class_weight,
        target=args.target,
        label_column=args.label_column,
        drop_empty_labels=bool(args.drop_empty_labels),
        task_type=args.task_type,
        train_level=args.train_level,
        optimize_threshold=bool(args.optimize_threshold),
        threshold_metric=args.threshold_metric,
        threshold_grid=args.threshold_grid,
        fixed_threshold=args.fixed_threshold,
        stim_pooling=args.stim_pooling,
        trim_ratio=args.trim_ratio,
        stim_classifier=args.stim_classifier,
        fbcsp_head=args.fbcsp_head,
        fbcsp_bottleneck_dim=args.fbcsp_bottleneck_dim,
        fbcsp_dropout=args.fbcsp_dropout,
        loss_type=args.loss_type,
        focal_gamma=args.focal_gamma,
        class_balance=args.class_balance,
        stim_enhancer=args.stim_enhancer,
        enhancer_hidden_dim=args.enhancer_hidden_dim,
        enhancer_dropout=args.enhancer_dropout,
        mlp_hidden_dim=args.mlp_hidden_dim,
        mlp_dropout=args.mlp_dropout,
        mlp_epochs=args.mlp_epochs,
        mlp_lr=args.mlp_lr,
        mlp_weight_decay=args.mlp_weight_decay,
        mlp_patience=args.mlp_patience,
        eeg_dl_model=args.eeg_dl_model,
        eegnet_input=args.eegnet_input,
        eegnet_epochs=args.eegnet_epochs,
        eegnet_lr=args.eegnet_lr,
        eegnet_weight_decay=args.eegnet_weight_decay,
        eegnet_dropout=args.eegnet_dropout,
        eegnet_patience=args.eegnet_patience,
        dl_hidden_dim=args.dl_hidden_dim,
        dl_dropout=args.dl_dropout,
        dl_epochs=args.dl_epochs,
        dl_lr=args.dl_lr,
        dl_weight_decay=args.dl_weight_decay,
        dl_patience=args.dl_patience,
        tcn_hidden_dim=args.tcn_hidden_dim,
        tcn_dropout=args.tcn_dropout,
        tcn_epochs=args.tcn_epochs,
        tcn_lr=args.tcn_lr,
        tcn_weight_decay=args.tcn_weight_decay,
        tcn_patience=args.tcn_patience,
        fusion_model=args.fusion_model,
        gate_hidden_dim=args.gate_hidden_dim,
        gate_dropout=args.gate_dropout,
        gate_zero_init=bool(args.gate_zero_init),
        transformer_hidden_dim=args.transformer_hidden_dim,
        transformer_heads=args.transformer_heads,
        transformer_layers=args.transformer_layers,
        transformer_dropout=args.transformer_dropout,
        crnn_hidden_dim=args.crnn_hidden_dim,
        crnn_dropout=args.crnn_dropout,
        crnn_epochs=args.crnn_epochs,
        crnn_lr=args.crnn_lr,
        crnn_weight_decay=args.crnn_weight_decay,
        crnn_patience=args.crnn_patience,
        two_stage_mode=args.two_stage_mode,
        wrong_detector_hidden_dim=args.wrong_detector_hidden_dim,
        wrong_detector_threshold=args.wrong_detector_threshold,
        set_pooling=args.set_pooling,
        attn_hidden_dim=args.attn_hidden_dim,
        attn_dropout=args.attn_dropout,
        attn_epochs=args.attn_epochs,
        attn_lr=args.attn_lr,
        attn_weight_decay=args.attn_weight_decay,
        attn_patience=args.attn_patience,
        diagnostics=bool(args.diagnostics),
        uncertainty_metric=args.uncertainty_metric,
        uncertainty_threshold=args.uncertainty_threshold,
        eval_protocol=args.eval_protocol,
        adapt=args.adapt,
        adapt_k=args.adapt_k,
        eeg_model=args.eeg_model,
        stacking_eeg_expert=args.stacking_eeg_expert,
        stacking_eeg_experts=args.stacking_eeg_experts,
        fbcsp_n_components=args.fbcsp_n_components,
        fbcsp_oversample=args.fbcsp_oversample,
        calibration=args.calibration,
        calibration_min_samples=args.calibration_min_samples,
        eeg_bands=args.eeg_bands,
        time_window=args.time_window,
        tmin=args.tmin,
        tmax=args.tmax,
    )


if __name__ == "__main__":
    main()
