"""Train EEG emotion classification baselines."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path


def _ensure_repo_on_path() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    src_root = repo_root / "src"
    if str(src_root) not in sys.path:
        sys.path.insert(0, str(src_root))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train EEG emotion classification baselines")
    parser.add_argument("--events", type=Path, required=True, help="Path to events CSV")
    parser.add_argument("--eeg-root", type=Path, required=True, help="Root directory with EEG files")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for metrics")
    parser.add_argument("--n-splits", type=int, default=5, help="Number of GroupKFold splits")
    parser.add_argument("--seed", type=int, default=7, help="Random seed")
    parser.add_argument(
        "--model",
        choices=("logreg", "svm", "eegnet", "deepconv"),
        default="logreg",
        help="Classifier backend to train",
    )
    parser.add_argument(
        "--split-strategy",
        choices=("groupkfold", "loso"),
        default="groupkfold",
        help="Split strategy for evaluation",
    )
    parser.add_argument(
        "--label-scheme",
        choices=("fine", "four", "va"),
        default="fine",
        help="Label mapping scheme",
    )
    parser.add_argument(
        "--use-prosody",
        type=int,
        choices=(0, 1),
        default=0,
        help="Whether to include audio prosody features (0/1)",
    )
    parser.add_argument(
        "--va-mapping",
        type=Path,
        default=None,
        help="Optional CSV mapping for valence/arousal labels",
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
    _ensure_repo_on_path()

    from eeg_audio_benchmark.emotion_classification import (
        run_emotion_baseline,
        run_label_parsing_checks,
    )

    args = parse_args()
    logging.basicConfig(level=getattr(logging, str(args.log_level).upper(), logging.INFO))

    run_label_parsing_checks()

    va_mapping = None
    if args.label_scheme == "va":
        if args.va_mapping is None:
            raise ValueError("--va-mapping is required when --label-scheme=va")
        import pandas as pd

        mapping_df = pd.read_csv(args.va_mapping)
        if not {"emotion", "label"} <= set(mapping_df.columns):
            raise ValueError("--va-mapping CSV must include 'emotion' and 'label' columns")
        va_mapping = dict(zip(mapping_df["emotion"].astype(str), mapping_df["label"].astype(str)))

    run_emotion_baseline(
        events_path=args.events,
        eeg_root=args.eeg_root,
        output_dir=args.out,
        n_splits=args.n_splits,
        seed=args.seed,
        label_scheme=args.label_scheme,
        use_prosody=bool(args.use_prosody),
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
    )


if __name__ == "__main__":
    main()
