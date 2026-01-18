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

    run_emotion_baseline(
        events_path=args.events,
        eeg_root=args.eeg_root,
        output_dir=args.out,
        n_splits=args.n_splits,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
