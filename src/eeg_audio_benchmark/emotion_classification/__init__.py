"""Emotion classification baseline utilities."""

from .data import build_epoch_dataset
from .evaluation import run_emotion_baseline, run_label_parsing_checks
from .labels import parse_stimulus_label

__all__ = [
    "build_epoch_dataset",
    "parse_stimulus_label",
    "run_emotion_baseline",
    "run_label_parsing_checks",
]
