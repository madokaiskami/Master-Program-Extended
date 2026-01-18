"""Label parsing helpers for emotion classification."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, Optional


@dataclass(frozen=True)
class StimulusLabel:
    gender: str
    emotion: str


_LABEL_PATTERN = re.compile(r"^(Women|Men)([A-Za-z]+?)(\d+)?$")


def parse_stimulus_label(stim_id: str) -> StimulusLabel:
    """Parse stimulus identifier into gender/emotion labels."""

    match = _LABEL_PATTERN.match(stim_id)
    if not match:
        raise ValueError(
            f"Stimulus id '{stim_id}' does not match expected pattern Women|Men<Emotion><Index>"
        )
    gender, emotion, _ = match.groups()
    return StimulusLabel(gender=gender, emotion=emotion)


FOUR_CLASS_MAPPING: Dict[str, str] = {
    "Anger": "negative",
    "Disgust": "negative",
    "Fear": "negative",
    "Grief": "negative",
    "Sad": "negative",
    "Happy": "positive",
    "Joy": "positive",
    "Love": "positive",
    "Pleasure": "positive",
    "Relaxation": "calm",
    "Neutral": "calm",
    "Surprise": "surprise",
    "Awe": "surprise",
    "Confidence": "positive",
}


def map_emotion_label(
    label: StimulusLabel,
    scheme: str = "fine",
    va_mapping: Optional[Dict[str, str]] = None,
) -> str:
    """Map a fine-grained label to the requested scheme."""

    if scheme == "fine":
        return label.emotion
    if scheme == "four":
        return FOUR_CLASS_MAPPING.get(label.emotion, label.emotion)
    if scheme == "va":
        if va_mapping is None:
            raise ValueError("Valence/arousal mapping table must be provided for scheme 'va'.")
        if label.emotion not in va_mapping:
            raise ValueError(f"Missing valence/arousal mapping for emotion '{label.emotion}'.")
        return va_mapping[label.emotion]
    raise ValueError(f"Unknown label scheme: {scheme}")
