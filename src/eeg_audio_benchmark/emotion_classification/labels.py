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

QUADRANT_LABELS = {"HVHA", "HVLA", "LVHA", "LVLA"}

QUADRANT_MAPPING: Dict[str, str] = {
    "Admiration": "HVHA",
    "Confidence": "HVLA",
    "Confusion": "LVLA",
    "Doubt": "LVLA",
    "Fear": "LVHA",
    "Fury": "LVHA",
    "Grief": "LVLA",
    "Hate": "LVHA",
    "Hope": "HVHA",
    "Interest": "HVLA",
    "Joy": "HVHA",
    "Love": "HVHA",
    "Neglect": "LVLA",
    "Sadness": "LVLA",
    "Serenity": "HVLA",
    "Surprise": "HVHA",
}


def _map_with_mapping(
    emotion: str,
    mapping: Dict[str, str],
    *,
    scheme: str,
) -> str:
    if emotion not in mapping:
        raise ValueError(
            f"Missing mapping for emotion '{emotion}' under scheme '{scheme}'. "
            "Provide --va-mapping or extend the mapping table."
        )
    return mapping[emotion]


def run_quadrant_mapping_checks() -> None:
    expected_emotions = {
        "Admiration",
        "Confidence",
        "Confusion",
        "Doubt",
        "Fear",
        "Fury",
        "Grief",
        "Hate",
        "Hope",
        "Interest",
        "Joy",
        "Love",
        "Neglect",
        "Sadness",
        "Serenity",
        "Surprise",
    }
    missing = sorted(expected_emotions - set(QUADRANT_MAPPING))
    if missing:
        raise AssertionError(f"Quadrant mapping missing emotions: {missing}")

    for emotion in sorted(expected_emotions):
        label = _map_with_mapping(emotion, QUADRANT_MAPPING, scheme="quadrant")
        if label not in QUADRANT_LABELS:
            raise AssertionError(
                f"Quadrant mapping produced invalid label for {emotion}: {label}"
            )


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
    if scheme == "quadrant":
        return _map_with_mapping(label.emotion, QUADRANT_MAPPING, scheme="quadrant")
    if scheme == "va":
        mapping = va_mapping if va_mapping is not None else QUADRANT_MAPPING
        return _map_with_mapping(label.emotion, mapping, scheme="va")
    raise ValueError(f"Unknown label scheme: {scheme}")
