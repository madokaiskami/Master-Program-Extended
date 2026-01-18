"""Label parsing helpers for emotion classification."""

from __future__ import annotations

import re
from dataclasses import dataclass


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
