#!/usr/bin/env python
"""Build high-confidence clean-4 quadrant labels from events CSV."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Set, Tuple

import pandas as pd

DEFAULT_CLEAN4: Dict[str, List[str]] = {
    "HVHA": ["Joy", "Love"],
    "HVLA": ["Serenity"],
    "LVHA": ["Fear", "Fury", "Hate"],
    "LVLA": ["Sadness", "Grief", "Neglect"],
}

DEFAULT_DROP: Set[str] = {
    "Surprise",
    "Interest",
    "Admiration",
    "Confidence",
    "Confusion",
    "Doubt",
    "Hope",
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", type=Path, required=True, help="Input events CSV")
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=None,
        help="Output CSV path (default: sibling events_clean4.csv)",
    )
    parser.add_argument(
        "--mapping-json",
        type=Path,
        default=None,
        help=(
            "Optional mapping JSON. Supports either "
            "{quadrant: [emotion...], ...} or {emotion: quadrant, ...}. "
            "Optional key 'drop': [emotion...] is also supported."
        ),
    )
    parser.add_argument(
        "--drop-emotions",
        type=str,
        default="",
        help="Optional comma-separated extra emotions to drop as ambiguous.",
    )
    return parser.parse_args()


def _normalize_emotion_token(value: object) -> Optional[str]:
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none"}:
        return None
    cleaned = re.sub(r"[^A-Za-z]", "", text)
    if not cleaned:
        return None
    return cleaned[:1].upper() + cleaned[1:].lower()


def _parse_emotion_from_stim_id(stim_id: object) -> Optional[str]:
    text = str(stim_id).strip()
    if not text or text.lower() in {"nan", "none"}:
        return None
    text = re.sub(r"^(men|women)", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\d+$", "", text)
    return _normalize_emotion_token(text)


def _load_mapping(path: Optional[Path]) -> Tuple[Dict[str, List[str]], Set[str]]:
    if path is None:
        return dict(DEFAULT_CLEAN4), set(DEFAULT_DROP)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError("--mapping-json must be a JSON object")

    drop_values: Set[str] = set(DEFAULT_DROP)
    if "drop" in payload:
        drop_raw = payload.get("drop")
        if not isinstance(drop_raw, Iterable) or isinstance(drop_raw, (str, bytes)):
            raise ValueError("'drop' in mapping JSON must be a list of emotions")
        for item in drop_raw:
            token = _normalize_emotion_token(item)
            if token is not None:
                drop_values.add(token)

    quadrant_keys = {"HVHA", "HVLA", "LVHA", "LVLA"}
    clean4: Dict[str, List[str]] = {key: [] for key in quadrant_keys}
    if set(payload.keys()) & quadrant_keys:
        for quadrant in quadrant_keys:
            raw_list = payload.get(quadrant, [])
            if not isinstance(raw_list, Iterable) or isinstance(raw_list, (str, bytes)):
                raise ValueError(f"'{quadrant}' in mapping JSON must be a list of emotions")
            for item in raw_list:
                token = _normalize_emotion_token(item)
                if token is not None:
                    clean4[quadrant].append(token)
    else:
        for emotion, quadrant in payload.items():
            if str(emotion) == "drop":
                continue
            emotion_token = _normalize_emotion_token(emotion)
            quadrant_token = str(quadrant).strip().upper()
            if emotion_token is None:
                continue
            if quadrant_token not in quadrant_keys:
                raise ValueError(
                    f"Invalid quadrant '{quadrant}' for emotion '{emotion}'."
                )
            clean4[quadrant_token].append(emotion_token)
    return clean4, drop_values


def _emotion_to_quadrant(mapping: Mapping[str, Iterable[str]]) -> Dict[str, str]:
    lookup: Dict[str, str] = {}
    for quadrant, emotions in mapping.items():
        for emotion in emotions:
            token = _normalize_emotion_token(emotion)
            if token is None:
                continue
            lookup[token.lower()] = str(quadrant)
    return lookup


def main() -> None:
    args = _parse_args()
    input_csv = args.input_csv
    output_csv = args.output_csv or (input_csv.parent / "events_clean4.csv")

    events = pd.read_csv(input_csv)
    if "stim_id" not in events.columns:
        raise ValueError("Input CSV must contain column 'stim_id'")

    clean4_map, drop_emotions = _load_mapping(args.mapping_json)
    extra_drop = {
        token
        for token in (
            _normalize_emotion_token(item)
            for item in str(args.drop_emotions).split(",")
            if str(item).strip()
        )
        if token is not None
    }
    drop_emotions.update(extra_drop)
    lookup = _emotion_to_quadrant(clean4_map)

    emotion_words: List[Optional[str]] = []
    quadrants: List[Optional[str]] = []
    is_clean4: List[bool] = []
    drop_reason: List[str] = []

    for stim_id in events["stim_id"].tolist():
        emotion = _parse_emotion_from_stim_id(stim_id)
        emotion_words.append(emotion)
        if emotion is None:
            quadrants.append(None)
            is_clean4.append(False)
            drop_reason.append("unknown_emotion")
            continue

        quadrant = lookup.get(emotion.lower())
        if quadrant is not None:
            quadrants.append(quadrant)
            is_clean4.append(True)
            drop_reason.append("")
            continue

        quadrants.append(None)
        is_clean4.append(False)
        if emotion in drop_emotions:
            drop_reason.append("ambiguous_emotion")
        else:
            drop_reason.append("unknown_emotion")

    output = events.copy()
    output["emotion_word"] = emotion_words
    output["quadrant_clean4"] = quadrants
    output["is_clean4"] = is_clean4
    output["drop_reason"] = drop_reason
    output.to_csv(output_csv, index=False)

    kept = output.loc[output["is_clean4"] == True]  # noqa: E712
    print(f"Input rows: {len(output)}")
    print(f"Kept clean4 rows: {len(kept)}")
    if not kept.empty:
        counts = kept["quadrant_clean4"].value_counts().sort_index()
        print("Class counts (quadrant_clean4):")
        for key, value in counts.items():
            print(f"  {key}: {int(value)}")
    dropped = output.loc[output["is_clean4"] == False, "drop_reason"]  # noqa: E712
    if not dropped.empty:
        print("Drop reasons:")
        for key, value in dropped.value_counts().sort_index().items():
            label = key if str(key).strip() else "none"
            print(f"  {label}: {int(value)}")
    print(f"Wrote: {output_csv}")


if __name__ == "__main__":
    main()

