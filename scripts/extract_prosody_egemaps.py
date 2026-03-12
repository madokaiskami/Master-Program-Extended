#!/usr/bin/env python
"""Extract stimulus-level prosody features (openSMILE eGeMAPS with fallback)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.io import wavfile

try:
    from eeg_audio_benchmark.emotion_classification.features import compute_prosody_features
except Exception:
    import sys

    repo_root = Path(__file__).resolve().parents[1]
    src_dir = repo_root / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    from eeg_audio_benchmark.emotion_classification.features import compute_prosody_features


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events-csv", type=Path, required=True, help="Events CSV")
    parser.add_argument(
        "--hf-root",
        type=Path,
        default=None,
        help="Optional HF root for resolving relative audio paths",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("cache/prosody_egemaps.parquet"),
        help="Output feature cache path",
    )
    parser.add_argument(
        "--overwrite",
        type=int,
        choices=(0, 1),
        default=0,
        help="Overwrite output file if it exists",
    )
    return parser.parse_args()


def _resolve_audio_path(audio_file: str, events_csv: Path, hf_root: Optional[Path]) -> Path:
    candidate = Path(str(audio_file))
    if candidate.is_absolute() and candidate.exists():
        return candidate

    search_roots = [events_csv.parent]
    if hf_root is not None:
        search_roots.extend([hf_root, hf_root / "raw" / "audio", hf_root / "raw" / "audio" / "stimuli"])

    for root in search_roots:
        path = (root / candidate).resolve()
        if path.exists():
            return path
        filename_path = (root / candidate.name).resolve()
        if filename_path.exists():
            return filename_path

    return (events_csv.parent / candidate).resolve()


def _extract_opensmile(path: Path) -> Tuple[np.ndarray, List[str]]:
    import opensmile  # type: ignore

    smile = opensmile.Smile(
        feature_set=opensmile.FeatureSet.eGeMAPSv02,
        feature_level=opensmile.FeatureLevel.Functionals,
    )
    frame = smile.process_file(str(path))
    values = frame.iloc[0].to_numpy(dtype=np.float32)
    names = [str(col) for col in frame.columns.tolist()]
    return values, names


def _extract_fallback(path: Path) -> Tuple[np.ndarray, List[str]]:
    sr, audio = wavfile.read(path)
    audio = np.asarray(audio)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if np.issubdtype(audio.dtype, np.integer):
        max_val = max(np.iinfo(audio.dtype).max, 1)
        audio = audio.astype(np.float32) / float(max_val)
    else:
        audio = audio.astype(np.float32)
    values, names = compute_prosody_features(audio=audio, sr=int(sr))
    names = [f"fallback_{name}" for name in names]
    return values.astype(np.float32), names


def main() -> None:
    args = _parse_args()
    output_path = args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() and not bool(args.overwrite):
        print(f"[SKIP] output exists: {output_path}")
        return

    events = pd.read_csv(args.events_csv)
    required = {"stim_id", "audio_file"}
    missing = required - set(events.columns)
    if missing:
        raise ValueError(f"Missing required columns in events CSV: {sorted(missing)}")

    unique = events[["stim_id", "audio_file"]].drop_duplicates().reset_index(drop=True)

    use_opensmile = False
    try:
        import opensmile  # noqa: F401

        use_opensmile = True
    except Exception:
        use_opensmile = False
    extractor_name = "opensmile_egemaps_v02" if use_opensmile else "fallback_prosody"
    print(f"Extractor: {extractor_name}")

    rows: List[Dict[str, object]] = []
    feature_names: Optional[List[str]] = None
    for row in unique.itertuples(index=False):
        stim_id = str(row.stim_id)
        audio_file = str(row.audio_file)
        audio_path = _resolve_audio_path(audio_file, args.events_csv, args.hf_root)
        if not audio_path.exists():
            print(f"[WARN] Missing audio, skipping: {audio_path}")
            continue

        if use_opensmile:
            values, names = _extract_opensmile(audio_path)
            names = [f"egemaps_{name}" for name in names]
        else:
            values, names = _extract_fallback(audio_path)
        if feature_names is None:
            feature_names = names
        elif len(feature_names) != len(names):
            raise RuntimeError(
                f"Feature dimension mismatch: expected {len(feature_names)}, got {len(names)} at {audio_path}"
            )

        item: Dict[str, object] = {
            "stim_id": stim_id,
            "audio_file": audio_file,
            "audio_path": str(audio_path),
            "extractor": extractor_name,
        }
        for idx, name in enumerate(feature_names):
            item[name] = float(values[idx])
        rows.append(item)

    features_df = pd.DataFrame(rows)
    if features_df.empty:
        raise RuntimeError("No prosody features were extracted.")
    features_df.to_parquet(output_path, index=False)
    print(f"Extracted rows: {len(features_df)}")
    print(f"Feature dims: {len(feature_names or [])}")
    print(f"Wrote: {output_path}")


if __name__ == "__main__":
    main()
