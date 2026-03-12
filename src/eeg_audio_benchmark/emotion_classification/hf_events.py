"""Build emotion baseline events CSV from local HuggingFace dataset layout."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd


def _resolve_events_context(hf_root: Path) -> Dict[Path, Tuple[str, str]]:
    manifest_path = hf_root / "manifest_raw_runs.csv"
    if not manifest_path.exists():
        return {}

    manifest = pd.read_csv(manifest_path)
    required = {"subject_id", "run_id", "events_file"}
    missing = required - set(manifest.columns)
    if missing:
        return {}

    context: Dict[Path, Tuple[str, str]] = {}
    for _, row in manifest.iterrows():
        events_file = Path(str(row["events_file"]))
        events_path = events_file if events_file.is_absolute() else hf_root / events_file
        context[events_path.resolve()] = (str(row["subject_id"]), str(row["run_id"]))
    return context


def _normalize_audio_file(audio_file: str, hf_root: Path) -> str:
    raw_value = str(audio_file).strip()
    candidate = Path(raw_value)
    if candidate.is_absolute():
        try:
            return candidate.resolve().relative_to(hf_root.resolve()).as_posix()
        except ValueError:
            return candidate.resolve().as_posix()

    candidate_paths = [
        hf_root / candidate,
        hf_root / "raw" / "audio" / candidate,
        hf_root / "raw" / "audio" / "stimuli" / candidate,
        hf_root / "raw" / "audio" / "stimuli" / candidate.name,
    ]
    for path in candidate_paths:
        if path.exists():
            try:
                return path.resolve().relative_to(hf_root.resolve()).as_posix()
            except ValueError:
                return path.resolve().as_posix()

    return (Path("raw") / "audio" / "stimuli" / candidate.name).as_posix()


def _coerce_bounds(df: pd.DataFrame, epoch_duration_sec: float) -> pd.DataFrame:
    if "onset_sec" not in df.columns:
        raise ValueError("HF events file missing required column: onset_sec")
    if "offset_sec" not in df.columns:
        df["offset_sec"] = pd.NA

    onset = pd.to_numeric(df["onset_sec"], errors="coerce")
    offset = pd.to_numeric(df["offset_sec"], errors="coerce")
    onset = onset.fillna(offset - float(epoch_duration_sec))
    offset = offset.fillna(onset + float(epoch_duration_sec))
    if onset.isna().any() or offset.isna().any():
        raise ValueError("Unable to infer onset_sec/offset_sec for one or more HF events")

    df["onset_sec"] = onset.astype(float)
    df["offset_sec"] = offset.astype(float)
    return df


def _fill_subject_run(
    df: pd.DataFrame,
    event_file: Path,
    context: Dict[Path, Tuple[str, str]],
) -> pd.DataFrame:
    subject_id: Optional[str] = None
    run_id: Optional[str] = None
    if event_file.resolve() in context:
        subject_id, run_id = context[event_file.resolve()]

    if "subject_id" not in df.columns:
        if subject_id is None:
            raise ValueError(
                f"HF events file {event_file} missing subject_id and no context in manifest_raw_runs.csv"
            )
        df["subject_id"] = str(subject_id)
    else:
        subject_series = df["subject_id"]
        if subject_id is not None:
            subject_series = subject_series.fillna(subject_id)
        df["subject_id"] = subject_series.astype(str).str.strip()

    if "run_id" not in df.columns:
        if run_id is None:
            raise ValueError(
                f"HF events file {event_file} missing run_id and no context in manifest_raw_runs.csv"
            )
        df["run_id"] = str(run_id)
    else:
        run_series = df["run_id"]
        if run_id is not None:
            run_series = run_series.fillna(run_id)
        df["run_id"] = run_series.astype(str).str.strip()

    invalid_subject = df["subject_id"].isin({"", "nan", "None"})
    invalid_run = df["run_id"].isin({"", "nan", "None"})
    if invalid_subject.any():
        raise ValueError(f"HF events file {event_file} contains empty subject_id values")
    if invalid_run.any():
        raise ValueError(f"HF events file {event_file} contains empty run_id values")
    return df


def build_emotion_events_from_hf(
    hf_root: Path,
    output_path: Optional[Path] = None,
    epoch_duration_sec: float = 4.0,
) -> Path:
    """Merge HF raw event files into a single events CSV for emotion baseline."""

    hf_root = Path(hf_root)
    events_dir = hf_root / "raw" / "events"
    if not events_dir.exists():
        raise FileNotFoundError(f"HF raw events directory not found: {events_dir}")

    event_files = sorted(events_dir.glob("*.csv"))
    if not event_files:
        raise FileNotFoundError(f"No event CSV files found under: {events_dir}")

    context = _resolve_events_context(hf_root)
    merged_rows: List[pd.DataFrame] = []
    for event_file in event_files:
        frame = pd.read_csv(event_file)
        if "stim_id" not in frame.columns:
            raise ValueError(f"HF events file missing required column stim_id: {event_file}")
        if "audio_file" not in frame.columns:
            raise ValueError(f"HF events file missing required column audio_file: {event_file}")

        frame = _fill_subject_run(frame, event_file, context)
        frame = _coerce_bounds(frame, epoch_duration_sec=epoch_duration_sec)
        frame["stim_id"] = frame["stim_id"].astype(str)
        frame["audio_file"] = frame["audio_file"].astype(str).map(
            lambda p: _normalize_audio_file(p, hf_root)
        )
        frame["audio_onset_sec"] = 0.0
        frame["audio_offset_sec"] = float(epoch_duration_sec)

        merged_rows.append(
            frame[
                [
                    "subject_id",
                    "run_id",
                    "stim_id",
                    "onset_sec",
                    "offset_sec",
                    "audio_file",
                    "audio_onset_sec",
                    "audio_offset_sec",
                ]
            ]
        )

    merged = pd.concat(merged_rows, ignore_index=True)
    out_path = output_path if output_path is not None else hf_root / "events_emotion.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out_path, index=False)
    return out_path


__all__ = ["build_emotion_events_from_hf"]
