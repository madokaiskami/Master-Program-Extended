"""Dataset assembly for EEG emotion classification baselines."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

from .labels import StimulusLabel, parse_stimulus_label

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EpochRecord:
    subject_id: str
    run_id: str
    stim_id: str
    onset_sec: float
    offset_sec: float
    eeg: np.ndarray
    fs_hz: float
    label: StimulusLabel
    audio_path: Path


def _load_eeg_npz(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(f"EEG file not found: {path}")
    data = np.load(path)
    if "times" not in data or "data" not in data:
        raise ValueError(f"EEG file missing 'times'/'data' arrays: {path}")
    return data["times"], data["data"].astype(np.float32)


def _infer_fs(times: np.ndarray) -> float:
    diffs = np.diff(times)
    diffs = diffs[diffs > 0]
    if diffs.size == 0:
        raise ValueError("Unable to infer sampling rate from empty time array")
    return float(1.0 / np.median(diffs))


def _resolve_eeg_file(eeg_root: Path, subject_id: str, run_id: str) -> Path:
    candidates = [
        eeg_root / f"{subject_id}_{run_id}.npz",
        eeg_root / subject_id / f"{run_id}.npz",
        eeg_root / "raw" / "eeg" / f"{subject_id}_{run_id}.npz",
        eeg_root / "raw" / "eeg" / f"{run_id}.npz",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate

    pattern = f"*{subject_id}*{run_id}*.npz"
    matches = sorted(eeg_root.rglob(pattern))
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise FileNotFoundError(
            f"No EEG file found for subject={subject_id} run={run_id} under {eeg_root}"
        )
    raise ValueError(
        f"Multiple EEG files match subject={subject_id} run={run_id}: {matches}"
    )


def _event_bounds(row: pd.Series, duration_sec: float) -> Optional[Tuple[float, float]]:
    onset = row.get("onset_sec")
    offset = row.get("offset_sec")
    onset_missing = pd.isna(onset)
    offset_missing = pd.isna(offset)
    if onset_missing and offset_missing:
        return None
    if onset_missing:
        onset = float(offset) - duration_sec
    if offset_missing:
        offset = float(onset) + duration_sec
    onset = float(onset)
    offset = float(offset)
    if offset <= onset:
        return None
    return onset, offset


def _extract_epoch(times: np.ndarray, data: np.ndarray, onset: float, offset: float) -> Optional[np.ndarray]:
    mask = (times >= onset) & (times <= offset)
    if not mask.any():
        return None
    return data[mask].astype(np.float32)


def _iter_event_rows(events: pd.DataFrame) -> Iterable[pd.Series]:
    for _, row in events.iterrows():
        yield row


def build_epoch_dataset(
    events_path: Path,
    eeg_root: Path,
    epoch_duration_sec: float = 4.0,
) -> Tuple[List[EpochRecord], pd.DataFrame]:
    events = pd.read_csv(events_path)
    required = {"subject_id", "run_id", "onset_sec", "offset_sec", "stim_id", "audio_file"}
    missing = required - set(events.columns)
    if missing:
        raise ValueError(f"Events file missing columns: {sorted(missing)}")

    records: List[EpochRecord] = []
    skipped_rows: List[dict] = []

    for row in _iter_event_rows(events):
        subject_id = str(row["subject_id"])
        run_id = str(row["run_id"])
        stim_id = str(row["stim_id"])
        audio_file = Path(str(row["audio_file"]))
        if not audio_file.is_absolute():
            audio_file = events_path.parent / audio_file
        bounds = _event_bounds(row, epoch_duration_sec)
        if bounds is None:
            skipped_rows.append(
                {
                    "subject_id": subject_id,
                    "run_id": run_id,
                    "stim_id": stim_id,
                    "reason": "missing_or_invalid_bounds",
                }
            )
            logger.warning(
                "Skipping event %s (subject=%s run=%s): missing or invalid bounds",
                stim_id,
                subject_id,
                run_id,
            )
            continue

        onset, offset = bounds
        eeg_path = _resolve_eeg_file(eeg_root, subject_id, run_id)
        times, eeg = _load_eeg_npz(eeg_path)
        epoch = _extract_epoch(times, eeg, onset, offset)
        if epoch is None:
            skipped_rows.append(
                {
                    "subject_id": subject_id,
                    "run_id": run_id,
                    "stim_id": stim_id,
                    "reason": "no_samples_in_bounds",
                }
            )
            logger.warning(
                "Skipping event %s (subject=%s run=%s): no samples in bounds",
                stim_id,
                subject_id,
                run_id,
            )
            continue

        fs_hz = _infer_fs(times)
        label = parse_stimulus_label(stim_id)
        records.append(
            EpochRecord(
                subject_id=subject_id,
                run_id=run_id,
                stim_id=stim_id,
                onset_sec=onset,
                offset_sec=offset,
                eeg=epoch,
                fs_hz=fs_hz,
                label=label,
                audio_path=audio_file,
            )
        )

    skipped_df = pd.DataFrame(skipped_rows)
    return records, skipped_df
