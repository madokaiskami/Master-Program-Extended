"""Session lifecycle and persistence for blind audio annotation."""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .io import SessionLock, append_csv_row, ensure_dir, read_json, utc_now_iso, write_json

RESPONSE_COLUMNS = [
    "listener_id",
    "session_id",
    "blind_id",
    "trial_index",
    "valence",
    "arousal",
    "confidence",
    "notes",
    "started_at",
    "answered_at",
]

SESSION_MANIFEST_COLUMNS = ["blind_id", "trial_index", "status"]
PROGRESS_DEFAULTS: Dict[str, object] = {
    "current_index": 0,
    "total_trials": 0,
    "completed_count": 0,
    "is_completed": False,
}
SESSION_PATTERN = re.compile(r"^session_(\d{3})$")
LISTENER_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")


@dataclass(frozen=True)
class SessionPaths:
    listener_id: str
    session_id: str
    listener_dir: Path
    session_dir: Path
    responses_csv: Path
    session_manifest_csv: Path
    progress_json: Path
    session_log: Path
    lock_file: Path
    admin_key_csv: Path


@dataclass(frozen=True)
class Trial:
    blind_id: str
    trial_index: int
    audio_path: Path


class BlindAnnotationSession:
    """Stateful blind annotation session with resume support."""

    def __init__(
        self,
        *,
        paths: SessionPaths,
        seed: int,
        session_manifest_df: pd.DataFrame,
        key_df: pd.DataFrame,
        responses_df: pd.DataFrame,
        logger: logging.Logger,
        lock: SessionLock,
    ) -> None:
        self.paths = paths
        self.seed = int(seed)
        self.session_manifest_df = session_manifest_df.copy()
        self.key_df = key_df.copy()
        self.responses_df = responses_df.copy()
        self.logger = logger
        self.lock = lock
        self._done_ids: set[str] = set(
            self.responses_df.get("blind_id", pd.Series(dtype=object)).astype(str).tolist()
        )
        self._key_by_blind: Dict[str, Dict[str, object]] = {
            str(row["blind_id"]): row.to_dict()
            for _, row in self.key_df.iterrows()
        }
        self._sync_status_with_responses()
        self._refresh_progress_file()

    @property
    def listener_id(self) -> str:
        return self.paths.listener_id

    @property
    def session_id(self) -> str:
        return self.paths.session_id

    @property
    def total_trials(self) -> int:
        return int(self.session_manifest_df.shape[0])

    @property
    def completed_count(self) -> int:
        return int(len(self._done_ids))

    @property
    def is_completed(self) -> bool:
        return self.completed_count >= self.total_trials and self.total_trials > 0

    @classmethod
    def create_or_resume(
        cls,
        *,
        manifest_path: Optional[Path],
        audio_root: Path,
        audio_source_dir: Path,
        out_root: Path,
        listener_id: str,
        seed: Optional[int],
        new_session: bool,
        force_rebuild: bool,
    ) -> "BlindAnnotationSession":
        listener = normalize_listener_id(listener_id)
        ensure_dir(out_root)
        paths, is_new = _resolve_session_paths(
            out_root=out_root,
            listener_id=listener,
            new_session=bool(new_session),
        )
        logger = _build_session_logger(paths.session_log, listener_id=listener, session_id=paths.session_id)
        logger.info("Session bootstrap: listener=%s session=%s", listener, paths.session_id)
        bootstrap_lock = SessionLock(paths.lock_file)
        bootstrap_lock.acquire()

        manifest_df = _load_manifest(
            manifest_path=manifest_path,
            audio_root=audio_root,
            audio_source_dir=audio_source_dir,
            logger=logger,
        )
        session_seed = int(seed) if seed is not None else derive_seed(listener, paths.session_id)

        try:
            if is_new:
                logger.info("Creating new session with seed=%d", session_seed)
                _initialize_session_files(
                    paths=paths,
                    manifest_df=manifest_df,
                    seed=session_seed,
                )
            else:
                logger.info("Resuming existing session with requested seed=%d", session_seed)
                _validate_existing_session_files(paths)
                if force_rebuild:
                    responses_df = _load_responses(paths.responses_csv)
                    if not responses_df.empty:
                        raise RuntimeError(
                            "--force-rebuild is only allowed before first response. "
                            "Current session already contains responses."
                        )
                    logger.info("Force rebuild enabled: regenerating randomized order with seed=%d", session_seed)
                    _initialize_session_files(
                        paths=paths,
                        manifest_df=manifest_df,
                        seed=session_seed,
                    )

            key_df = pd.read_csv(paths.admin_key_csv)
            session_manifest_df = pd.read_csv(paths.session_manifest_csv)
            responses_df = _load_responses(paths.responses_csv)
            return cls(
                paths=paths,
                seed=session_seed,
                session_manifest_df=session_manifest_df,
                key_df=key_df,
                responses_df=responses_df,
                logger=logger,
                lock=bootstrap_lock,
            )
        except Exception:
            bootstrap_lock.release()
            raise

    def get_next_pending_trial(self) -> Optional[Trial]:
        pending = (
            self.session_manifest_df.loc[self.session_manifest_df["status"] != "done"]
            .sort_values("trial_index", kind="stable")
        )
        if pending.empty:
            return None
        row = pending.iloc[0]
        blind_id = str(row["blind_id"])
        trial_index = int(row["trial_index"])
        key_row = self._key_by_blind.get(blind_id)
        if key_row is None:
            raise RuntimeError(f"Missing admin key entry for blind_id={blind_id}")
        audio_path = Path(str(key_row["_resolved_audio_path"]))
        return Trial(blind_id=blind_id, trial_index=trial_index, audio_path=audio_path)

    def set_current_trial(self, trial_index: int) -> None:
        progress = self._build_progress_payload(current_index=max(int(trial_index) - 1, 0))
        write_json(self.paths.progress_json, progress)

    def record_response(
        self,
        *,
        trial: Trial,
        valence: int,
        arousal: int,
        confidence: int,
        notes: str,
        started_at: str,
        answered_at: str,
    ) -> bool:
        if trial.blind_id in self._done_ids:
            self.logger.info("Skipping duplicate response for blind_id=%s", trial.blind_id)
            return False

        append_csv_row(
            self.paths.responses_csv,
            row={
                "listener_id": self.listener_id,
                "session_id": self.session_id,
                "blind_id": trial.blind_id,
                "trial_index": int(trial.trial_index),
                "valence": int(valence),
                "arousal": int(arousal),
                "confidence": int(confidence),
                "notes": str(notes),
                "started_at": str(started_at),
                "answered_at": str(answered_at),
            },
            fieldnames=RESPONSE_COLUMNS,
        )
        self._done_ids.add(trial.blind_id)
        self._mark_trial_done(trial.blind_id)
        self.logger.info(
            "Recorded response: blind_id=%s trial_index=%d completed=%d/%d",
            trial.blind_id,
            int(trial.trial_index),
            self.completed_count,
            self.total_trials,
        )
        return True

    def save_pause_state(self, trial_index: int, *, reason: str) -> None:
        self.logger.info("Session paused: reason=%s next_trial_index=%d", reason, int(trial_index))
        self.set_current_trial(trial_index)

    def mark_completed(self) -> None:
        payload = self._build_progress_payload(current_index=self.total_trials)
        payload["is_completed"] = True
        write_json(self.paths.progress_json, payload)
        self.logger.info("Session completed.")

    def _mark_trial_done(self, blind_id: str) -> None:
        mask = self.session_manifest_df["blind_id"].astype(str) == str(blind_id)
        self.session_manifest_df.loc[mask, "status"] = "done"
        self.session_manifest_df = self.session_manifest_df.sort_values("trial_index", kind="stable")
        self.session_manifest_df.to_csv(self.paths.session_manifest_csv, index=False)
        self._refresh_progress_file()

    def _sync_status_with_responses(self) -> None:
        status = np.where(
            self.session_manifest_df["blind_id"].astype(str).isin(self._done_ids),
            "done",
            "pending",
        )
        self.session_manifest_df["status"] = status
        self.session_manifest_df = self.session_manifest_df.sort_values("trial_index", kind="stable")
        self.session_manifest_df.to_csv(self.paths.session_manifest_csv, index=False)

    def _refresh_progress_file(self) -> None:
        pending = (
            self.session_manifest_df.loc[self.session_manifest_df["status"] != "done", "trial_index"]
            .astype(int)
            .sort_values(kind="stable")
        )
        current_index = int(pending.iloc[0] - 1) if not pending.empty else self.total_trials
        payload = self._build_progress_payload(current_index=current_index)
        write_json(self.paths.progress_json, payload)

    def _build_progress_payload(self, *, current_index: int) -> Dict[str, object]:
        return {
            "listener_id": self.listener_id,
            "session_id": self.session_id,
            "current_index": int(current_index),
            "total_trials": int(self.total_trials),
            "completed_count": int(self.completed_count),
            "seed": int(self.seed),
            "is_completed": bool(self.is_completed and current_index >= self.total_trials),
            "updated_at": utc_now_iso(),
        }


def prompt_listener_id(value: Optional[str]) -> str:
    listener = (value or "").strip()
    while not listener:
        listener = input("Listener ID: ").strip()
    return normalize_listener_id(listener)


def normalize_listener_id(listener_id: str) -> str:
    listener = str(listener_id).strip()
    if not listener:
        raise ValueError("listener_id cannot be empty")
    if not LISTENER_PATTERN.match(listener):
        raise ValueError("listener_id must match [A-Za-z0-9_-]+")
    return listener


def derive_seed(listener_id: str, session_id: str) -> int:
    digest = hashlib.sha256(f"{listener_id}::{session_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False) % (2**31 - 1)


def _resolve_session_paths(
    *,
    out_root: Path,
    listener_id: str,
    new_session: bool,
) -> tuple[SessionPaths, bool]:
    listeners_root = out_root / "listeners"
    listener_dir = listeners_root / listener_id
    ensure_dir(listener_dir)
    ensure_dir(out_root / "admin_keys")

    existing = _list_listener_sessions(listener_dir)
    if not existing or new_session:
        session_num = 1 if not existing else (max(existing) + 1)
        session_id = f"session_{session_num:03d}"
        session_dir = listener_dir / session_id
        ensure_dir(session_dir)
        return _make_session_paths(out_root, listener_dir, listener_id, session_id), True

    latest_num = max(existing)
    latest_session_id = f"session_{latest_num:03d}"
    latest_paths = _make_session_paths(out_root, listener_dir, listener_id, latest_session_id)
    progress = read_json(latest_paths.progress_json) or {}
    is_completed = bool(progress.get("is_completed", False))
    if not is_completed:
        is_completed = _session_looks_completed(latest_paths)
    if is_completed:
        raise RuntimeError(
            f"Latest session '{latest_session_id}' is already completed. "
            "Use --new-session to create a fresh session."
        )
    return latest_paths, False


def _list_listener_sessions(listener_dir: Path) -> List[int]:
    numbers: List[int] = []
    if not listener_dir.exists():
        return numbers
    for item in listener_dir.iterdir():
        if not item.is_dir():
            continue
        match = SESSION_PATTERN.match(item.name)
        if match:
            numbers.append(int(match.group(1)))
    return sorted(numbers)


def _make_session_paths(
    out_root: Path,
    listener_dir: Path,
    listener_id: str,
    session_id: str,
) -> SessionPaths:
    session_dir = listener_dir / session_id
    return SessionPaths(
        listener_id=listener_id,
        session_id=session_id,
        listener_dir=listener_dir,
        session_dir=session_dir,
        responses_csv=session_dir / "responses.csv",
        session_manifest_csv=session_dir / "session_manifest.csv",
        progress_json=session_dir / "progress.json",
        session_log=session_dir / "session.log",
        lock_file=session_dir / "session.lock",
        admin_key_csv=out_root / "admin_keys" / f"{listener_id}__{session_id}__key.csv",
    )


def _build_session_logger(session_log_path: Path, *, listener_id: str, session_id: str) -> logging.Logger:
    ensure_dir(session_log_path.parent)
    logger_name = f"blind_annotation.{listener_id}.{session_id}"
    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
    handler = logging.FileHandler(session_log_path, mode="a", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    return logger


def _scan_audio_manifest(*, audio_root: Path, audio_source_dir: Path) -> pd.DataFrame:
    source_dir = audio_source_dir if audio_source_dir.is_absolute() else (audio_root / audio_source_dir)
    source_dir = source_dir.resolve()
    if not source_dir.exists() or not source_dir.is_dir():
        raise FileNotFoundError(f"Audio source directory not found: {source_dir}")

    allowed_ext = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}
    audio_paths = sorted(
        path for path in source_dir.iterdir() if path.is_file() and path.suffix.lower() in allowed_ext
    )
    if not audio_paths:
        raise ValueError(f"No audio files found under: {source_dir}")

    rows: List[Dict[str, object]] = []
    for path in audio_paths:
        try:
            relative = path.resolve().relative_to(audio_root.resolve())
            audio_file = relative.as_posix()
        except Exception:
            audio_file = str(path.resolve())
        rows.append({"audio_file": audio_file})
    return pd.DataFrame(rows)


def _load_manifest(
    *,
    manifest_path: Optional[Path],
    audio_root: Path,
    audio_source_dir: Path,
    logger: logging.Logger,
) -> pd.DataFrame:
    if manifest_path is None:
        df = _scan_audio_manifest(audio_root=audio_root, audio_source_dir=audio_source_dir)
        logger.info(
            "Manifest rebuilt from audio source directory: source=%s rows=%d",
            str(audio_source_dir),
            int(df.shape[0]),
        )
    else:
        if not manifest_path.exists():
            raise FileNotFoundError(f"Manifest not found: {manifest_path}")
        df = pd.read_csv(manifest_path)
        logger.info("Manifest loaded from CSV: path=%s rows=%d", str(manifest_path), int(df.shape[0]))

    if "audio_file" not in df.columns:
        raise ValueError("Manifest must include column 'audio_file'.")
    if df.empty:
        raise ValueError("Manifest contains no rows.")

    # Keep one row per audio file to avoid repeated listening of the same stimulus.
    before_dedup = int(df.shape[0])
    df = df.drop_duplicates(subset=["audio_file"], keep="first").reset_index(drop=True)
    if df.shape[0] != before_dedup:
        logger.info(
            "Deduplicated manifest by audio_file: before=%d after=%d",
            before_dedup,
            int(df.shape[0]),
        )

    audio_root_resolved = audio_root.resolve()
    resolved_paths: List[Path] = []
    missing_count = 0
    for value in df["audio_file"].astype(str).tolist():
        raw = Path(value)
        resolved = raw if raw.is_absolute() else (audio_root_resolved / raw)
        resolved_paths.append(resolved)
        if not resolved.exists():
            missing_count += 1
    if missing_count > 0:
        raise FileNotFoundError(
            f"Manifest references {missing_count} missing audio files under audio-root={audio_root_resolved}."
        )
    df = df.copy()
    df["_resolved_audio_path"] = [str(path) for path in resolved_paths]
    return df


def _validate_existing_session_files(paths: SessionPaths) -> None:
    required = [
        paths.session_manifest_csv,
        paths.progress_json,
        paths.admin_key_csv,
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        joined = ", ".join(missing)
        raise RuntimeError(
            f"Existing session is incomplete; missing files: {joined}. "
            "Use --new-session or repair the session files."
        )


def _session_looks_completed(paths: SessionPaths) -> bool:
    if not paths.session_manifest_csv.exists() or not paths.responses_csv.exists():
        return False
    try:
        session_manifest = pd.read_csv(paths.session_manifest_csv)
        responses = pd.read_csv(paths.responses_csv)
    except Exception:
        return False
    if session_manifest.empty:
        return False
    done_ids = set(responses.get("blind_id", pd.Series(dtype=object)).astype(str).tolist())
    all_ids = set(session_manifest.get("blind_id", pd.Series(dtype=object)).astype(str).tolist())
    return bool(all_ids) and all_ids.issubset(done_ids)


def _initialize_session_files(
    *,
    paths: SessionPaths,
    manifest_df: pd.DataFrame,
    seed: int,
) -> None:
    ensure_dir(paths.session_dir)
    ensure_dir(paths.admin_key_csv.parent)

    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(manifest_df.shape[0]).tolist()

    session_rows: List[Dict[str, object]] = []
    key_rows: List[Dict[str, object]] = []

    for idx, row_idx in enumerate(perm, start=1):
        blind_id = f"trial_{idx:04d}"
        row = manifest_df.iloc[int(row_idx)]
        session_rows.append(
            {
                "blind_id": blind_id,
                "trial_index": int(idx),
                "status": "pending",
            }
        )
        key_row = {
            "blind_id": blind_id,
            "trial_index": int(idx),
            "audio_file": row["audio_file"],
            "_resolved_audio_path": row["_resolved_audio_path"],
        }
        for column_name in manifest_df.columns:
            if column_name in {"audio_file", "_resolved_audio_path"}:
                continue
            key_row[column_name] = row[column_name]
        key_rows.append(key_row)

    pd.DataFrame(session_rows, columns=SESSION_MANIFEST_COLUMNS).to_csv(
        paths.session_manifest_csv,
        index=False,
    )
    pd.DataFrame(key_rows).to_csv(paths.admin_key_csv, index=False)
    pd.DataFrame(columns=RESPONSE_COLUMNS).to_csv(paths.responses_csv, index=False)

    progress = {
        "listener_id": paths.listener_id,
        "session_id": paths.session_id,
        **PROGRESS_DEFAULTS,
        "seed": int(seed),
        "total_trials": int(len(session_rows)),
        "created_at": utc_now_iso(),
        "updated_at": utc_now_iso(),
    }
    write_json(paths.progress_json, progress)


def _load_responses(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=RESPONSE_COLUMNS)
    df = pd.read_csv(path)
    for col in RESPONSE_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    return df[RESPONSE_COLUMNS].copy()
