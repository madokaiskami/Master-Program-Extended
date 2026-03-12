"""I/O helpers for blind audio annotation sessions."""

from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, Optional


def utc_now_iso() -> str:
    """Return UTC timestamp in ISO format with seconds precision."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, payload: Dict[str, object]) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def read_json(path: Path) -> Optional[Dict[str, object]]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def append_csv_row(
    csv_path: Path,
    *,
    row: Dict[str, object],
    fieldnames: Iterable[str],
) -> None:
    ensure_dir(csv_path.parent)
    file_exists = csv_path.exists()
    with csv_path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames))
        if not file_exists or csv_path.stat().st_size == 0:
            writer.writeheader()
        writer.writerow(row)


def _process_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


@dataclass
class SessionLock:
    """Simple lock-file mechanism for single-writer session access."""

    lock_path: Path
    acquired: bool = False

    def acquire(self) -> None:
        ensure_dir(self.lock_path.parent)
        payload = {
            "pid": int(os.getpid()),
            "acquired_at": utc_now_iso(),
        }

        while True:
            try:
                fd = os.open(
                    str(self.lock_path),
                    os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                    0o644,
                )
            except FileExistsError:
                existing = read_json(self.lock_path) or {}
                existing_pid = int(existing.get("pid", -1))
                if _process_alive(existing_pid):
                    raise RuntimeError(
                        f"Session is already locked by pid={existing_pid}. "
                        "Please close the other process before continuing."
                    )
                try:
                    self.lock_path.unlink()
                except FileNotFoundError:
                    pass
                continue

            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2, ensure_ascii=False)
            self.acquired = True
            return

    def release(self) -> None:
        if not self.acquired:
            return
        try:
            self.lock_path.unlink()
        except FileNotFoundError:
            pass
        self.acquired = False

    def __enter__(self) -> "SessionLock":
        self.acquire()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:  # type: ignore[override]
        self.release()
