"""EEG/audio benchmark toolkit."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path


def _ensure_numba_cache_dir() -> None:
    # Shell-launched runs in the DL environment can hit numba/librosa cache
    # initialization errors unless the cache points to a writable directory.
    cache_dir_env = os.environ.get("NUMBA_CACHE_DIR")
    if cache_dir_env and cache_dir_env.strip():
        cache_dir = Path(cache_dir_env)
    else:
        cache_dir = Path(tempfile.gettempdir()) / "eeg_audio_benchmark_numba_cache"
        os.environ["NUMBA_CACHE_DIR"] = str(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)


_ensure_numba_cache_dir()

from .config import load_config

__all__ = ["load_config"]
