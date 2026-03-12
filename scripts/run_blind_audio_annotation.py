#!/usr/bin/env python
"""CLI entrypoint for blinded audio annotation."""

from __future__ import annotations

import sys
from pathlib import Path


def _ensure_src_on_path() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    src_dir = repo_root / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))


def main() -> int:
    _ensure_src_on_path()
    from eeg_audio_benchmark.annotation.cli import main as annotation_main

    return int(annotation_main())


if __name__ == "__main__":
    raise SystemExit(main())
