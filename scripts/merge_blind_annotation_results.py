#!/usr/bin/env python
"""Merge blind annotation responses with admin key mappings."""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import List

import pandas as pd

SESSION_PATTERN = re.compile(r"^session_(\d{3})$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-root",
        type=Path,
        required=True,
        help="Annotation output root (contains listeners/ and admin_keys/).",
    )
    parser.add_argument(
        "--listener-id",
        type=str,
        default="",
        help="Optional listener filter (single id or comma-separated ids).",
    )
    parser.add_argument(
        "--session-id",
        type=str,
        default="",
        help="Optional session filter, e.g. session_001.",
    )
    parser.add_argument(
        "--per-session-output",
        type=str,
        default="responses_with_key.csv",
        help="Output filename written under each session directory.",
    )
    parser.add_argument(
        "--aggregate-output",
        type=Path,
        default=None,
        help="Optional aggregate CSV path. Default: <out-root>/merged_responses_with_key.csv",
    )
    parser.add_argument(
        "--strict",
        type=int,
        choices=(0, 1),
        default=0,
        help="If 1, fail when any response row cannot find key mapping.",
    )
    return parser.parse_args()


def _parse_listener_filter(raw: str) -> set[str]:
    items = {item.strip() for item in str(raw).split(",") if item.strip()}
    return items


def _iter_listener_dirs(listeners_root: Path, listener_filter: set[str]) -> List[Path]:
    if not listeners_root.exists():
        return []
    dirs = sorted([path for path in listeners_root.iterdir() if path.is_dir()], key=lambda p: p.name)
    if listener_filter:
        dirs = [path for path in dirs if path.name in listener_filter]
    return dirs


def _iter_sessions(listener_dir: Path, session_filter: str) -> List[Path]:
    candidates = []
    for path in listener_dir.iterdir():
        if not path.is_dir():
            continue
        if not SESSION_PATTERN.match(path.name):
            continue
        if session_filter and path.name != session_filter:
            continue
        candidates.append(path)
    return sorted(candidates, key=lambda p: p.name)


def _ensure_key_unique(key_df: pd.DataFrame, listener_id: str, session_id: str) -> None:
    if key_df.empty:
        return
    duplicated = key_df.duplicated(subset=["blind_id", "trial_index"], keep=False)
    if bool(duplicated.any()):
        dup_rows = int(duplicated.sum())
        raise RuntimeError(
            f"Key file has duplicated (blind_id, trial_index) rows: "
            f"listener={listener_id} session={session_id} duplicates={dup_rows}"
        )


def merge_one_session(
    *,
    out_root: Path,
    listener_id: str,
    session_dir: Path,
    per_session_output_name: str,
    strict: bool,
) -> pd.DataFrame | None:
    session_id = session_dir.name
    responses_path = session_dir / "responses.csv"
    if not responses_path.exists():
        print(f"[WARN] missing responses.csv: {responses_path}")
        return None

    key_path = out_root / "admin_keys" / f"{listener_id}__{session_id}__key.csv"
    if not key_path.exists():
        print(f"[WARN] missing admin key: {key_path}")
        return None

    responses = pd.read_csv(responses_path)
    key_df = pd.read_csv(key_path)
    _ensure_key_unique(key_df, listener_id, session_id)

    if responses.empty:
        merged = responses.copy()
    else:
        merged = responses.merge(
            key_df,
            on=["blind_id", "trial_index"],
            how="left",
            validate="many_to_one",
        )

    missing = int(merged["audio_file"].isna().sum()) if "audio_file" in merged.columns else len(merged)
    if missing > 0:
        message = (
            f"[WARN] missing key mapping rows: listener={listener_id} session={session_id} missing={missing}"
        )
        if strict:
            raise RuntimeError(message)
        print(message)

    merged_output = session_dir / per_session_output_name
    merged.to_csv(merged_output, index=False)
    print(
        f"[OK] listener={listener_id} session={session_id} responses={len(responses)} "
        f"mapped={len(merged) - missing} output={merged_output}"
    )
    return merged


def main() -> int:
    args = parse_args()
    out_root = args.out_root.resolve()
    listeners_root = out_root / "listeners"

    listener_filter = _parse_listener_filter(args.listener_id)
    session_filter = str(args.session_id).strip()
    strict_mode = bool(args.strict)

    listener_dirs = _iter_listener_dirs(listeners_root, listener_filter)
    if not listener_dirs:
        print("[WARN] no listener directories found.")
        return 0

    merged_all: List[pd.DataFrame] = []
    for listener_dir in listener_dirs:
        listener_id = listener_dir.name
        sessions = _iter_sessions(listener_dir, session_filter)
        if not sessions:
            print(f"[WARN] no sessions found for listener={listener_id}")
            continue
        for session_dir in sessions:
            merged = merge_one_session(
                out_root=out_root,
                listener_id=listener_id,
                session_dir=session_dir,
                per_session_output_name=args.per_session_output,
                strict=strict_mode,
            )
            if merged is not None and not merged.empty:
                merged_all.append(merged)

    aggregate_path = args.aggregate_output or (out_root / "merged_responses_with_key.csv")
    if merged_all:
        aggregate_df = pd.concat(merged_all, ignore_index=True)
    else:
        aggregate_df = pd.DataFrame()
    aggregate_df.to_csv(aggregate_path, index=False)
    print(f"[DONE] aggregate rows={len(aggregate_df)} output={aggregate_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
