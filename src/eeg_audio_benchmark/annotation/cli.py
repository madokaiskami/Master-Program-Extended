"""CLI workflow for blind audio annotation."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .audio import AudioPlayer
from .io import utc_now_iso
from .session import BlindAnnotationSession, prompt_listener_id


@dataclass(frozen=True)
class NumericAnswer:
    value: Optional[int] = None
    command: Optional[str] = None


@dataclass(frozen=True)
class TrialAnswer:
    values: Optional[tuple[int, int, int, str]] = None
    command: Optional[str] = None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run blinded, listener-isolated audio emotion annotation sessions.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help=(
            "Optional manifest CSV with at least 'audio_file'. "
            "If omitted, trials are rebuilt by scanning --audio-source-dir."
        ),
    )
    parser.add_argument("--audio-root", type=Path, required=True, help="Root directory for relative audio_file paths.")
    parser.add_argument(
        "--audio-source-dir",
        type=Path,
        default=Path("raw/audio/stimuli"),
        help=(
            "Audio directory to scan when --manifest is omitted. "
            "Relative paths are resolved under --audio-root."
        ),
    )
    parser.add_argument("--out-root", type=Path, required=True, help="Output root for annotation sessions.")
    parser.add_argument(
        "--listener-id",
        type=str,
        default=None,
        help="Listener identifier. If omitted, the CLI prompts interactively.",
    )
    parser.add_argument("--seed", type=int, default=None, help="Optional fixed seed for trial randomization.")
    parser.add_argument("--autoplay", type=int, choices=(0, 1), default=1, help="Auto-play each trial at entry.")
    parser.add_argument(
        "--debug-audio",
        type=int,
        choices=(0, 1),
        default=0,
        help="Enable verbose audio backend diagnostics (0/1).",
    )
    parser.add_argument("--new-session", action="store_true", help="Create a new session even if one exists.")
    parser.add_argument(
        "--force-rebuild",
        action="store_true",
        help="Rebuild randomized order only when current session has no responses yet.",
    )
    return parser


def _play_trial(player: AudioPlayer, audio_path: Path, *, autoplay: bool) -> None:
    if not autoplay:
        return
    played = player.play(audio_path)
    if not played:
        print("Manual playback mode: play the current trial audio externally, then press Enter.")
        input("Press Enter when playback is finished...")


def _prompt_gate(player: AudioPlayer) -> str:
    while True:
        raw = input("Enter to rate, 'r' replay, 's' pause, 'q' quit: ").strip().lower()
        if raw in {"", "r", "s", "q"}:
            return raw
        print("Invalid input. Use Enter/r/s/q.")


def _prompt_numeric(label: str, lo: int, hi: int) -> NumericAnswer:
    while True:
        raw = input(f"{label} [{lo}-{hi}] (r replay / s pause / q quit): ").strip().lower()
        if raw in {"r", "s", "q"}:
            return NumericAnswer(command=raw)
        try:
            value = int(raw)
        except ValueError:
            print("Please enter a valid integer.")
            continue
        if lo <= value <= hi:
            return NumericAnswer(value=value)
        print(f"Out of range. Please enter {lo}-{hi}.")


def _collect_trial_response(player: AudioPlayer, audio_path: Path) -> TrialAnswer:
    while True:
        val = _prompt_numeric("Valence", 1, 9)
        if val.command is not None:
            if val.command == "r":
                played = player.play(audio_path)
                if not played:
                    print("Manual playback mode: play externally, then press Enter.")
                    input("Press Enter when playback is finished...")
                continue
            return TrialAnswer(command=val.command)

        aro = _prompt_numeric("Arousal", 1, 9)
        if aro.command is not None:
            if aro.command == "r":
                played = player.play(audio_path)
                if not played:
                    print("Manual playback mode: play externally, then press Enter.")
                    input("Press Enter when playback is finished...")
                continue
            return TrialAnswer(command=aro.command)

        conf = _prompt_numeric("Confidence", 1, 5)
        if conf.command is not None:
            if conf.command == "r":
                played = player.play(audio_path)
                if not played:
                    print("Manual playback mode: play externally, then press Enter.")
                    input("Press Enter when playback is finished...")
                continue
            return TrialAnswer(command=conf.command)

        notes = input("Notes (optional, Enter to skip): ").strip()
        return TrialAnswer(values=(int(val.value), int(aro.value), int(conf.value), notes))


def run(args: argparse.Namespace) -> int:
    listener_id = prompt_listener_id(args.listener_id)
    session = BlindAnnotationSession.create_or_resume(
        manifest_path=args.manifest,
        audio_root=args.audio_root,
        audio_source_dir=args.audio_source_dir,
        out_root=args.out_root,
        listener_id=listener_id,
        seed=args.seed,
        new_session=bool(args.new_session),
        force_rebuild=bool(args.force_rebuild),
    )

    print(f"Listener: {session.listener_id}")
    print(f"Session : {session.session_id}")
    print(f"Trials  : {session.total_trials}")
    print("Blinded mode is active. No original labels or filenames are shown.")

    try:
        player = AudioPlayer.create(session.logger, debug=bool(args.debug_audio))
        if bool(args.debug_audio):
            print(f"Audio debug: enabled (backend={player.describe_backend()})")
        if player.is_manual:
            print("Audio backend unavailable: manual playback mode enabled.")
            if bool(args.debug_audio) and player.reason:
                print(f"Audio debug reason: {player.reason}")
        session.logger.info("Session started. autoplay=%s manual_mode=%s", bool(args.autoplay), player.is_manual)

        while True:
            trial = session.get_next_pending_trial()
            if trial is None:
                session.mark_completed()
                print("Session completed. Thank you.")
                return 0

            print()
            print(f"Trial {trial.trial_index} / {session.total_trials}")
            print(f"Anonymous ID: {trial.blind_id}")
            started_at = utc_now_iso()

            _play_trial(player, trial.audio_path, autoplay=bool(args.autoplay))

            while True:
                gate = _prompt_gate(player)
                if gate == "r":
                    played = player.play(trial.audio_path)
                    if not played:
                        print("Manual playback mode: play externally, then press Enter.")
                        input("Press Enter when playback is finished...")
                    continue
                if gate in {"s", "q"}:
                    session.save_pause_state(trial.trial_index, reason="pause" if gate == "s" else "quit")
                    message = "Session paused." if gate == "s" else "Session terminated."
                    print(message)
                    return 0
                break

            response = _collect_trial_response(player, trial.audio_path)
            if response.values is None:
                command = response.command or "s"
                session.save_pause_state(trial.trial_index, reason="pause" if command == "s" else "quit")
                message = "Session paused." if command == "s" else "Session terminated."
                print(message)
                return 0

            valence, arousal, confidence, notes = response.values
            answered_at = utc_now_iso()
            session.record_response(
                trial=trial,
                valence=valence,
                arousal=arousal,
                confidence=confidence,
                notes=notes,
                started_at=started_at,
                answered_at=answered_at,
            )
            print("Response saved.")
    finally:
        session.lock.release()


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return run(args)
    except KeyboardInterrupt:
        print("\nInterrupted. Progress saved up to completed trials.")
        return 130
    except Exception as exc:
        print(f"Error: {exc}")
        return 1
