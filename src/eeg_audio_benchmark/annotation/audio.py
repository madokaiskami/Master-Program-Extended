"""Audio playback helpers for blind annotation."""

from __future__ import annotations

import logging
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional


@dataclass
class AudioPlayer:
    """Best-effort audio player with manual fallback mode."""

    logger: logging.Logger
    mode: str
    reason: Optional[str] = None
    _soundfile: Optional[Any] = None
    _sounddevice: Optional[Any] = None
    _system_backends: Optional[list[str]] = None
    debug: bool = False
    _debug_events: list[str] = field(default_factory=list)

    @classmethod
    def create(cls, logger: logging.Logger, *, debug: bool = False) -> "AudioPlayer":
        python_failure_reason = None
        try:
            import soundfile as sf
        except Exception as exc:
            python_failure_reason = f"soundfile_unavailable:{type(exc).__name__}"
        else:
            try:
                import sounddevice as sd
            except Exception as exc:
                python_failure_reason = f"sounddevice_unavailable:{type(exc).__name__}"
            else:
                player = cls(
                    logger=logger,
                    mode="python",
                    _soundfile=sf,
                    _sounddevice=sd,
                    debug=bool(debug),
                )
                logger.info("Audio playback backend=python(soundfile+sounddevice)")
                player._debug("backend_selected=python(soundfile+sounddevice)")
                return player

        available_system_backends = _detect_system_backends()
        if available_system_backends:
            player = cls(
                logger=logger,
                mode="system",
                reason=python_failure_reason,
                _system_backends=available_system_backends,
                debug=bool(debug),
            )
            logger.info(
                "Audio playback backend=system preferred=%s available=%s reason=%s",
                available_system_backends[0],
                available_system_backends,
                python_failure_reason,
            )
            player._debug(
                "backend_selected=system "
                f"preferred={available_system_backends[0]} "
                f"available={available_system_backends} "
                f"python_failure={python_failure_reason}"
            )
            return player

        reason = python_failure_reason or "no_supported_backend"
        logger.info("Audio playback backend fallback=manual reason=%s", reason)
        player = cls(logger=logger, mode="manual", reason=reason, debug=bool(debug))
        player._debug(f"backend_selected=manual reason={reason}")
        return player

    @property
    def is_manual(self) -> bool:
        return self.mode == "manual"

    def play(self, audio_path: Path) -> bool:
        if not audio_path.exists():
            self.logger.warning("Playback failed: audio file missing for current trial.")
            self._debug("playback_failed=missing_audio_file")
            return False
        if self.mode == "system":
            return self._play_with_system_backend(audio_path)
        if self.mode != "python":
            self._debug(f"playback_skipped=mode_{self.mode}")
            return False
        try:
            samples, sr_hz = self._soundfile.read(  # type: ignore[union-attr]
                str(audio_path),
                dtype="float32",
                always_2d=False,
            )
            self._sounddevice.stop()  # type: ignore[union-attr]
            self._sounddevice.play(samples, sr_hz)  # type: ignore[union-attr]
            self._sounddevice.wait()  # type: ignore[union-attr]
            self._debug("playback_success=python")
            return True
        except Exception as exc:
            self.logger.warning(
                "Playback error for current trial; switching to manual mode. error=%s",
                type(exc).__name__,
            )
            self.mode = "manual"
            self.reason = f"runtime_playback_error:{type(exc).__name__}"
            self._debug(f"playback_failed=python_runtime_error error={type(exc).__name__}")
            return False

    def _play_with_system_backend(self, audio_path: Path) -> bool:
        backends = list(self._system_backends or [])
        if not backends:
            self.mode = "manual"
            self.reason = "system_backend_unavailable"
            self._debug("playback_failed=system_backend_unavailable")
            return False

        for backend in backends:
            cmd = _build_system_command(backend, audio_path)
            if not cmd:
                continue
            self._debug(f"system_backend_attempt={backend}")
            try:
                result = subprocess.run(
                    cmd,
                    check=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                if int(result.returncode) == 0:
                    self._debug(f"playback_success=system backend={backend}")
                    return True
                self.logger.warning(
                    "System audio backend failed: backend=%s returncode=%d",
                    backend,
                    int(result.returncode),
                )
                self._debug(
                    f"system_backend_failed backend={backend} returncode={int(result.returncode)}"
                )
            except Exception as exc:
                self.logger.warning(
                    "System audio backend crashed: backend=%s error=%s",
                    backend,
                    type(exc).__name__,
                )
                self._debug(
                    f"system_backend_crashed backend={backend} error={type(exc).__name__}"
                )

        self.mode = "manual"
        self.reason = "system_backend_runtime_error"
        self._debug("playback_failed=all_system_backends_failed")
        return False

    def describe_backend(self) -> str:
        if self.mode == "python":
            return "python(soundfile+sounddevice)"
        if self.mode == "system":
            backends = ",".join(self._system_backends or [])
            return f"system({backends})"
        return f"manual(reason={self.reason})"

    def debug_events(self) -> list[str]:
        return list(self._debug_events)

    def _debug(self, message: str) -> None:
        self._debug_events.append(str(message))
        if self.debug:
            self.logger.info("AUDIO_DEBUG %s", message)


def _detect_system_backends() -> list[str]:
    candidates = ["ffplay", "aplay", "paplay", "mpv", "play"]
    return [name for name in candidates if shutil.which(name)]


def _build_system_command(backend: str, audio_path: Path) -> list[str]:
    path = str(audio_path)
    if backend == "ffplay":
        return ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", path]
    if backend == "aplay":
        return ["aplay", "-q", path]
    if backend == "paplay":
        return ["paplay", path]
    if backend == "mpv":
        return ["mpv", "--really-quiet", "--no-video", path]
    if backend == "play":
        return ["play", "-q", path]
    return []
