"""Feature extraction for EEG emotion classification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple

import numpy as np
from scipy.signal import welch

_LIBROSA_AVAILABLE = False
_PSF_AVAILABLE = False

try:  # pragma: no cover - optional dependency
    import librosa  # type: ignore

    _LIBROSA_AVAILABLE = True
except Exception:  # pragma: no cover - optional dependency
    _LIBROSA_AVAILABLE = False

if not _LIBROSA_AVAILABLE:
    try:  # pragma: no cover - optional dependency
        from python_speech_features import mfcc  # type: ignore

        _PSF_AVAILABLE = True
    except Exception:  # pragma: no cover - optional dependency
        _PSF_AVAILABLE = False


@dataclass(frozen=True)
class BandDefinition:
    name: str
    low_hz: float
    high_hz: float


DEFAULT_BANDS: Tuple[BandDefinition, ...] = (
    BandDefinition("delta", 1.0, 4.0),
    BandDefinition("theta", 4.0, 8.0),
    BandDefinition("alpha", 8.0, 13.0),
    BandDefinition("beta", 13.0, 30.0),
    BandDefinition("gamma", 30.0, 45.0),
)


def _bandpower(freqs: np.ndarray, psd: np.ndarray, band: BandDefinition) -> float:
    mask = (freqs >= band.low_hz) & (freqs <= band.high_hz)
    if not mask.any():
        return 0.0
    return float(np.trapz(psd[mask], freqs[mask]))


def compute_log_bandpower(
    epoch: np.ndarray,
    fs_hz: float,
    bands: Iterable[BandDefinition] = DEFAULT_BANDS,
    eps: float = 1e-10,
) -> np.ndarray:
    """Compute log bandpower features per channel.

    Returns a vector of shape (n_channels * n_bands,).
    """

    freqs, psd = welch(epoch, fs=fs_hz, axis=0, nperseg=min(256, epoch.shape[0]))
    band_list = list(bands)
    features: List[np.ndarray] = []
    for band in band_list:
        power = np.array([_bandpower(freqs, psd[:, ch], band) for ch in range(psd.shape[1])])
        features.append(np.log10(power + eps))
    return np.concatenate(features, axis=0)


def build_feature_matrix(
    epochs: Iterable[np.ndarray],
    fs_hz: float,
    bands: Iterable[BandDefinition] = DEFAULT_BANDS,
) -> np.ndarray:
    return np.vstack([compute_log_bandpower(epoch, fs_hz, bands=bands) for epoch in epochs])


def _safe_std(values: np.ndarray) -> float:
    if values.size == 0:
        return 0.0
    return float(np.std(values))


def _safe_mean(values: np.ndarray) -> float:
    if values.size == 0:
        return 0.0
    return float(np.mean(values))


def _compute_zcr(samples: np.ndarray) -> float:
    if samples.size < 2:
        return 0.0
    signs = np.signbit(samples)
    return float(np.mean(signs[1:] != signs[:-1]))


def _compute_rms(samples: np.ndarray) -> float:
    if samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(samples**2)))


def _extract_mfcc(audio: np.ndarray, sr: int) -> Optional[np.ndarray]:
    if _LIBROSA_AVAILABLE:
        mfcc_feat = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
        return np.vstack([mfcc_feat.mean(axis=1), mfcc_feat.std(axis=1)]).T.flatten()
    if _PSF_AVAILABLE:
        mfcc_feat = mfcc(audio, samplerate=sr, numcep=13)
        return np.concatenate([mfcc_feat.mean(axis=0), mfcc_feat.std(axis=0)], axis=0)
    return None


def compute_prosody_features(
    audio: np.ndarray,
    sr: int,
) -> Tuple[np.ndarray, List[str]]:
    """Compute lightweight prosody features for an audio segment."""

    audio = np.asarray(audio, dtype=np.float32).flatten()
    if audio.size == 0:
        return np.zeros(6, dtype=np.float32), [
            "f0_mean",
            "f0_std",
            "rms_mean",
            "rms_std",
            "zcr_mean",
            "zcr_std",
        ]

    if _LIBROSA_AVAILABLE:
        f0 = librosa.yin(audio, fmin=50, fmax=500, sr=sr)
        frame_rms = librosa.feature.rms(y=audio)[0]
        zcr = librosa.feature.zero_crossing_rate(y=audio)[0]
    else:
        frame_length = min(int(0.03 * sr), audio.size)
        hop_length = max(1, int(0.01 * sr))
        if frame_length < 2:
            frame_length = min(2, audio.size)
        frame_starts = range(0, max(audio.size - frame_length + 1, 1), hop_length)
        frames = np.array([audio[i : i + frame_length] for i in frame_starts])
        if frames.ndim == 1:
            frames = frames[:, None]
        frame_rms = np.sqrt(np.mean(frames**2, axis=1))
        zcr = np.array([_compute_zcr(frame) for frame in frames])
        f0 = np.zeros_like(frame_rms)

    features: List[float] = [
        _safe_mean(f0),
        _safe_std(f0),
        _safe_mean(frame_rms),
        _safe_std(frame_rms),
        _safe_mean(zcr),
        _safe_std(zcr),
    ]
    names = [
        "f0_mean",
        "f0_std",
        "rms_mean",
        "rms_std",
        "zcr_mean",
        "zcr_std",
    ]

    mfcc_feat = _extract_mfcc(audio, sr)
    if mfcc_feat is not None:
        features.extend(mfcc_feat.tolist())
        names.extend([f"mfcc_{idx}_mean" for idx in range(1, 14)])
        names.extend([f"mfcc_{idx}_std" for idx in range(1, 14)])

    return np.array(features, dtype=np.float32), names
