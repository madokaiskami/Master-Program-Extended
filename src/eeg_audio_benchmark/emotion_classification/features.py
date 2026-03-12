"""Feature extraction for EEG emotion classification."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import welch

logger = logging.getLogger(__name__)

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

ALPHA_BAND = BandDefinition("alpha", 8.0, 13.0)

DEFAULT_ROI_MAP: Dict[str, Tuple[str, ...]] = {
    "frontal": ("Fp1", "Fp2", "F3", "F4", "F7", "F8", "Fz"),
    "central": ("C3", "C4", "Cz"),
    "parietal": ("P3", "P4", "Pz"),
    "occipital": ("O1", "O2", "Oz"),
    "temporal": ("T7", "T8"),
}

_CHANNEL_ALIAS_MAP: Dict[str, Tuple[str, ...]] = {
    "T7": ("T7", "T3"),
    "T3": ("T7", "T3"),
    "T8": ("T8", "T4"),
    "T4": ("T8", "T4"),
}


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


def _normalize_channel_name(name: str) -> str:
    return "".join(ch for ch in str(name).upper().strip() if ch.isalnum())


def _candidate_aliases(candidate: str) -> Tuple[str, ...]:
    canonical = _normalize_channel_name(candidate)
    aliases = _CHANNEL_ALIAS_MAP.get(canonical, (canonical,))
    return tuple(_normalize_channel_name(alias) for alias in aliases)


def resolve_channel_index(
    ch_names: Sequence[str],
    candidates: Sequence[str] | str,
) -> Optional[int]:
    """Resolve a channel name to index with alias support (e.g. T7/T3, T8/T4)."""

    if isinstance(candidates, str):
        candidate_list = [candidates]
    else:
        candidate_list = list(candidates)

    normalized_to_idx: Dict[str, int] = {}
    for idx, name in enumerate(ch_names):
        normalized = _normalize_channel_name(name)
        if normalized and normalized not in normalized_to_idx:
            normalized_to_idx[normalized] = idx

    for candidate in candidate_list:
        for alias in _candidate_aliases(candidate):
            if alias in normalized_to_idx:
                return normalized_to_idx[alias]
    return None


def compute_band_log_power(
    epoch: np.ndarray,
    fs_hz: float,
    band: BandDefinition,
    eps: float = 1e-10,
    log_base: str = "log10",
) -> np.ndarray:
    """Compute per-channel log bandpower for one band."""

    freqs, psd = welch(epoch, fs=fs_hz, axis=0, nperseg=min(256, epoch.shape[0]))
    power = np.array([_bandpower(freqs, psd[:, ch], band) for ch in range(psd.shape[1])], dtype=np.float32)
    if log_base in {"ln", "log", "natural"}:
        return np.log(power + eps)
    return np.log10(power + eps)


def compute_alpha_log_power(
    epoch: np.ndarray,
    fs_hz: float,
    ch_index: int,
    eps: float = 1e-10,
) -> float:
    """Compute ln alpha (8-13 Hz) power for a single channel index."""

    alpha_log = compute_band_log_power(epoch, fs_hz, ALPHA_BAND, eps=eps, log_base="ln")
    if ch_index < 0 or ch_index >= alpha_log.shape[0]:
        raise IndexError(f"Channel index out of range: {ch_index}")
    return float(alpha_log[ch_index])


def compute_faa_features(
    epoch: np.ndarray,
    fs_hz: float,
    ch_names: Sequence[str],
    pairs: Sequence[Tuple[str, str]] = (("F3", "F4"),),
    eps: float = 1e-10,
) -> Tuple[np.ndarray, List[str]]:
    """Compute frontal alpha asymmetry features.

    FAA(pair_left, pair_right) = ln(P_alpha(pair_right)) - ln(P_alpha(pair_left)).
    """

    alpha_log = compute_band_log_power(epoch, fs_hz, ALPHA_BAND, eps=eps, log_base="ln")
    features: List[float] = []
    names: List[str] = []
    matched = 0
    for left_name, right_name in pairs:
        left_idx = resolve_channel_index(ch_names, left_name)
        right_idx = resolve_channel_index(ch_names, right_name)
        if left_idx is None or right_idx is None:
            logger.warning(
                "Skipping FAA pair (%s, %s): unresolved channel(s) in available names",
                left_name,
                right_name,
            )
            continue
        matched += 1
        faa_value = float(alpha_log[right_idx] - alpha_log[left_idx])
        features.append(faa_value)
        names.append(f"faa_alpha_{right_name}_minus_{left_name}")
    if matched == 0:
        raise ValueError("No FAA pairs matched available EEG channels.")
    return np.asarray(features, dtype=np.float32), names


def compute_roi_log_bandpower(
    epoch: np.ndarray,
    fs_hz: float,
    ch_names: Sequence[str],
    roi_map: Mapping[str, Sequence[str]],
    bands: Iterable[BandDefinition] = DEFAULT_BANDS,
    eps: float = 1e-10,
    pooling_mode: str = "log_then_average",
) -> Tuple[np.ndarray, List[str]]:
    """Compute ROI pooled log bandpower.

    pooling_mode options:
    - log_then_average (default): log per-channel power, then average within ROI.
    - average_then_log: average linear power in ROI, then apply log.
    """

    if pooling_mode not in {"log_then_average", "average_then_log"}:
        raise ValueError("pooling_mode must be one of: log_then_average, average_then_log")

    freqs, psd = welch(epoch, fs=fs_hz, axis=0, nperseg=min(256, epoch.shape[0]))
    band_list = list(bands)

    features: List[float] = []
    names: List[str] = []
    for roi_name, channels in roi_map.items():
        roi_indices: List[int] = []
        missing_channels: List[str] = []
        for channel_name in channels:
            channel_idx = resolve_channel_index(ch_names, channel_name)
            if channel_idx is None:
                missing_channels.append(channel_name)
                continue
            if channel_idx not in roi_indices:
                roi_indices.append(channel_idx)
        if missing_channels:
            logger.warning(
                "ROI '%s': missing channels=%s (available=%d)",
                roi_name,
                missing_channels,
                len(ch_names),
            )
        if not roi_indices:
            logger.warning("ROI '%s': no channels matched; filling zeros for all bands.", roi_name)

        for band in band_list:
            names.append(f"roi_{roi_name}_{band.name}")
            if not roi_indices:
                features.append(0.0)
                continue
            roi_power = np.array(
                [_bandpower(freqs, psd[:, ch_idx], band) for ch_idx in roi_indices],
                dtype=np.float32,
            )
            if pooling_mode == "log_then_average":
                pooled = float(np.mean(np.log10(roi_power + eps)))
            else:
                pooled = float(np.log10(np.mean(roi_power) + eps))
            features.append(pooled)

    return np.asarray(features, dtype=np.float32), names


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


def _mfcc_feature_names() -> List[str]:
    return [f"mfcc_{idx}_mean" for idx in range(1, 14)] + [
        f"mfcc_{idx}_std" for idx in range(1, 14)
    ]


def compute_prosody_features(
    audio: np.ndarray,
    sr: int,
) -> Tuple[np.ndarray, List[str]]:
    """Compute lightweight prosody features for an audio segment."""

    base_names = [
        "f0_mean",
        "f0_std",
        "rms_mean",
        "rms_std",
        "zcr_mean",
        "zcr_std",
    ]
    include_mfcc = _LIBROSA_AVAILABLE or _PSF_AVAILABLE
    all_names = base_names + (_mfcc_feature_names() if include_mfcc else [])

    audio = np.asarray(audio, dtype=np.float32).flatten()
    if audio.size == 0:
        return np.zeros(len(all_names), dtype=np.float32), all_names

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
    names = list(base_names)

    mfcc_feat = _extract_mfcc(audio, sr)
    if mfcc_feat is not None:
        features.extend(mfcc_feat.tolist())
        names.extend(_mfcc_feature_names())

    return np.array(features, dtype=np.float32), names
