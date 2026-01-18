"""Feature extraction for EEG emotion classification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import numpy as np
from scipy.signal import welch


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
