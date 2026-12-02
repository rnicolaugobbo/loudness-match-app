"""ITU-R BS.1770-4 Annex 2 True Peak Measurement Engine.

Implements the standardized 4x oversampling 48-tap (4-phase x 12-tap) polyphase
FIR interpolating filter for detecting inter-sample peaks across all channels.
"""

from __future__ import annotations

import math

import numpy as np

# ITU-R BS.1770-4 Table 3: 48-tap 4x polyphase FIR coefficients (4 phases x 12 taps)
_POLYPHASE_PHASES = np.array(
    [
        [
            0.0017089843750,
            0.0109863281250,
            -0.0196533203125,
            0.0332031250000,
            -0.0594482421875,
            0.1373291015625,
            0.9721679687500,
            -0.1022949218750,
            0.0476074218750,
            -0.0266113281250,
            0.0148925781250,
            -0.0083007812500,
        ],
        [
            -0.0291748046875,
            0.0292968750000,
            -0.0517578125000,
            0.0891113281250,
            -0.1665039062500,
            0.4650878906250,
            0.7797851562500,
            -0.2003173828125,
            0.1015625000000,
            -0.0582275390625,
            0.0330810546875,
            -0.0189208984375,
        ],
        [
            -0.0189208984375,
            0.0330810546875,
            -0.0582275390625,
            0.1015625000000,
            -0.2003173828125,
            0.7797851562500,
            0.4650878906250,
            -0.1665039062500,
            0.0891113281250,
            -0.0517578125000,
            0.0292968750000,
            -0.0291748046875,
        ],
        [
            -0.0083007812500,
            0.0148925781250,
            -0.0266113281250,
            0.0476074218750,
            -0.1022949218750,
            0.9721679687500,
            0.1373291015625,
            -0.0594482421875,
            0.0332031250000,
            -0.0196533203125,
            0.0109863281250,
            0.0017089843750,
        ],
    ],
    dtype=np.float64,
)

# Reversed kernels for np.convolve / sliding dot-product alignment
_TAPS = _POLYPHASE_PHASES.shape[1]  # 12
_CENTER_TAP = 6  # Center alignment tap index


def _polyphase_peaks_for_channel(ch: np.ndarray) -> np.ndarray:
    """Return per-sample max(|sample|, |phase0..3|) linear envelope for one channel."""
    n = ch.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    # Zero-pad so every sample index n has its 12-tap neighborhood centered at tap 6
    padded = np.pad(ch, (_CENTER_TAP, _TAPS - 1 - _CENTER_TAP), mode="constant")
    # Build strided view of shape (n, 12) with zero data copy
    strides = (padded.strides[0], padded.strides[0])
    windows = np.lib.stride_tricks.as_strided(padded, shape=(n, _TAPS), strides=strides)

    # Multiply (n, 12) @ (12, 4) -> (n, 4) interpolated phases simultaneously
    interp = np.abs(windows @ _POLYPHASE_PHASES.T)
    env = np.max(interp, axis=1)
    # Include exact un-filtered sample peak as lower bound
    np.maximum(env, np.abs(ch), out=env)
    return env


def compute_true_peak_envelope(samples: np.ndarray) -> np.ndarray:
    """Compute per-sample maximum True Peak linear amplitude across all channels.

    Args:
        samples: Audio array shaped (N, C).

    Returns:
        1D float64 array of shape (N,) representing instantaneous True Peak envelope.
    """
    if samples.ndim == 1:
        samples = samples[:, np.newaxis]

    n, channels = samples.shape
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    # Process in chunks to keep peak memory bounded even for multi-minute 96kHz files
    chunk_size = 262144
    if n <= chunk_size:
        env = np.zeros(n, dtype=np.float64)
        for c in range(channels):
            ch_env = _polyphase_peaks_for_channel(samples[:, c].astype(np.float64, copy=False))
            np.maximum(env, ch_env, out=env)
        return env

    env = np.zeros(n, dtype=np.float64)
    overlap = _TAPS
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        win_start = max(0, start - overlap)
        win_end = min(n, end + overlap)
        trim_left = start - win_start
        trim_right = trim_left + (end - start)

        chunk_env = np.zeros(end - start, dtype=np.float64)
        for c in range(channels):
            seg = samples[win_start:win_end, c].astype(np.float64, copy=False)
            ch_env = _polyphase_peaks_for_channel(seg)[trim_left:trim_right]
            np.maximum(chunk_env, ch_env, out=chunk_env)
        env[start:end] = chunk_env
    return env


def measure_true_peak_linear(samples: np.ndarray) -> float:
    """Measure global maximum True Peak as linear amplitude."""
    if samples.size == 0:
        return 0.0
    env = compute_true_peak_envelope(samples)
    return float(np.max(env)) if env.size > 0 else 0.0


def linear_to_db(linear: float) -> float:
    """Convert linear amplitude to dB (floor at -160.0 dB)."""
    if linear <= 1e-8:
        return -160.0
    return 20.0 * math.log10(linear)


def measure_true_peak_dbtp(samples: np.ndarray) -> float:
    """Measure maximum ITU-R BS.1770-4 True Peak in dBTP."""
    return linear_to_db(measure_true_peak_linear(samples))


def measure_sample_peak_dbfs(samples: np.ndarray) -> float:
    """Measure maximum digital sample peak in dBFS."""
    if samples.size == 0:
        return -160.0
    peak = float(np.max(np.abs(samples)))
    return linear_to_db(peak)
