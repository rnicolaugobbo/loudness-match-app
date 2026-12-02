"""ITU-R BS.1770-4 / EBU R128 Integrated Loudness Engine.

Matches iZotope Insight 2's ITU-R BS.1770-4 / EBU R128 measurement:
- Stage 1 K-weighting high-shelf pre-filter + Stage 2 RLB high-pass filter.
- Exact ITU-R BS.1770-4 coefficients at 48 kHz and bilinear-transformed
  prototype coefficients for arbitrary sample rates.
- Uses macOS Accelerate.framework (vDSP_deq22D) when available for C/SIMD speed,
  with an exact pure-Python/NumPy fallback.
- Supports Program gating (-70 LKFS absolute, -10 LU relative, 400ms blocks /
  100ms hop) and Ungated (BS.1770-1) mode, plus explicit short-clip (<400ms)
  handling.
"""

from __future__ import annotations

import ctypes
import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal, Optional

import numpy as np

GateMode = Literal["program", "ungated"]
ShortClipPolicy = Literal["ungated_fallback", "skip"]

# ITU-R BS.1770-4 exact 48 kHz biquad coefficients
_BS1770_48K_S1_B = (1.53512485958697, -2.69169618940638, 1.19839281085285)
_BS1770_48K_S1_A = (1.0, -1.69065929318241, 0.73248077421585)
_BS1770_48K_S2_B = (1.0, -2.0, 1.0)
_BS1770_48K_S2_A = (1.0, -1.99004745483398, 0.99007225036621)

# Surround gain (+1.5 dB = 10^(1.5/10) = 1.4125375446227544; ITU rounds 1.41)
_SURROUND_WEIGHT = 10.0 ** (1.5 / 10.0)


def _load_vdsp():
    """Load macOS Accelerate vDSP_deq22D if available."""
    try:
        lib = ctypes.CDLL("/System/Library/Frameworks/Accelerate.framework/Accelerate")
        fn = lib.vDSP_deq22D
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_long,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_long,
            ctypes.c_ulong,
        ]
        fn.restype = None
        return fn
    except Exception:
        return None


_VDSP_DEQ22D = _load_vdsp()


@lru_cache(maxsize=64)
def k_weighting_coefficients(
    sample_rate: int,
) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    """Return (b1, a1, b2, a2) ITU-R BS.1770-4 K-weighting biquad coefficients."""
    if sample_rate == 48000:
        return _BS1770_48K_S1_B, _BS1770_48K_S1_A, _BS1770_48K_S2_B, _BS1770_48K_S2_A

    # Stage 1: High-shelf filter (Brecht De Man / ITU-R BS.1770 analog prototype)
    f0_s1 = 1681.974450955533
    db_gain = 3.999843853973347
    q_s1 = 0.7071752369554196
    k1 = math.tan(math.pi * f0_s1 / sample_rate)
    vh = 10.0 ** (db_gain / 20.0)
    vb = vh ** 0.4996667741545416
    a0_s1 = 1.0 + k1 / q_s1 + k1 * k1
    b1 = (
        (vh + vb * k1 / q_s1 + k1 * k1) / a0_s1,
        2.0 * (k1 * k1 - vh) / a0_s1,
        (vh - vb * k1 / q_s1 + k1 * k1) / a0_s1,
    )
    a1 = (
        1.0,
        2.0 * (k1 * k1 - 1.0) / a0_s1,
        (1.0 - k1 / q_s1 + k1 * k1) / a0_s1,
    )

    # Stage 2: RLB High-pass filter
    f0_s2 = 38.13547087602444
    q_s2 = 0.5003270373238773
    k2 = math.tan(math.pi * f0_s2 / sample_rate)
    a0_s2 = 1.0 + k2 / q_s2 + k2 * k2
    b2 = (1.0, -2.0, 1.0)
    a2 = (
        1.0,
        2.0 * (k2 * k2 - 1.0) / a0_s2,
        (1.0 - k2 / q_s2 + k2 * k2) / a0_s2,
    )
    return b1, a1, b2, a2


def apply_biquad(x: np.ndarray, b: tuple[float, float, float], a: tuple[float, float, float]) -> np.ndarray:
    """Apply 2nd-order IIR biquad filter to 1D float64 array."""
    n = x.shape[0]
    if n == 0:
        return x.copy()

    if _VDSP_DEQ22D is not None:
        buf_in = np.zeros(n + 2, dtype=np.float64)
        buf_in[2:] = x
        buf_out = np.zeros(n + 2, dtype=np.float64)
        coeffs = np.array([b[0], b[1], b[2], a[1], a[2]], dtype=np.float64)
        _VDSP_DEQ22D(
            buf_in.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            1,
            coeffs.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            buf_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            1,
            n,
        )
        return buf_out[2:]

    # Pure-Python Direct Form I fallback (used only when Accelerate is unavailable)
    b0, b1, b2 = b
    _, a1, a2 = a
    y = np.empty(n, dtype=np.float64)
    x1 = x2 = y1 = y2 = 0.0
    for i in range(n):
        xi = float(x[i])
        yi = b0 * xi + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
        y[i] = yi
        x2, x1 = x1, xi
        y2, y1 = y1, yi
    return y


def k_weight_audio(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    """Apply BS.1770-4 K-weighting across all channels.

    Args:
        samples: Float64 array of shape (num_samples, num_channels).
        sample_rate: Sample rate in Hz.
    """
    b1, a1, b2, a2 = k_weighting_coefficients(sample_rate)
    out = np.empty_like(samples, dtype=np.float64)
    for ch in range(samples.shape[1]):
        stage1 = apply_biquad(samples[:, ch], b1, a1)
        out[:, ch] = apply_biquad(stage1, b2, a2)
    return out


def channel_weights(num_channels: int) -> np.ndarray:
    """Return ITU-R BS.1770-4 channel weighting factors."""
    if num_channels == 1:
        return np.array([1.0], dtype=np.float64)
    if num_channels == 2:
        return np.array([1.0, 1.0], dtype=np.float64)
    if num_channels == 3:
        return np.array([1.0, 1.0, 1.0], dtype=np.float64)
    if num_channels == 4:
        return np.array([1.0, 1.0, _SURROUND_WEIGHT, _SURROUND_WEIGHT], dtype=np.float64)
    if num_channels == 5:
        return np.array([1.0, 1.0, 1.0, _SURROUND_WEIGHT, _SURROUND_WEIGHT], dtype=np.float64)
    if num_channels == 6:
        # 5.1: L, R, C, LFE (0.0), Ls, Rs
        return np.array([1.0, 1.0, 1.0, 0.0, _SURROUND_WEIGHT, _SURROUND_WEIGHT], dtype=np.float64)
    if num_channels == 8:
        # 7.1: L, R, C, LFE (0.0), Lss, Rss, Lrs, Rrs
        return np.array(
            [1.0, 1.0, 1.0, 0.0, _SURROUND_WEIGHT, _SURROUND_WEIGHT, _SURROUND_WEIGHT, _SURROUND_WEIGHT],
            dtype=np.float64,
        )
    weights = np.ones(num_channels, dtype=np.float64)
    if num_channels > 3:
        weights[3] = 0.0
    if num_channels > 4:
        weights[4:] = _SURROUND_WEIGHT
    return weights


@dataclass(frozen=True)
class LoudnessResult:
    """Result of ITU-R BS.1770-4 / EBU R128 loudness analysis."""

    integrated_lufs: Optional[float]
    ungated_lufs: Optional[float]
    duration_ms: float
    num_samples: int
    sample_rate: int
    num_channels: int
    is_short_clip: bool
    is_silent: bool
    gate_mode_used: str
    valid_blocks: int


def _power_to_lufs(power: float) -> Optional[float]:
    if power <= 0.0 or not math.isfinite(power):
        return None
    return -0.691 + 10.0 * math.log10(power)


def measure_loudness(
    samples: np.ndarray,
    sample_rate: int,
    gate_mode: GateMode = "program",
    short_clip_policy: ShortClipPolicy = "ungated_fallback",
) -> LoudnessResult:
    """Measure integrated loudness (LUFS) per ITU-R BS.1770-4 / Insight 2.

    Args:
        samples: Audio array shaped (N, C) normalized to [-1.0, 1.0].
        sample_rate: Sample rate in Hz.
        gate_mode: 'program' (BS.1770-4 / EBU R128 gated) or 'ungated' (BS.1770-1).
        short_clip_policy: How to treat files shorter than one 400ms gating block.
    """
    if samples.ndim == 1:
        samples = samples[:, np.newaxis]

    num_samples, num_channels = samples.shape
    duration_ms = (num_samples / float(sample_rate)) * 1000.0 if sample_rate > 0 else 0.0

    if num_samples == 0 or sample_rate <= 0:
        return LoudnessResult(
            integrated_lufs=None,
            ungated_lufs=None,
            duration_ms=duration_ms,
            num_samples=num_samples,
            sample_rate=sample_rate,
            num_channels=num_channels,
            is_short_clip=True,
            is_silent=True,
            gate_mode_used="empty",
            valid_blocks=0,
        )

    weighted_samples = k_weight_audio(samples.astype(np.float64, copy=False), sample_rate)
    weights = channel_weights(num_channels)

    # Weighted instantaneous power per sample: sum_c G_c * y_c[n]^2
    weighted_sq = (weighted_samples * weighted_samples) @ weights

    total_mean_power = float(np.mean(weighted_sq))
    ungated_lufs = _power_to_lufs(total_mean_power)

    block_len = int(round(0.400 * sample_rate))
    hop_len = max(1, int(round(0.100 * sample_rate)))
    is_short_clip = num_samples < block_len

    if gate_mode == "ungated":
        return LoudnessResult(
            integrated_lufs=ungated_lufs,
            ungated_lufs=ungated_lufs,
            duration_ms=duration_ms,
            num_samples=num_samples,
            sample_rate=sample_rate,
            num_channels=num_channels,
            is_short_clip=is_short_clip,
            is_silent=ungated_lufs is None or ungated_lufs <= -70.0,
            gate_mode_used="ungated",
            valid_blocks=1 if not is_short_clip else 0,
        )

    if is_short_clip:
        if short_clip_policy == "ungated_fallback":
            is_silent = ungated_lufs is None or ungated_lufs <= -120.0
            return LoudnessResult(
                integrated_lufs=ungated_lufs,
                ungated_lufs=ungated_lufs,
                duration_ms=duration_ms,
                num_samples=num_samples,
                sample_rate=sample_rate,
                num_channels=num_channels,
                is_short_clip=True,
                is_silent=is_silent,
                gate_mode_used="short_clip_ungated",
                valid_blocks=0,
            )
        return LoudnessResult(
            integrated_lufs=None,
            ungated_lufs=ungated_lufs,
            duration_ms=duration_ms,
            num_samples=num_samples,
            sample_rate=sample_rate,
            num_channels=num_channels,
            is_short_clip=True,
            is_silent=True,
            gate_mode_used="short_clip_skipped",
            valid_blocks=0,
        )

    # Compute 400ms block powers with 100ms hop via O(N) prefix sums
    cumsum = np.empty(num_samples + 1, dtype=np.float64)
    cumsum[0] = 0.0
    np.cumsum(weighted_sq, out=cumsum[1:])

    starts = np.arange(0, num_samples - block_len + 1, hop_len, dtype=np.int64)
    block_powers = (cumsum[starts + block_len] - cumsum[starts]) / float(block_len)

    # Step 1: Absolute gate at -70.0 LUFS
    abs_gate_power = 10.0 ** ((-70.0 + 0.691) / 10.0)
    above_abs = block_powers[block_powers > abs_gate_power]

    if above_abs.size == 0:
        return LoudnessResult(
            integrated_lufs=None,
            ungated_lufs=ungated_lufs,
            duration_ms=duration_ms,
            num_samples=num_samples,
            sample_rate=sample_rate,
            num_channels=num_channels,
            is_short_clip=False,
            is_silent=True,
            gate_mode_used="program",
            valid_blocks=0,
        )

    # Step 2: Relative gate = Gamma_a - 10.0 LU
    gamma_a = -0.691 + 10.0 * math.log10(float(np.mean(above_abs)))
    rel_threshold_lufs = gamma_a - 10.0
    rel_gate_power = 10.0 ** ((rel_threshold_lufs + 0.691) / 10.0)

    above_rel = block_powers[block_powers > rel_gate_power]
    if above_rel.size == 0:
        return LoudnessResult(
            integrated_lufs=None,
            ungated_lufs=ungated_lufs,
            duration_ms=duration_ms,
            num_samples=num_samples,
            sample_rate=sample_rate,
            num_channels=num_channels,
            is_short_clip=False,
            is_silent=True,
            gate_mode_used="program",
            valid_blocks=0,
        )

    integrated = _power_to_lufs(float(np.mean(above_rel)))
    return LoudnessResult(
        integrated_lufs=integrated,
        ungated_lufs=ungated_lufs,
        duration_ms=duration_ms,
        num_samples=num_samples,
        sample_rate=sample_rate,
        num_channels=num_channels,
        is_short_clip=False,
        is_silent=False,
        gate_mode_used="program",
        valid_blocks=int(above_rel.size),
    )
