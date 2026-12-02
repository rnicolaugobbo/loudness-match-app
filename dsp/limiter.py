"""Studio Lookahead True-Peak Limiter & Iterative Loudness Convergence.

Behavior:
1. Measures deliverable Integrated Loudness (BS.1770-4) and True Peak.
2. Computes linear gain delta: target_lufs - deliverable_lufs.
3. If applying pure linear gain keeps True Peak <= ceiling_dbtp (default -0.1 dBTP),
   applies transparent linear scaling with ZERO dynamic alteration.
4. If linear gain would push True Peak above ceiling_dbtp, applies a transparent
   lookahead smooth-release True Peak limiter (zero latency shift, exact sample count
   preserved) and performs iterative gain-trim convergence so the processed file hits
   both target_lufs and True Peak <= ceiling_dbtp.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .bs1770 import GateMode, ShortClipPolicy, measure_loudness
from .true_peak import compute_true_peak_envelope, linear_to_db, measure_true_peak_dbtp


@dataclass(frozen=True)
class MatchProcessResult:
    """Outcome of matching deliverable audio to a target LUFS and True Peak ceiling."""

    audio: np.ndarray
    source_lufs: Optional[float]
    deliverable_before_lufs: Optional[float]
    deliverable_before_tp_dbtp: float
    output_lufs: Optional[float]
    output_tp_dbtp: float
    applied_gain_db: float
    limiter_engaged: bool
    max_gain_reduction_db: float
    is_short_clip: bool
    status: str  # 'matched_gain' | 'matched_limited' | 'copied_silent' | 'skipped_short'


def _smooth_lookahead_tp_limit(
    samples: np.ndarray,
    sample_rate: int,
    ceiling_dbtp: float,
    lookahead_ms: float = 5.0,
    release_ms: float = 60.0,
) -> tuple[np.ndarray, float]:
    """Apply zero-latency-shift lookahead True Peak limiting.

    Preserves exact sample count and avoids inter-sample overshoots by running
    on the 4x polyphase True Peak envelope.
    """
    n = samples.shape[0]
    if n == 0:
        return samples.copy(), 0.0

    ceiling_lin = 10.0 ** (ceiling_dbtp / 20.0)
    # Use a tiny safety margin (-0.005 dB) during envelope shaping so 4x FIR
    # reconstruction after gain modulation stays strictly <= ceiling_dbtp.
    target_lin = ceiling_lin * (10.0 ** (-0.005 / 20.0))

    tp_env = compute_true_peak_envelope(samples)
    max_tp = float(np.max(tp_env))
    if max_tp <= ceiling_lin:
        return samples.copy(), 0.0

    # Required instantaneous gain <= 1.0
    required_gain = np.ones(n, dtype=np.float64)
    over = tp_env > target_lin
    required_gain[over] = target_lin / tp_env[over]

    # Lookahead window: take sliding minimum over future [i .. i + L]
    lookahead_samples = max(1, int(round((lookahead_ms / 1000.0) * sample_rate)))
    # Reverse + forward minimum filter using block-wise / rolling min or fast scipy-free deque
    # Using a backward-forward O(N) sliding window minimum (van Herk / Lemire) or chunked min:
    held_gain = _sliding_future_min(required_gain, lookahead_samples)

    # Smooth attack (ramp into gain reduction over lookahead) and exponential release
    attack_coeff = math.exp(-1.0 / max(1.0, lookahead_samples * 0.35))
    release_samples = max(1.0, (release_ms / 1000.0) * sample_rate)
    release_coeff = math.exp(-1.0 / release_samples)

    smoothed_gain = _envelope_smooth(held_gain, attack_coeff, release_coeff)
    # Never exceed required_gain at peaks (hard safety clamp against overshoots)
    np.minimum(smoothed_gain, required_gain, out=smoothed_gain)

    limited = samples * smoothed_gain[:, np.newaxis]

    # Post-pass verification on actual 4x True Peak (since fast gain changes can slightly
    # alter inter-sample slopes, do one fast safety trim pass if needed).
    post_tp = compute_true_peak_envelope(limited)
    max_post = float(np.max(post_tp))
    if max_post > ceiling_lin:
        safety_scale = (ceiling_lin * (10.0 ** (-0.002 / 20.0))) / max_post
        limited *= safety_scale
        min_gain = float(np.min(smoothed_gain)) * safety_scale
    else:
        min_gain = float(np.min(smoothed_gain))

    max_gr_db = abs(linear_to_db(max(min_gain, 1e-8)))
    return limited, max_gr_db


def _sliding_future_min(arr: np.ndarray, window: int) -> np.ndarray:
    """Compute sliding minimum over [i, min(n, i + window)) in O(N) using van Herk algorithm."""
    n = arr.shape[0]
    if window <= 1 or n <= 1:
        return arr.copy()
    w = min(window, n)

    # Pad end with 1.0 (neutral max gain) to multiple of w
    pad_len = (w - (n % w)) % w
    padded = np.pad(arr, (0, pad_len), mode="constant", constant_values=1.0)
    m = padded.shape[0]
    blocks = padded.reshape(-1, w)

    # Prefix min from left of each block, suffix min from right of each block
    # Prefix min: blocks[:, j] = min(blocks[:, 0..j])
    prefix = np.minimum.accumulate(blocks, axis=1)
    suffix = np.minimum.accumulate(blocks[:, ::-1], axis=1)[:, ::-1]

    # For index i in [k*w .. (k+1)*w - 1], future window [i .. i+w-1] spans suffix[k, j] and prefix[k+1, j-1]
    out = np.empty_like(padded)
    num_blocks = blocks.shape[0]
    for b in range(num_blocks):
        start = b * w
        if b + 1 < num_blocks:
            # j = 0 -> suffix[b, 0]; j > 0 -> min(suffix[b, j], prefix[b+1, j-1])
            out[start] = suffix[b, 0]
            out[start + 1 : start + w] = np.minimum(suffix[b, 1:], prefix[b + 1, :-1])
        else:
            out[start : start + w] = suffix[b, :]
    return out[:n]


def _envelope_smooth(target: np.ndarray, attack_coeff: float, release_coeff: float) -> np.ndarray:
    """Fast gain-smoothing follower (attack when gain drops, release when gain recovers)."""
    n = target.shape[0]
    out = np.empty(n, dtype=np.float64)
    # Fast path: if all samples are 1.0, skip loop
    if float(np.min(target)) >= 1.0 - 1e-12:
        out.fill(1.0)
        return out

    g = 1.0
    one_m_att = 1.0 - attack_coeff
    one_m_rel = 1.0 - release_coeff
    # Only run sample-by-sample loop where gain < 1.0 or recovering
    t_list = target.tolist()
    out_list = [1.0] * n
    for i, t in enumerate(t_list):
        if t < g:
            g = attack_coeff * g + one_m_att * t
        elif g < 1.0 or t < 1.0:
            g = release_coeff * g + one_m_rel * t
        out_list[i] = g
    return np.array(out_list, dtype=np.float64)


def match_loudness_and_limit(
    deliverable_samples: np.ndarray,
    sample_rate: int,
    target_lufs: Optional[float],
    ceiling_dbtp: float = -0.1,
    gate_mode: GateMode = "program",
    short_clip_policy: ShortClipPolicy = "ungated_fallback",
) -> MatchProcessResult:
    """Match deliverable audio to target_lufs while enforcing True Peak <= ceiling_dbtp."""
    if deliverable_samples.ndim == 1:
        work = deliverable_samples[:, np.newaxis].astype(np.float64, copy=False)
    else:
        work = deliverable_samples.astype(np.float64, copy=False)

    before_res = measure_loudness(
        work, sample_rate, gate_mode=gate_mode, short_clip_policy=short_clip_policy
    )
    before_tp = measure_true_peak_dbtp(work)

    if before_res.gate_mode_used == "short_clip_skipped":
        return MatchProcessResult(
            audio=work.copy(),
            source_lufs=target_lufs,
            deliverable_before_lufs=before_res.integrated_lufs,
            deliverable_before_tp_dbtp=before_tp,
            output_lufs=before_res.integrated_lufs,
            output_tp_dbtp=before_tp,
            applied_gain_db=0.0,
            limiter_engaged=False,
            max_gain_reduction_db=0.0,
            is_short_clip=before_res.is_short_clip,
            status="skipped_short",
        )

    if target_lufs is None or before_res.integrated_lufs is None or before_res.is_silent:
        return MatchProcessResult(
            audio=work.copy(),
            source_lufs=target_lufs,
            deliverable_before_lufs=before_res.integrated_lufs,
            deliverable_before_tp_dbtp=before_tp,
            output_lufs=before_res.integrated_lufs,
            output_tp_dbtp=before_tp,
            applied_gain_db=0.0,
            limiter_engaged=False,
            max_gain_reduction_db=0.0,
            is_short_clip=before_res.is_short_clip,
            status="copied_silent",
        )

    delta_db = target_lufs - before_res.integrated_lufs
    predicted_tp = before_tp + delta_db

    # Case 1: Pure linear gain keeps True Peak <= ceiling_dbtp
    if predicted_tp <= ceiling_dbtp - 1e-4:
        gain_lin = 10.0 ** (delta_db / 20.0)
        out_audio = work * gain_lin
        out_res = measure_loudness(
            out_audio, sample_rate, gate_mode=gate_mode, short_clip_policy=short_clip_policy
        )
        out_tp = measure_true_peak_dbtp(out_audio)
        return MatchProcessResult(
            audio=out_audio,
            source_lufs=target_lufs,
            deliverable_before_lufs=before_res.integrated_lufs,
            deliverable_before_tp_dbtp=before_tp,
            output_lufs=out_res.integrated_lufs,
            output_tp_dbtp=out_tp,
            applied_gain_db=delta_db,
            limiter_engaged=False,
            max_gain_reduction_db=0.0,
            is_short_clip=before_res.is_short_clip,
            status="matched_gain",
        )

    # Case 2: Linear gain exceeds True Peak ceiling -> iterative gain + lookahead limiting
    cumulative_gain_db = delta_db
    max_gr_db = 0.0
    out_audio = work * (10.0 ** (delta_db / 20.0))
    out_audio, gr = _smooth_lookahead_tp_limit(out_audio, sample_rate, ceiling_dbtp)
    max_gr_db = max(max_gr_db, gr)

    for _ in range(3):
        curr_res = measure_loudness(
            out_audio, sample_rate, gate_mode=gate_mode, short_clip_policy=short_clip_policy
        )
        if curr_res.integrated_lufs is None:
            break
        err_db = target_lufs - curr_res.integrated_lufs
        if abs(err_db) <= 0.03:
            break
        # Apply make-up / trim, then re-limit cleanly from scaled clean source if boosting
        # to avoid stacking multiple limiter envelopes.
        if err_db > 0.0:
            cumulative_gain_db += min(err_db * 1.15, 6.0)
            candidate = work * (10.0 ** (cumulative_gain_db / 20.0))
            out_audio, gr = _smooth_lookahead_tp_limit(candidate, sample_rate, ceiling_dbtp)
            max_gr_db = max(max_gr_db, gr)
        else:
            # Pulling down never needs re-limiting unless still over ceiling
            cumulative_gain_db += err_db
            out_audio = out_audio * (10.0 ** (err_db / 20.0))

    # Final hard ceiling safeguard
    out_tp = measure_true_peak_dbtp(out_audio)
    if out_tp > ceiling_dbtp:
        out_audio, gr = _smooth_lookahead_tp_limit(out_audio, sample_rate, ceiling_dbtp)
        max_gr_db = max(max_gr_db, gr)
        out_tp = measure_true_peak_dbtp(out_audio)

    out_res = measure_loudness(
        out_audio, sample_rate, gate_mode=gate_mode, short_clip_policy=short_clip_policy
    )

    return MatchProcessResult(
        audio=out_audio,
        source_lufs=target_lufs,
        deliverable_before_lufs=before_res.integrated_lufs,
        deliverable_before_tp_dbtp=before_tp,
        output_lufs=out_res.integrated_lufs,
        output_tp_dbtp=out_tp,
        applied_gain_db=cumulative_gain_db,
        limiter_engaged=True,
        max_gain_reduction_db=max_gr_db,
        is_short_clip=before_res.is_short_clip,
        status="matched_limited",
    )
