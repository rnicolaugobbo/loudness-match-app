"""Verify ITU-R BS.1770-4 and True Peak accuracy against FFmpeg ebur128."""

import math
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from dsp.audio_io import AudioData, read_audio, write_audio
from dsp.bs1770 import measure_loudness
from dsp.true_peak import measure_true_peak_dbtp


def _ffmpeg_ebur128(wav_path: Path) -> tuple[float, float]:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("ffmpeg not available")
    res = subprocess.run(
        [ffmpeg, "-nostats", "-i", str(wav_path), "-filter_complex", "ebur128=peak=true", "-f", "null", "-"],
        capture_output=True,
        text=True,
        check=True,
    )
    i_matches = re.findall(r"^\s*I:\s*(-?\d+(?:\.\d+)?)\s*LUFS", res.stderr, flags=re.MULTILINE)
    tp_matches = re.findall(r"^\s*Peak:\s*(-?\d+(?:\.\d+)?)\s*dBFS", res.stderr, flags=re.MULTILINE)
    assert i_matches, f"Failed to parse I: from ffmpeg:\n{res.stderr}"
    assert tp_matches, f"Failed to parse Peak: from ffmpeg:\n{res.stderr}"
    return float(i_matches[-1]), float(tp_matches[-1])


def _make_speech_like_signal(sr: int, duration_s: float, channels: int, amp: float = 0.15) -> np.ndarray:
    n = int(round(sr * duration_s))
    t = np.arange(n, dtype=np.float64) / sr
    # Mix fundamental + harmonics + quiet pause in middle to exercise gating
    sig = (
        0.55 * np.sin(2.0 * np.pi * 220.0 * t)
        + 0.30 * np.sin(2.0 * np.pi * 880.0 * t)
        + 0.15 * np.sin(2.0 * np.pi * 2400.0 * t)
    ) * amp
    if duration_s >= 1.5:
        # Insert 0.5s silence block to verify relative/absolute gating parity
        s0 = int(0.6 * sr)
        s1 = int(1.1 * sr)
        sig[s0:s1] *= 0.001
    out = np.tile(sig[:, None], (1, channels))
    return out


@pytest.mark.parametrize(
    "sr,dur,channels,bits",
    [
        (48000, 2.0, 2, 24),
        (48000, 0.5, 1, 24),
        (44100, 2.0, 2, 16),
        (96000, 1.5, 2, 24),
    ],
)
def test_lufs_matches_ffmpeg_ebur128(tmp_path: Path, sr: int, dur: float, channels: int, bits: int):
    samples = _make_speech_like_signal(sr, dur, channels, amp=0.12)
    wav_path = tmp_path / f"sig_{sr}_{channels}ch_{bits}b.wav"
    meta = AudioData(
        samples=samples,
        sample_rate=sr,
        num_channels=channels,
        bit_depth=bits,
        sample_format="pcm_int",
        container="wav",
        ext=".wav",
    )
    write_audio(wav_path, meta, samples, dither=False)

    reloaded = read_audio(wav_path)
    our_res = measure_loudness(reloaded.samples, reloaded.sample_rate, gate_mode="program")
    our_tp = measure_true_peak_dbtp(reloaded.samples)

    ff_i, ff_tp = _ffmpeg_ebur128(wav_path)
    assert our_res.integrated_lufs is not None
    assert abs(our_res.integrated_lufs - ff_i) <= 0.15, f"LUFS mismatch: ours={our_res.integrated_lufs}, ffmpeg={ff_i}"
    assert abs(our_tp - ff_tp) <= 0.25, f"TP mismatch: ours={our_tp}, ffmpeg={ff_tp}"


def test_intersample_true_peak_detection():
    # A 12 kHz cosine sampled at 48 kHz with phase pi/4 has sample peaks at cos(pi/4)=0.7071 (-3.01 dBFS)
    # while true continuous-time peak is 1.0 (0.0 dBTP)!
    sr = 48000
    n = 4800
    t = np.arange(n, dtype=np.float64)
    sig = np.cos(2.0 * np.pi * (12000.0 / sr) * t + math.pi / 4.0)[:, None] * 0.9
    sample_peak_db = 20.0 * math.log10(float(np.max(np.abs(sig))))
    tp_db = measure_true_peak_dbtp(sig)
    assert sample_peak_db < -3.5
    assert tp_db > -1.2, f"Inter-sample true peak should exceed sample peak significantly, got {tp_db}"


def test_short_clip_under_400ms_policies():
    sr = 48000
    samples = _make_speech_like_signal(sr, 0.25, 1, amp=0.2)
    res_fallback = measure_loudness(samples, sr, gate_mode="program", short_clip_policy="ungated_fallback")
    assert res_fallback.is_short_clip is True
    assert res_fallback.integrated_lufs is not None
    assert res_fallback.gate_mode_used == "short_clip_ungated"

    res_skip = measure_loudness(samples, sr, gate_mode="program", short_clip_policy="skip")
    assert res_skip.is_short_clip is True
    assert res_skip.integrated_lufs is None
    assert res_skip.gate_mode_used == "short_clip_skipped"


def test_51_surround_channel_weights():
    sr = 48000
    n = sr
    t = np.arange(n, dtype=np.float64) / sr
    tone = 0.1 * np.sin(2.0 * np.pi * 1000.0 * t)
    # Put signal ONLY in LFE (channel index 3) -> should be silent (weight 0.0)
    lfe_only = np.zeros((n, 6), dtype=np.float64)
    lfe_only[:, 3] = tone
    res_lfe = measure_loudness(lfe_only, sr)
    assert res_lfe.is_silent is True
    assert res_lfe.integrated_lufs is None
