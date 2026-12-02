"""Tests for WAV chunk preservation, exact sample count, linear gain, and True Peak limiting."""

from pathlib import Path
import struct

import numpy as np

from dsp.audio_io import AudioData, read_audio, write_audio
from dsp.bs1770 import measure_loudness
from dsp.limiter import match_loudness_and_limit
from dsp.true_peak import measure_true_peak_dbtp


def test_wav_preserves_bext_chunk_and_exact_500ms_length(tmp_path: Path):
    sr = 48000
    n = 24000  # Exact 500.0 ms
    t = np.arange(n, dtype=np.float64) / sr
    samples = (0.1 * np.sin(2.0 * np.pi * 1000.0 * t))[:, None]

    bext_payload = b"Pro Tools BWF Metadata\x00" + b"\x00" * 40
    ixml_payload = b"<BWFXML><PROJECT>PTBR_VO</PROJECT></BWFXML>"

    wav_in = tmp_path / "line_500ms.wav"
    meta = AudioData(
        samples=samples,
        sample_rate=sr,
        num_channels=1,
        bit_depth=24,
        sample_format="pcm_int",
        container="wav",
        ext=".wav",
        extra_chunks_before=[(b"bext", bext_payload)],
        extra_chunks_after=[(b"iXML", ixml_payload)],
    )
    write_audio(wav_in, meta, samples, dither=False)

    reloaded = read_audio(wav_in)
    assert reloaded.samples.shape == (24000, 1)
    assert reloaded.bit_depth == 24
    assert reloaded.sample_rate == 48000
    assert (b"bext", bext_payload) in reloaded.extra_chunks_before
    assert (b"iXML", ixml_payload) in reloaded.extra_chunks_after


def test_linear_gain_match_exact_lufs_and_duration():
    sr = 48000
    n = 24000  # 500 ms
    t = np.arange(n, dtype=np.float64) / sr
    deliv = (0.05 * np.sin(2.0 * np.pi * 1000.0 * t))[:, None]

    res = match_loudness_and_limit(deliv, sr, target_lufs=-22.0, ceiling_dbtp=-0.1)
    assert res.status == "matched_gain"
    assert res.limiter_engaged is False
    assert res.audio.shape == deliv.shape
    assert abs(res.output_lufs - (-22.0)) < 0.02
    assert res.output_tp_dbtp <= -0.1


def test_true_peak_limiter_enforces_minus_01_dbtp_and_converges(tmp_path: Path):
    sr = 48000
    n = sr * 2
    t = np.arange(n, dtype=np.float64) / sr
    # Low average body + sharp transient peaks so boosting to -14 LUFS requires limiting
    body = 0.04 * np.sin(2.0 * np.pi * 440.0 * t)
    spikes = np.zeros_like(body)
    spikes[12000:12060] = 0.65 * np.sin(2.0 * np.pi * 3000.0 * t[12000:12060])
    spikes[48000:48060] = 0.65 * np.sin(2.0 * np.pi * 3000.0 * t[48000:48060])
    deliv = np.tile((body + spikes)[:, None], (1, 2))

    target_lufs = -16.0
    res = match_loudness_and_limit(deliv, sr, target_lufs=target_lufs, ceiling_dbtp=-0.1)

    assert res.status == "matched_limited"
    assert res.limiter_engaged is True
    assert res.audio.shape == deliv.shape
    assert res.output_tp_dbtp <= -0.10 + 1e-6
    assert abs(res.output_lufs - target_lufs) <= 0.15

    # Also verify after 24-bit PCM quantization round-trip
    out_wav = tmp_path / "limited_24bit.wav"
    meta = AudioData(
        samples=deliv,
        sample_rate=sr,
        num_channels=2,
        bit_depth=24,
        sample_format="pcm_int",
        container="wav",
        ext=".wav",
    )
    write_audio(out_wav, meta, res.audio, dither=True)
    reloaded = read_audio(out_wav)
    assert reloaded.samples.shape == deliv.shape
    assert measure_true_peak_dbtp(reloaded.samples) <= -0.095
    assert abs(measure_loudness(reloaded.samples, sr).integrated_lufs - target_lufs) <= 0.15
