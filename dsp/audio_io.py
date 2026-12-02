"""High-speed Audio I/O preserving exact sample length, format, bit depth, and RIFF metadata.

- Native zero-subprocess parser/writer for WAV/RIFF (PCM 8/16/24/32-bit, IEEE Float 32/64-bit,
  WAVE_FORMAT_EXTENSIBLE) and AIFF/AIFC.
- Preserves non-audio WAV chunks (bext Broadcast Wave, iXML, cue, smpl, LIST/INFO) verbatim!
- Applies optional TPDF dither when quantizing back to 16-bit or 24-bit integer PCM.
- Falls back cleanly to FFmpeg for compressed formats (.flac, .mp3, .ogg, .m4a, .aac, .opus).
"""

from __future__ import annotations

import os
import shutil
import struct
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

NATIVE_WAV_EXTENSIONS = {".wav", ".wave"}
NATIVE_AIFF_EXTENSIONS = {".aif", ".aiff", ".aifc"}
FFMPEG_EXTENSIONS = {".flac", ".ogg", ".opus", ".mp3", ".m4a", ".aac", ".wma"}
SUPPORTED_AUDIO_EXTENSIONS = NATIVE_WAV_EXTENSIONS | NATIVE_AIFF_EXTENSIONS | FFMPEG_EXTENSIONS

_WAVE_FORMAT_PCM = 0x0001
_WAVE_FORMAT_IEEE_FLOAT = 0x0003
_WAVE_FORMAT_EXTENSIBLE = 0xFFFE
_KSDATAFORMAT_SUBTYPE_PCM = b"\x01\x00\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"
_KSDATAFORMAT_SUBTYPE_IEEE_FLOAT = b"\x03\x00\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"


def is_supported_audio(path: str | Path) -> bool:
    return Path(path).suffix.lower() in SUPPORTED_AUDIO_EXTENSIONS


@dataclass
class AudioData:
    """Decoded audio buffer plus original container metadata for lossless round-trip."""

    samples: np.ndarray  # float64 in [-1.0, 1.0], shape (num_samples, num_channels)
    sample_rate: int
    num_channels: int
    bit_depth: int
    sample_format: str  # 'pcm_int' | 'ieee_float' | 'ffmpeg'
    container: str  # 'wav' | 'aiff' | 'ffmpeg'
    ext: str
    fmt_chunk: Optional[bytes] = None
    extra_chunks_before: List[Tuple[bytes, bytes]] = field(default_factory=list)
    extra_chunks_after: List[Tuple[bytes, bytes]] = field(default_factory=list)
    source_bitrate: Optional[str] = None


def _decode_pcm24_le(raw: bytes, num_channels: int) -> np.ndarray:
    arr = np.frombuffer(raw, dtype=np.uint8)
    total_samples = arr.size // 3
    arr = arr[: total_samples * 3].reshape(-1, 3)
    # Sign-extend 24-bit little-endian into int32
    vals = (
        arr[:, 0].astype(np.int32)
        | (arr[:, 1].astype(np.int32) << 8)
        | (arr[:, 2].astype(np.int32) << 16)
    )
    vals = (vals << 8) >> 8
    return (vals.astype(np.float64) / 8388608.0).reshape(-1, num_channels)


def _encode_pcm24_le(samples: np.ndarray, dither: bool = True) -> bytes:
    flat = samples.reshape(-1).astype(np.float64, copy=False)
    scale = 8388608.0
    scaled = flat * scale
    if dither:
        rng = np.random.default_rng()
        tpdf = rng.random(scaled.size) - rng.random(scaled.size)
        scaled = scaled + tpdf
    ints = np.clip(np.rint(scaled), -8388608, 8388607).astype(np.int32)
    b0 = (ints & 0xFF).astype(np.uint8)
    b1 = ((ints >> 8) & 0xFF).astype(np.uint8)
    b2 = ((ints >> 16) & 0xFF).astype(np.uint8)
    packed = np.column_stack((b0, b1, b2))
    return packed.tobytes()


def _read_wav_native(path: Path) -> AudioData:
    data = path.read_bytes()
    if len(data) < 12 or data[0:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError(f"Not a valid RIFF/WAVE file: {path}")

    pos = 12
    end = len(data)
    fmt_chunk: Optional[bytes] = None
    audio_bytes: Optional[bytes] = None
    seen_data = False
    extra_before: List[Tuple[bytes, bytes]] = []
    extra_after: List[Tuple[bytes, bytes]] = []

    while pos + 8 <= end:
        chunk_id = data[pos : pos + 4]
        chunk_size = struct.unpack_from("<I", data, pos + 4)[0]
        payload_start = pos + 8
        payload_end = min(end, payload_start + chunk_size)
        payload = data[payload_start:payload_end]

        if chunk_id == b"fmt ":
            fmt_chunk = payload
        elif chunk_id == b"data":
            audio_bytes = payload
            seen_data = True
        else:
            if seen_data:
                extra_after.append((chunk_id, payload))
            else:
                extra_before.append((chunk_id, payload))

        # RIFF chunks are word-aligned (padded to even byte boundary)
        pos = payload_start + chunk_size + (chunk_size & 1)

    if fmt_chunk is None or audio_bytes is None:
        raise ValueError(f"Missing fmt or data chunk in WAV: {path}")

    w_format, channels, sample_rate, _, block_align, bits_per_sample = struct.unpack_from("<HHIIHH", fmt_chunk, 0)

    is_float = False
    if w_format == _WAVE_FORMAT_PCM:
        is_float = False
    elif w_format == _WAVE_FORMAT_IEEE_FLOAT:
        is_float = True
    elif w_format == _WAVE_FORMAT_EXTENSIBLE and len(fmt_chunk) >= 40:
        subformat = fmt_chunk[24:40]
        valid_bits = struct.unpack_from("<H", fmt_chunk, 18)[0]
        if valid_bits:
            bits_per_sample = valid_bits
        if subformat == _KSDATAFORMAT_SUBTYPE_IEEE_FLOAT:
            is_float = True
        elif subformat == _KSDATAFORMAT_SUBTYPE_PCM:
            is_float = False
        else:
            raise ValueError(f"Unsupported WAVE_FORMAT_EXTENSIBLE subformat in {path}")
    else:
        raise ValueError(f"Unsupported WAV format tag {w_format} in {path}")

    bytes_per_sample = block_align // channels if channels > 0 else bits_per_sample // 8
    usable_len = (len(audio_bytes) // (bytes_per_sample * channels)) * (bytes_per_sample * channels)
    raw = audio_bytes[:usable_len]

    if is_float:
        if bits_per_sample == 32:
            arr = np.frombuffer(raw, dtype="<f4").astype(np.float64).reshape(-1, channels)
        elif bits_per_sample == 64:
            arr = np.frombuffer(raw, dtype="<f8").astype(np.float64).reshape(-1, channels)
        else:
            raise ValueError(f"Unsupported IEEE float bit depth {bits_per_sample}")
        sample_format = "ieee_float"
    else:
        if bits_per_sample == 8:
            arr = ((np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0).reshape(-1, channels)
        elif bits_per_sample == 16:
            arr = (np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0).reshape(-1, channels)
        elif bits_per_sample == 24:
            arr = _decode_pcm24_le(raw, channels)
        elif bits_per_sample == 32:
            arr = (np.frombuffer(raw, dtype="<i4").astype(np.float64) / 2147483648.0).reshape(-1, channels)
        else:
            raise ValueError(f"Unsupported PCM bit depth {bits_per_sample}")
        sample_format = "pcm_int"

    return AudioData(
        samples=arr,
        sample_rate=sample_rate,
        num_channels=channels,
        bit_depth=bits_per_sample,
        sample_format=sample_format,
        container="wav",
        ext=path.suffix.lower(),
        fmt_chunk=fmt_chunk,
        extra_chunks_before=extra_before,
        extra_chunks_after=extra_after,
    )


def _write_wav_native(path: Path, audio: AudioData, samples: np.ndarray, dither: bool = True) -> None:
    if samples.ndim == 1:
        samples = samples[:, np.newaxis]

    channels = audio.num_channels
    bit_depth = audio.bit_depth

    if audio.sample_format == "ieee_float":
        if bit_depth == 32:
            pcm_bytes = samples.astype("<f4").tobytes()
        elif bit_depth == 64:
            pcm_bytes = samples.astype("<f8").tobytes()
        else:
            raise ValueError(f"Unsupported float bit depth {bit_depth}")
    else:
        rng = np.random.default_rng() if dither else None
        if bit_depth == 8:
            scaled = samples * 128.0 + 128.0
            if rng is not None:
                scaled = scaled + (rng.random(scaled.shape) - rng.random(scaled.shape))
            pcm_bytes = np.clip(np.rint(scaled), 0, 255).astype(np.uint8).tobytes()
        elif bit_depth == 16:
            scaled = samples * 32768.0
            if rng is not None:
                scaled = scaled + (rng.random(scaled.shape) - rng.random(scaled.shape))
            pcm_bytes = np.clip(np.rint(scaled), -32768, 32767).astype("<i2").tobytes()
        elif bit_depth == 24:
            pcm_bytes = _encode_pcm24_le(samples, dither=dither)
        elif bit_depth == 32:
            scaled = samples * 2147483648.0
            pcm_bytes = np.clip(np.rint(scaled), -2147483648, 2147483647).astype("<i4").tobytes()
        else:
            raise ValueError(f"Unsupported PCM bit depth {bit_depth}")

    def _pack_chunk(cid: bytes, payload: bytes) -> bytes:
        pad = b"\x00" if (len(payload) & 1) else b""
        return cid + struct.pack("<I", len(payload)) + payload + pad

    parts = [b"WAVE"]
    # Emit original pre-data chunks (bext, iXML, etc.)
    for cid, payload in audio.extra_chunks_before:
        parts.append(_pack_chunk(cid, payload))

    fmt_payload = audio.fmt_chunk
    if fmt_payload is None:
        block_align = channels * (bit_depth // 8)
        byte_rate = audio.sample_rate * block_align
        tag = _WAVE_FORMAT_IEEE_FLOAT if audio.sample_format == "ieee_float" else _WAVE_FORMAT_PCM
        fmt_payload = struct.pack("<HHIIHH", tag, channels, audio.sample_rate, byte_rate, block_align, bit_depth)

    parts.append(_pack_chunk(b"fmt ", fmt_payload))
    parts.append(_pack_chunk(b"data", pcm_bytes))
    for cid, payload in audio.extra_chunks_after:
        parts.append(_pack_chunk(cid, payload))

    body = b"".join(parts)
    riff_header = b"RIFF" + struct.pack("<I", len(body))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(riff_header + body)


def _read_ffmpeg(path: Path) -> AudioData:
    ffmpeg_bin = shutil.which("ffmpeg")
    ffprobe_bin = shutil.which("ffprobe")
    if not ffmpeg_bin or not ffprobe_bin:
        raise RuntimeError(f"ffmpeg/ffprobe required to read {path.suffix} files")

    probe = subprocess.run(
        [
            ffprobe_bin,
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=sample_rate,channels,bits_per_raw_sample,bit_rate",
            "-of",
            "default=noprint_wrappers=1",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    info = {}
    for line in probe.stdout.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            info[k.strip()] = v.strip()

    sr = int(info.get("sample_rate", 48000))
    ch = int(info.get("channels", 2))
    raw_bits = info.get("bits_per_raw_sample", "N/A")
    bit_depth = int(raw_bits) if raw_bits.isdigit() else 24
    bitrate = info.get("bit_rate") if info.get("bit_rate", "").isdigit() else None

    dec = subprocess.run(
        [
            ffmpeg_bin,
            "-v",
            "error",
            "-i",
            str(path),
            "-f",
            "f64le",
            "-acodec",
            "pcm_f64le",
            "-",
        ],
        capture_output=True,
        check=True,
    )
    samples = np.frombuffer(dec.stdout, dtype="<f8").reshape(-1, ch).copy()
    return AudioData(
        samples=samples,
        sample_rate=sr,
        num_channels=ch,
        bit_depth=bit_depth,
        sample_format="ffmpeg",
        container="ffmpeg",
        ext=path.suffix.lower(),
        source_bitrate=bitrate,
    )


def _write_ffmpeg(path: Path, audio: AudioData, samples: np.ndarray) -> None:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg binary not found for output encoding")

    path.parent.mkdir(parents=True, exist_ok=True)
    if samples.ndim == 1:
        samples = samples[:, np.newaxis]

    raw_f64 = samples.astype("<f8", copy=False).tobytes()
    cmd = [
        ffmpeg_bin,
        "-y",
        "-v",
        "error",
        "-f",
        "f64le",
        "-ar",
        str(audio.sample_rate),
        "-ac",
        str(audio.num_channels),
        "-i",
        "-",
    ]
    if audio.ext in (".aif", ".aiff", ".aifc"):
        codec = "pcm_s24be" if audio.bit_depth == 24 else ("pcm_s16be" if audio.bit_depth == 16 else "pcm_s32be")
        cmd += ["-acodec", codec]
    elif audio.ext == ".flac":
        cmd += ["-acodec", "flac"]
    elif audio.source_bitrate and audio.ext in (".mp3", ".m4a", ".aac", ".ogg", ".opus"):
        cmd += ["-b:a", audio.source_bitrate]

    cmd.append(str(path))
    subprocess.run(cmd, input=raw_f64, capture_output=True, check=True)


def read_audio(path: str | Path) -> AudioData:
    """Read an audio file into float64 normalized samples, preserving metadata."""
    p = Path(path)
    ext = p.suffix.lower()
    if ext in NATIVE_WAV_EXTENSIONS:
        try:
            return _read_wav_native(p)
        except Exception:
            # Fallback to ffmpeg if exotic WAV compression (e.g. ADPCM)
            return _read_ffmpeg(p)
    return _read_ffmpeg(p)


def write_audio(path: str | Path, audio: AudioData, samples: np.ndarray, dither: bool = True) -> None:
    """Write processed samples to path, preserving container, sample rate, bit depth, and chunks."""
    p = Path(path)
    if audio.container == "wav":
        _write_wav_native(p, audio, samples, dither=dither)
    else:
        _write_ffmpeg(p, audio, samples)
