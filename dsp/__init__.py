"""DSP module for ITU-R BS.1770-4 / EBU R128 loudness, True Peak, limiting, and audio I/O."""

from .audio_io import AudioData, read_audio, write_audio, is_supported_audio
from .bs1770 import LoudnessResult, measure_loudness
from .limiter import MatchProcessResult, match_loudness_and_limit
from .true_peak import compute_true_peak_envelope, measure_true_peak_dbtp

__all__ = [
    "AudioData",
    "LoudnessResult",
    "MatchProcessResult",
    "compute_true_peak_envelope",
    "is_supported_audio",
    "match_loudness_and_limit",
    "measure_loudness",
    "measure_true_peak_dbtp",
    "read_audio",
    "write_audio",
]
