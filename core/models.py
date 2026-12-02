"""Domain models for loudness matching jobs and file records."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

RunMode = Literal["process", "analyze"]


@dataclass
class JobConfig:
    """Configuration for scanning and processing a batch of audio files."""

    source_dir: str
    deliverables_dir: str
    output_dir: str
    true_peak_ceiling_dbtp: float = -0.1
    gate_mode: str = "program"  # 'program' | 'ungated'
    short_clip_policy: str = "ungated_fallback"  # 'ungated_fallback' | 'skip'
    run_mode: RunMode = "process"  # 'process' | 'analyze'
    dither: bool = True
    copy_unmatched: bool = False
    workers: int = 0  # 0 = auto (cpu_count)


@dataclass(frozen=True)
class ScannedFile:
    """Lightweight metadata for a discovered audio file."""

    abs_path: str
    rel_path: str
    filename: str
    size_bytes: int


@dataclass(frozen=True)
class MatchedItem:
    """Pair or diagnostic entry stored in SQLite for a scanned item."""

    filename: str
    rel_path: str
    source_path: Optional[str]
    deliverable_path: Optional[str]
    output_path: Optional[str]
    status: str  # 'pending' | 'unmatched_deliverable' | 'unmatched_source' | 'duplicate_ambiguous'


@dataclass(frozen=True)
class ScanSummary:
    """Summary returned immediately after scanning Source and Deliverables trees."""

    job_id: str
    total_source_files: int
    total_deliverable_files: int
    matched_pairs: int
    unmatched_deliverables: int
    unmatched_sources: int
    duplicate_conflicts: int
