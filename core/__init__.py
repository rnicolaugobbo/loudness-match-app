"""Batch orchestration, file scanning, SQLite persistence, and parallel worker pool."""

from .database import JobDatabase
from .job_manager import JobManager
from .models import JobConfig, ScanSummary
from .scanner import scan_and_match

__all__ = [
    "JobConfig",
    "JobDatabase",
    "JobManager",
    "ScanSummary",
    "scan_and_match",
]
