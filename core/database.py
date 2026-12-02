"""SQLite WAL persistence layer for handling 100,000+ file jobs cleanly."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .models import JobConfig, MatchedItem

_SCHEMA = """
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA temp_store = MEMORY;

CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    state TEXT NOT NULL,
    config_json TEXT NOT NULL,
    total_source_files INTEGER NOT NULL DEFAULT 0,
    total_deliverable_files INTEGER NOT NULL DEFAULT 0,
    matched_pairs INTEGER NOT NULL DEFAULT 0,
    unmatched_deliverables INTEGER NOT NULL DEFAULT 0,
    unmatched_sources INTEGER NOT NULL DEFAULT 0,
    duplicate_conflicts INTEGER NOT NULL DEFAULT 0,
    processed_count INTEGER NOT NULL DEFAULT 0,
    error_message TEXT
);

CREATE TABLE IF NOT EXISTS items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL,
    filename TEXT NOT NULL,
    rel_path TEXT NOT NULL,
    source_path TEXT,
    deliverable_path TEXT,
    output_path TEXT,
    status TEXT NOT NULL,
    source_lufs REAL,
    deliverable_before_lufs REAL,
    deliverable_before_tp REAL,
    applied_gain_db REAL,
    output_lufs REAL,
    output_tp REAL,
    limiter_engaged INTEGER NOT NULL DEFAULT 0,
    max_gr_db REAL DEFAULT 0.0,
    source_duration_ms REAL,
    deliverable_duration_ms REAL,
    output_duration_ms REAL,
    sample_rate INTEGER,
    channels INTEGER,
    bit_depth INTEGER,
    is_short_clip INTEGER NOT NULL DEFAULT 0,
    duration_mismatch INTEGER NOT NULL DEFAULT 0,
    error_detail TEXT
);

CREATE INDEX IF NOT EXISTS idx_items_job_status ON items (job_id, status);
CREATE INDEX IF NOT EXISTS idx_items_job_filename ON items (job_id, filename);
"""


class JobDatabase:
    """Thread-safe SQLite repository for jobs and per-file QC results."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.executescript(_SCHEMA)
            self._conn.commit()

    def create_job(
        self,
        job_id: str,
        config: JobConfig,
        counts: Dict[str, int],
        items: List[MatchedItem],
    ) -> None:
        now = time.time()
        cfg_json = json.dumps(config.__dict__)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO jobs (
                    job_id, created_at, updated_at, state, config_json,
                    total_source_files, total_deliverable_files, matched_pairs,
                    unmatched_deliverables, unmatched_sources, duplicate_conflicts
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    now,
                    now,
                    "scanned",
                    cfg_json,
                    counts["total_source_files"],
                    counts["total_deliverable_files"],
                    counts["matched_pairs"],
                    counts["unmatched_deliverables"],
                    counts["unmatched_sources"],
                    counts["duplicate_conflicts"],
                ),
            )
            self._conn.executemany(
                """
                INSERT INTO items (
                    job_id, filename, rel_path, source_path, deliverable_path, output_path, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        job_id,
                        item.filename,
                        item.rel_path,
                        item.source_path,
                        item.deliverable_path,
                        item.output_path,
                        item.status,
                    )
                    for item in items
                ],
            )
            self._conn.commit()

    def update_job_state(self, job_id: str, state: str, error_message: Optional[str] = None) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE jobs SET state = ?, updated_at = ?, error_message = ? WHERE job_id = ?",
                (state, time.time(), error_message, job_id),
            )
            self._conn.commit()

    def update_job_config(self, job_id: str, config: JobConfig) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE jobs SET config_json = ?, updated_at = ? WHERE job_id = ?",
                (json.dumps(config.__dict__), time.time(), job_id),
            )
            self._conn.commit()

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if not row:
                return None
            d = dict(row)
            d["config"] = json.loads(d.pop("config_json"))
            return d

    def list_jobs(self, limit: int = 20) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
            out = []
            for row in rows:
                d = dict(row)
                d["config"] = json.loads(d.pop("config_json"))
                out.append(d)
            return out

    def get_pending_items(self, job_id: str) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, filename, rel_path, source_path, deliverable_path, output_path
                FROM items
                WHERE job_id = ? AND status = 'pending'
                ORDER BY id ASC
                """,
                (job_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_unmatched_deliverables(self, job_id: str) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, deliverable_path, output_path
                FROM items
                WHERE job_id = ? AND status = 'unmatched_deliverable'
                """,
                (job_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def reset_processed_items(self, job_id: str) -> None:
        """Reset previously analyzed/processed paired items back to pending for re-run."""
        with self._lock:
            self._conn.execute(
                """
                UPDATE items SET
                    status = 'pending',
                    source_lufs = NULL,
                    deliverable_before_lufs = NULL,
                    deliverable_before_tp = NULL,
                    applied_gain_db = NULL,
                    output_lufs = NULL,
                    output_tp = NULL,
                    limiter_engaged = 0,
                    max_gr_db = 0.0,
                    source_duration_ms = NULL,
                    deliverable_duration_ms = NULL,
                    output_duration_ms = NULL,
                    sample_rate = NULL,
                    channels = NULL,
                    bit_depth = NULL,
                    is_short_clip = 0,
                    duration_mismatch = 0,
                    error_detail = NULL
                WHERE job_id = ? AND status NOT IN ('unmatched_deliverable', 'unmatched_source', 'duplicate_ambiguous')
                """,
                (job_id,),
            )
            self._conn.execute(
                "UPDATE jobs SET processed_count = 0, updated_at = ? WHERE job_id = ?",
                (time.time(), job_id),
            )
            self._conn.commit()

    def apply_item_results_batch(self, job_id: str, results: List[Dict[str, Any]]) -> None:
        if not results:
            return
        with self._lock:
            self._conn.executemany(
                """
                UPDATE items SET
                    status = :status,
                    source_lufs = :source_lufs,
                    deliverable_before_lufs = :deliverable_before_lufs,
                    deliverable_before_tp = :deliverable_before_tp,
                    applied_gain_db = :applied_gain_db,
                    output_lufs = :output_lufs,
                    output_tp = :output_tp,
                    limiter_engaged = :limiter_engaged,
                    max_gr_db = :max_gr_db,
                    source_duration_ms = :source_duration_ms,
                    deliverable_duration_ms = :deliverable_duration_ms,
                    output_duration_ms = :output_duration_ms,
                    sample_rate = :sample_rate,
                    channels = :channels,
                    bit_depth = :bit_depth,
                    is_short_clip = :is_short_clip,
                    duration_mismatch = :duration_mismatch,
                    error_detail = :error_detail
                WHERE id = :item_id
                """,
                results,
            )
            self._conn.execute(
                """
                UPDATE jobs SET
                    processed_count = (
                        SELECT COUNT(*) FROM items
                        WHERE job_id = ? AND status NOT IN ('pending', 'unmatched_deliverable', 'unmatched_source', 'duplicate_ambiguous')
                    ),
                    updated_at = ?
                WHERE job_id = ?
                """,
                (job_id, time.time(), job_id),
            )
            self._conn.commit()

    def get_status_breakdown(self, job_id: str) -> Dict[str, int]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT status, COUNT(*) as cnt FROM items WHERE job_id = ? GROUP BY status",
                (job_id,),
            ).fetchall()
            breakdown = {r["status"]: r["cnt"] for r in rows}
            short_row = self._conn.execute(
                "SELECT COUNT(*) as cnt FROM items WHERE job_id = ? AND is_short_clip = 1",
                (job_id,),
            ).fetchone()
            mismatch_row = self._conn.execute(
                "SELECT COUNT(*) as cnt FROM items WHERE job_id = ? AND duration_mismatch = 1",
                (job_id,),
            ).fetchone()
            breakdown["short_clips"] = short_row["cnt"] if short_row else 0
            breakdown["duration_mismatches"] = mismatch_row["cnt"] if mismatch_row else 0
            return breakdown

    def query_items(
        self,
        job_id: str,
        page: int = 1,
        page_size: int = 100,
        status_filter: str = "all",
        search: str = "",
    ) -> Tuple[List[Dict[str, Any]], int]:
        where = ["job_id = ?"]
        params: List[Any] = [job_id]

        if status_filter == "short_clip":
            where.append("is_short_clip = 1")
        elif status_filter == "duration_mismatch":
            where.append("duration_mismatch = 1")
        elif status_filter == "unmatched":
            where.append("status IN ('unmatched_deliverable', 'unmatched_source', 'duplicate_ambiguous')")
        elif status_filter and status_filter != "all":
            where.append("status = ?")
            params.append(status_filter)

        if search:
            where.append("(filename LIKE ? OR rel_path LIKE ?)")
            like = f"%{search}%"
            params.extend([like, like])

        where_sql = " AND ".join(where)
        offset = max(0, (page - 1) * page_size)

        with self._lock:
            total_row = self._conn.execute(
                f"SELECT COUNT(*) as cnt FROM items WHERE {where_sql}", params
            ).fetchone()
            total = int(total_row["cnt"]) if total_row else 0
            rows = self._conn.execute(
                f"SELECT * FROM items WHERE {where_sql} ORDER BY id ASC LIMIT ? OFFSET ?",
                (*params, page_size, offset),
            ).fetchall()
            return [dict(r) for r in rows], total

    def iter_all_items(self, job_id: str):
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM items WHERE job_id = ? ORDER BY id ASC", (job_id,)
            ).fetchall()
            return [dict(r) for r in rows]
