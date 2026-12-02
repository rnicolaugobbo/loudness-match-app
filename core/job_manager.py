"""Batch job manager with background ProcessPoolExecutor and live progress events."""

from __future__ import annotations

import csv
import io
import json
import os
import queue
import shutil
import threading
import time
import uuid
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional

from .database import JobDatabase
from .models import JobConfig, ScanSummary
from .scanner import scan_and_match
from .worker import process_pair_task


class JobManager:
    """Coordinates scanning, multi-core processing, cancellation, and SSE notifications."""

    def __init__(self, db: JobDatabase) -> None:
        self.db = db
        self._lock = threading.Lock()
        self._cancel_flags: Dict[str, threading.Event] = {}
        self._active_threads: Dict[str, threading.Thread] = {}
        self._progress_meta: Dict[str, Dict[str, Any]] = {}
        self._subscribers: List[queue.Queue] = []

    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=64)
        with self._lock:
            self._subscribers.append(q)
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self._lock:
            if q in self._subscribers:
                self._subscribers.remove(q)

    def _emit(self, event_type: str, data: Dict[str, Any]) -> None:
        payload = {"type": event_type, "data": data}
        with self._lock:
            dead = []
            for q in self._subscribers:
                try:
                    q.put_nowait(payload)
                except queue.Full:
                    dead.append(q)
            for q in dead:
                self._subscribers.remove(q)

    def scan_job(self, config: JobConfig) -> ScanSummary:
        """Scan source and deliverables folders and create a persisted job."""
        items, counts = scan_and_match(
            config.source_dir,
            config.deliverables_dir,
            config.output_dir,
        )
        job_id = uuid.uuid4().hex[:12]
        self.db.create_job(job_id, config, counts, items)
        summary = ScanSummary(
            job_id=job_id,
            total_source_files=counts["total_source_files"],
            total_deliverable_files=counts["total_deliverable_files"],
            matched_pairs=counts["matched_pairs"],
            unmatched_deliverables=counts["unmatched_deliverables"],
            unmatched_sources=counts["unmatched_sources"],
            duplicate_conflicts=counts["duplicate_conflicts"],
        )
        self._emit("job_scanned", self.get_job_snapshot(job_id) or {})
        return summary

    def start_job(self, job_id: str, config_override: Optional[JobConfig] = None, rerun: bool = False) -> None:
        """Start processing or analyzing pending items for job_id in a background thread."""
        with self._lock:
            existing = self._active_threads.get(job_id)
            if existing and existing.is_alive():
                raise RuntimeError(f"Job {job_id} is already running")

            job = self.db.get_job(job_id)
            if not job:
                raise KeyError(f"Job not found: {job_id}")

            if config_override is not None:
                self.db.update_job_config(job_id, config_override)
                cfg = config_override
            else:
                cfg = JobConfig(**job["config"])

            if rerun:
                self.db.reset_processed_items(job_id)

            cancel_event = threading.Event()
            self._cancel_flags[job_id] = cancel_event
            self._progress_meta[job_id] = {
                "started_at": time.time(),
                "files_per_sec": 0.0,
                "eta_seconds": None,
                "done": 0,
                "total": job["matched_pairs"],
            }

            t = threading.Thread(
                target=self._run_job_thread,
                args=(job_id, cfg, cancel_event),
                daemon=True,
            )
            self._active_threads[job_id] = t
            self.db.update_job_state(job_id, "running")
            t.start()

    def cancel_job(self, job_id: str) -> bool:
        with self._lock:
            ev = self._cancel_flags.get(job_id)
            if ev:
                ev.set()
                return True
            return False

    def _run_job_thread(self, job_id: str, cfg: JobConfig, cancel_event: threading.Event) -> None:
        try:
            pending = self.db.get_pending_items(job_id)
            total = len(pending)
            start_ts = time.time()

            if cfg.run_mode == "process":
                Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)
                if cfg.copy_unmatched:
                    for item in self.db.get_unmatched_deliverables(job_id):
                        if cancel_event.is_set():
                            break
                        src_p = Path(item["deliverable_path"])
                        dst_p = Path(item["output_path"])
                        dst_p.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(src_p, dst_p)

            workers = cfg.workers if cfg.workers > 0 else max(1, min(os.cpu_count() or 4, 16))
            done = 0
            buffer: List[Dict[str, Any]] = []
            batch_flush_size = 100
            last_emit = 0.0

            # Stream futures in bounded windows so 100k+ tasks don't spike RAM
            window_size = max(workers * 16, 128)
            idx = 0

            with ProcessPoolExecutor(max_workers=workers) as pool:
                while idx < total and not cancel_event.is_set():
                    chunk = pending[idx : idx + window_size]
                    idx += len(chunk)
                    futures = [
                        pool.submit(
                            process_pair_task,
                            {
                                "id": row["id"],
                                "source_path": row["source_path"],
                                "deliverable_path": row["deliverable_path"],
                                "output_path": row["output_path"],
                                "true_peak_ceiling_dbtp": cfg.true_peak_ceiling_dbtp,
                                "gate_mode": cfg.gate_mode,
                                "short_clip_policy": cfg.short_clip_policy,
                                "run_mode": cfg.run_mode,
                                "dither": cfg.dither,
                            },
                        )
                        for row in chunk
                    ]

                    for fut in as_completed(futures):
                        res = fut.result()
                        buffer.append(res)
                        done += 1

                        now = time.time()
                        if len(buffer) >= batch_flush_size or (now - last_emit >= 0.35):
                            self.db.apply_item_results_batch(job_id, buffer)
                            buffer.clear()
                            elapsed = max(0.001, now - start_ts)
                            fps = done / elapsed
                            eta = (total - done) / fps if fps > 0 else None
                            with self._lock:
                                self._progress_meta[job_id] = {
                                    "started_at": start_ts,
                                    "files_per_sec": round(fps, 1),
                                    "eta_seconds": round(eta, 1) if eta is not None else None,
                                    "done": done,
                                    "total": total,
                                }
                            self._emit("job_progress", self.get_job_snapshot(job_id) or {})
                            last_emit = now

                        if cancel_event.is_set():
                            for f in futures:
                                f.cancel()
                            break

            if buffer:
                self.db.apply_item_results_batch(job_id, buffer)
                buffer.clear()

            final_state = "cancelled" if cancel_event.is_set() else "completed"
            self.db.update_job_state(job_id, final_state)
            with self._lock:
                elapsed = max(0.001, time.time() - start_ts)
                self._progress_meta[job_id] = {
                    "started_at": start_ts,
                    "files_per_sec": round(done / elapsed, 1),
                    "eta_seconds": 0.0,
                    "done": done,
                    "total": total,
                }
            self._emit("job_finished", self.get_job_snapshot(job_id) or {})
        except Exception as exc:
            self.db.update_job_state(job_id, "failed", str(exc))
            self._emit("job_failed", {"job_id": job_id, "error": str(exc)})

    def get_job_snapshot(self, job_id: str) -> Optional[Dict[str, Any]]:
        job = self.db.get_job(job_id)
        if not job:
            return None
        breakdown = self.db.get_status_breakdown(job_id)
        with self._lock:
            meta = dict(self._progress_meta.get(job_id, {}))
        job["breakdown"] = breakdown
        job["progress"] = meta
        return job

    def export_report(self, job_id: str, fmt: str = "csv") -> tuple[str, str]:
        """Return (content, mime_type) for a full QC report."""
        rows = self.db.iter_all_items(job_id)
        if fmt == "json":
            return json.dumps(rows, indent=2), "application/json"

        output = io.StringIO()
        fields = [
            "filename",
            "rel_path",
            "status",
            "source_lufs",
            "deliverable_before_lufs",
            "deliverable_before_tp",
            "applied_gain_db",
            "output_lufs",
            "output_tp",
            "limiter_engaged",
            "max_gr_db",
            "source_duration_ms",
            "deliverable_duration_ms",
            "output_duration_ms",
            "sample_rate",
            "channels",
            "bit_depth",
            "is_short_clip",
            "duration_mismatch",
            "error_detail",
        ]
        writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
        return output.getvalue(), "text/csv"
