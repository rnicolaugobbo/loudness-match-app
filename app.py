#!/usr/bin/env python3
"""Loudness Match Studio — Main Entrypoint (UI Server & Headless Batch CLI)."""

from __future__ import annotations

import argparse
import os
import socket
import sys
import threading
import time
import webbrowser
from pathlib import Path

from core.database import JobDatabase
from core.job_manager import JobManager
from core.models import JobConfig
from server.app import create_app


def _find_open_port(preferred: int = 8765) -> int:
    for port in range(preferred, preferred + 50):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    return preferred


def _run_headless(args: argparse.Namespace) -> int:
    db_path = Path(__file__).resolve().parent / ".loudness_match_data" / "jobs.db"
    db = JobDatabase(db_path)
    manager = JobManager(db)

    cfg = JobConfig(
        source_dir=str(Path(args.source).expanduser().resolve()),
        deliverables_dir=str(Path(args.deliverables).expanduser().resolve()),
        output_dir=str(Path(args.output).expanduser().resolve()),
        true_peak_ceiling_dbtp=args.ceiling,
        gate_mode=args.gate_mode,
        short_clip_policy=args.short_clip,
        run_mode="analyze" if args.analyze_only else "process",
        dither=not args.no_dither,
        copy_unmatched=args.copy_unmatched,
        workers=args.workers,
    )
    print(f"Scanning source ({cfg.source_dir}) and deliverables ({cfg.deliverables_dir})...")
    summary = manager.scan_job(cfg)
    print(
        f"Job {summary.job_id}: {summary.matched_pairs} matched pairs | "
        f"{summary.unmatched_deliverables} unmatched deliverables | "
        f"{summary.unmatched_sources} unmatched sources | "
        f"{summary.duplicate_conflicts} duplicate conflicts"
    )
    if summary.matched_pairs == 0:
        print("No matched pairs found. Exiting.")
        return 1

    manager.start_job(summary.job_id)
    while True:
        snap = manager.get_job_snapshot(summary.job_id)
        if not snap:
            break
        state = snap["state"]
        done = snap["processed_count"]
        total = snap["matched_pairs"]
        fps = snap.get("progress", {}).get("files_per_sec", 0.0)
        print(f"\r[{state}] {done}/{total} ({fps} files/s)", end="", flush=True)
        if state in ("completed", "cancelled", "failed"):
            print()
            break
        time.sleep(0.4)

    if args.report:
        fmt = "json" if args.report.lower().endswith(".json") else "csv"
        content, _ = manager.export_report(summary.job_id, fmt=fmt)
        Path(args.report).write_text(content, encoding="utf-8")
        print(f"Report written to {args.report}")

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Loudness Match Studio (ITU-R BS.1770-4 / Insight 2)")
    parser.add_argument("--port", type=int, default=8765, help="Web UI server port")
    parser.add_argument("--no-browser", action="store_true", help="Do not automatically open browser")
    parser.add_argument("--headless", action="store_true", help="Run batch processing in CLI mode")
    parser.add_argument("--source", help="Source audio folder (headless mode)")
    parser.add_argument("--deliverables", help="Deliverables audio folder (headless mode)")
    parser.add_argument("--output", help="Output folder (headless mode)")
    parser.add_argument("--ceiling", type=float, default=-0.1, help="True Peak ceiling in dBTP (default: -0.1)")
    parser.add_argument("--gate-mode", choices=["program", "ungated"], default="program")
    parser.add_argument("--short-clip", choices=["ungated_fallback", "skip"], default="ungated_fallback")
    parser.add_argument("--analyze-only", action="store_true", help="Measure without writing files")
    parser.add_argument("--no-dither", action="store_true", help="Disable TPDF dither for integer PCM")
    parser.add_argument("--copy-unmatched", action="store_true", help="Copy unmatched deliverables untouched")
    parser.add_argument("--workers", type=int, default=0, help="Worker processes (0 = auto)")
    parser.add_argument("--report", help="Optional CSV/JSON QC report output path")

    args = parser.parse_args()

    if args.headless:
        if not args.source or not args.deliverables or not args.output:
            parser.error("--headless requires --source, --deliverables, and --output")
        return _run_headless(args)

    port = _find_open_port(args.port)
    app = create_app()
    url = f"http://127.0.0.1:{port}"
    print(f"Loudness Match Studio running at {url}")

    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()

    app.run(host="127.0.0.1", port=port, debug=False, threaded=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
