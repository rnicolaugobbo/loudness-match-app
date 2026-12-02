"""Flask REST + SSE API server for Loudness Match Studio."""

from __future__ import annotations

import json
import os
import queue
from pathlib import Path
from typing import Any, Dict

from flask import Flask, Response, jsonify, request, send_from_directory, stream_with_context

from core.database import JobDatabase
from core.job_manager import JobManager
from core.models import JobConfig
from dsp.audio_io import read_audio
from dsp.bs1770 import measure_loudness
from dsp.true_peak import measure_sample_peak_dbfs, measure_true_peak_dbtp

from .folder_dialog import pick_folder_dialog


def create_app(db_path: str | Path | None = None, ui_dir: str | Path | None = None) -> Flask:
    root_dir = Path(__file__).resolve().parent.parent
    resolved_ui = Path(ui_dir) if ui_dir else root_dir / "ui"
    resolved_db = Path(db_path) if db_path else root_dir / ".loudness_match_data" / "jobs.db"

    app = Flask(__name__, static_folder=str(resolved_ui), static_url_path="")
    db = JobDatabase(resolved_db)
    manager = JobManager(db)
    app.config["JOB_DB"] = db
    app.config["JOB_MANAGER"] = manager

    @app.get("/")
    def index():
        return send_from_directory(resolved_ui, "index.html")

    @app.get("/api/health")
    def health():
        return jsonify(
            {
                "status": "ok",
                "cpu_count": os.cpu_count() or 4,
                "platform": os.uname().sysname if hasattr(os, "uname") else "unknown",
            }
        )

    @app.post("/api/browse-folder")
    def browse_folder():
        body = request.get_json(silent=True) or {}
        role = body.get("role", "folder")
        prompt_map = {
            "source": "Select Source Audio Folder (Client Reference Files)",
            "deliverables": "Select Deliverables Folder (Localized PT-BR Files)",
            "output": "Select Output Folder (Processed Deliverables)",
        }
        prompt = prompt_map.get(role, "Select Folder")
        initial_dir = body.get("initial_dir")
        chosen = pick_folder_dialog(prompt=prompt, initial_dir=initial_dir)
        return jsonify({"path": chosen, "cancelled": chosen is None})

    @app.post("/api/validate-folders")
    def validate_folders():
        body = request.get_json(silent=True) or {}
        source_dir = (body.get("source_dir") or "").strip()
        deliverables_dir = (body.get("deliverables_dir") or "").strip()
        output_dir = (body.get("output_dir") or "").strip()

        def _check(p: str, must_exist: bool) -> Dict[str, Any]:
            if not p:
                return {"valid": False, "reason": "Path is empty"}
            path_obj = Path(p).expanduser()
            if must_exist and not path_obj.is_dir():
                return {"valid": False, "reason": "Directory does not exist"}
            return {"valid": True, "resolved": str(path_obj.resolve())}

        src_chk = _check(source_dir, True)
        deliv_chk = _check(deliverables_dir, True)
        out_chk = _check(output_dir, False)

        warnings = []
        if deliv_chk["valid"] and out_chk["valid"] and deliv_chk["resolved"] == out_chk["resolved"]:
            warnings.append("Output folder matches Deliverables folder (files would be overwritten in-place).")
        if src_chk["valid"] and out_chk["valid"] and src_chk["resolved"] == out_chk["resolved"]:
            warnings.append("Output folder cannot be the same as Source folder.")

        return jsonify(
            {
                "source": src_chk,
                "deliverables": deliv_chk,
                "output": out_chk,
                "warnings": warnings,
            }
        )

    @app.get("/api/jobs")
    def list_jobs():
        return jsonify({"jobs": db.list_jobs(limit=25)})

    @app.post("/api/jobs/scan")
    def scan_job():
        body = request.get_json(silent=True) or {}
        source_dir = (body.get("source_dir") or "").strip()
        deliverables_dir = (body.get("deliverables_dir") or "").strip()
        output_dir = (body.get("output_dir") or "").strip()

        if not source_dir or not deliverables_dir or not output_dir:
            return jsonify({"error": "source_dir, deliverables_dir, and output_dir are required"}), 400

        src_p = Path(source_dir).expanduser().resolve()
        deliv_p = Path(deliverables_dir).expanduser().resolve()
        out_p = Path(output_dir).expanduser().resolve()

        if not src_p.is_dir():
            return jsonify({"error": f"Source folder not found: {source_dir}"}), 400
        if not deliv_p.is_dir():
            return jsonify({"error": f"Deliverables folder not found: {deliverables_dir}"}), 400
        if src_p == out_p:
            return jsonify({"error": "Output folder must be different from Source folder"}), 400

        cfg = JobConfig(
            source_dir=str(src_p),
            deliverables_dir=str(deliv_p),
            output_dir=str(out_p),
            true_peak_ceiling_dbtp=float(body.get("true_peak_ceiling_dbtp", -0.1)),
            gate_mode=str(body.get("gate_mode", "program")),
            short_clip_policy=str(body.get("short_clip_policy", "ungated_fallback")),
            run_mode=str(body.get("run_mode", "process")),
            dither=bool(body.get("dither", True)),
            copy_unmatched=bool(body.get("copy_unmatched", False)),
            workers=int(body.get("workers", 0)),
        )
        summary = manager.scan_job(cfg)
        snapshot = manager.get_job_snapshot(summary.job_id)
        return jsonify(snapshot)

    @app.get("/api/jobs/<job_id>")
    def get_job(job_id: str):
        snapshot = manager.get_job_snapshot(job_id)
        if not snapshot:
            return jsonify({"error": "Job not found"}), 404
        return jsonify(snapshot)

    @app.post("/api/jobs/<job_id>/start")
    def start_job(job_id: str):
        job = db.get_job(job_id)
        if not job:
            return jsonify({"error": "Job not found"}), 404

        body = request.get_json(silent=True) or {}
        existing_cfg = dict(job["config"])
        for key in (
            "true_peak_ceiling_dbtp",
            "gate_mode",
            "short_clip_policy",
            "run_mode",
            "dither",
            "copy_unmatched",
            "workers",
        ):
            if key in body:
                existing_cfg[key] = body[key]

        cfg = JobConfig(**existing_cfg)
        rerun = bool(body.get("rerun", False))
        try:
            manager.start_job(job_id, config_override=cfg, rerun=rerun)
        except RuntimeError as exc:
            return jsonify({"error": str(exc)}), 409
        return jsonify({"started": True, "job_id": job_id, "run_mode": cfg.run_mode})

    @app.post("/api/jobs/<job_id>/cancel")
    def cancel_job(job_id: str):
        ok = manager.cancel_job(job_id)
        return jsonify({"cancelling": ok, "job_id": job_id})

    @app.get("/api/jobs/<job_id>/items")
    def get_job_items(job_id: str):
        page = max(1, int(request.args.get("page", 1)))
        page_size = min(500, max(10, int(request.args.get("page_size", 100))))
        status_filter = request.args.get("filter", "all")
        search = request.args.get("search", "").strip()
        rows, total = db.query_items(
            job_id,
            page=page,
            page_size=page_size,
            status_filter=status_filter,
            search=search,
        )
        return jsonify(
            {
                "items": rows,
                "total": total,
                "page": page,
                "page_size": page_size,
            }
        )

    @app.get("/api/jobs/<job_id>/export")
    def export_job(job_id: str):
        fmt = request.args.get("format", "csv").lower()
        if fmt not in ("csv", "json"):
            fmt = "csv"
        content, mime = manager.export_report(job_id, fmt=fmt)
        return Response(
            content,
            mimetype=mime,
            headers={
                "Content-Disposition": f'attachment; filename="loudness_qc_{job_id}.{fmt}"'
            },
        )

    @app.post("/api/analyze-single")
    def analyze_single():
        body = request.get_json(silent=True) or {}
        file_path = (body.get("path") or "").strip()
        if not file_path or not Path(file_path).is_file():
            return jsonify({"error": "File not found"}), 400
        gate_mode = body.get("gate_mode", "program")
        audio = read_audio(file_path)
        loud = measure_loudness(audio.samples, audio.sample_rate, gate_mode=gate_mode)
        tp = measure_true_peak_dbtp(audio.samples)
        sp = measure_sample_peak_dbfs(audio.samples)
        return jsonify(
            {
                "path": file_path,
                "integrated_lufs": loud.integrated_lufs,
                "ungated_lufs": loud.ungated_lufs,
                "true_peak_dbtp": tp,
                "sample_peak_dbfs": sp,
                "duration_ms": loud.duration_ms,
                "sample_rate": audio.sample_rate,
                "channels": audio.num_channels,
                "bit_depth": audio.bit_depth,
                "is_short_clip": loud.is_short_clip,
                "gate_mode_used": loud.gate_mode_used,
            }
        )

    @app.get("/api/events")
    def events():
        q = manager.subscribe()

        def generate():
            try:
                yield "event: connected\ndata: {}\n\n"
                while True:
                    try:
                        msg = q.get(timeout=15)
                        yield f"event: {msg['type']}\ndata: {json.dumps(msg['data'])}\n\n"
                    except queue.Empty:
                        yield ": keepalive\n\n"
            finally:
                manager.unsubscribe(q)

        return Response(
            stream_with_context(generate()),
            mimetype="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return app
