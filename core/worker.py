"""Parallel worker task executed across CPU cores via ProcessPoolExecutor."""

from __future__ import annotations

import traceback
from typing import Any, Dict

from dsp.audio_io import read_audio, write_audio
from dsp.bs1770 import measure_loudness
from dsp.limiter import match_loudness_and_limit
from dsp.true_peak import measure_true_peak_dbtp


def process_pair_task(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Measure source and deliverable, match loudness, and optionally write output."""
    item_id = payload["id"]
    source_path = payload["source_path"]
    deliverable_path = payload["deliverable_path"]
    output_path = payload["output_path"]
    ceiling_dbtp = float(payload["true_peak_ceiling_dbtp"])
    gate_mode = payload["gate_mode"]
    short_clip_policy = payload["short_clip_policy"]
    run_mode = payload["run_mode"]
    dither = bool(payload["dither"])

    try:
        src_audio = read_audio(source_path)
        src_res = measure_loudness(
            src_audio.samples,
            src_audio.sample_rate,
            gate_mode=gate_mode,
            short_clip_policy=short_clip_policy,
        )

        deliv_audio = read_audio(deliverable_path)
        deliv_dur_ms = (deliv_audio.samples.shape[0] / float(deliv_audio.sample_rate)) * 1000.0
        duration_mismatch = int(abs(src_res.duration_ms - deliv_dur_ms) > 1.0)

        if run_mode == "analyze":
            deliv_res = measure_loudness(
                deliv_audio.samples,
                deliv_audio.sample_rate,
                gate_mode=gate_mode,
                short_clip_policy=short_clip_policy,
            )
            deliv_tp = measure_true_peak_dbtp(deliv_audio.samples)
            if (
                src_res.integrated_lufs is not None
                and deliv_res.integrated_lufs is not None
                and not deliv_res.is_silent
            ):
                delta = src_res.integrated_lufs - deliv_res.integrated_lufs
                pred_tp = deliv_tp + delta
                would_limit = int(pred_tp > ceiling_dbtp)
                status = "analyzed_would_limit" if would_limit else "analyzed_ready"
                out_lufs = src_res.integrated_lufs
                out_tp = min(pred_tp, ceiling_dbtp) if would_limit else pred_tp
            else:
                delta = 0.0
                would_limit = 0
                status = "analyzed_silent_or_short"
                out_lufs = deliv_res.integrated_lufs
                out_tp = deliv_tp

            return {
                "item_id": item_id,
                "status": status,
                "source_lufs": src_res.integrated_lufs,
                "deliverable_before_lufs": deliv_res.integrated_lufs,
                "deliverable_before_tp": deliv_tp,
                "applied_gain_db": delta,
                "output_lufs": out_lufs,
                "output_tp": out_tp,
                "limiter_engaged": would_limit,
                "max_gr_db": max(0.0, (deliv_tp + delta) - ceiling_dbtp) if would_limit else 0.0,
                "source_duration_ms": src_res.duration_ms,
                "deliverable_duration_ms": deliv_dur_ms,
                "output_duration_ms": deliv_dur_ms,
                "sample_rate": deliv_audio.sample_rate,
                "channels": deliv_audio.num_channels,
                "bit_depth": deliv_audio.bit_depth,
                "is_short_clip": int(src_res.is_short_clip or deliv_res.is_short_clip),
                "duration_mismatch": duration_mismatch,
                "error_detail": None,
            }

        # Full processing mode
        match_res = match_loudness_and_limit(
            deliv_audio.samples,
            deliv_audio.sample_rate,
            target_lufs=src_res.integrated_lufs,
            ceiling_dbtp=ceiling_dbtp,
            gate_mode=gate_mode,
            short_clip_policy=short_clip_policy,
        )

        write_audio(output_path, deliv_audio, match_res.audio, dither=dither)

        out_dur_ms = (match_res.audio.shape[0] / float(deliv_audio.sample_rate)) * 1000.0
        return {
            "item_id": item_id,
            "status": match_res.status,
            "source_lufs": match_res.source_lufs,
            "deliverable_before_lufs": match_res.deliverable_before_lufs,
            "deliverable_before_tp": match_res.deliverable_before_tp_dbtp,
            "applied_gain_db": match_res.applied_gain_db,
            "output_lufs": match_res.output_lufs,
            "output_tp": match_res.output_tp_dbtp,
            "limiter_engaged": int(match_res.limiter_engaged),
            "max_gr_db": match_res.max_gain_reduction_db,
            "source_duration_ms": src_res.duration_ms,
            "deliverable_duration_ms": deliv_dur_ms,
            "output_duration_ms": out_dur_ms,
            "sample_rate": deliv_audio.sample_rate,
            "channels": deliv_audio.num_channels,
            "bit_depth": deliv_audio.bit_depth,
            "is_short_clip": int(src_res.is_short_clip or match_res.is_short_clip),
            "duration_mismatch": duration_mismatch,
            "error_detail": None,
        }
    except Exception as exc:
        return {
            "item_id": item_id,
            "status": "error",
            "source_lufs": None,
            "deliverable_before_lufs": None,
            "deliverable_before_tp": None,
            "applied_gain_db": None,
            "output_lufs": None,
            "output_tp": None,
            "limiter_engaged": 0,
            "max_gr_db": 0.0,
            "source_duration_ms": None,
            "deliverable_duration_ms": None,
            "output_duration_ms": None,
            "sample_rate": None,
            "channels": None,
            "bit_depth": None,
            "is_short_clip": 0,
            "duration_mismatch": 0,
            "error_detail": f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=2)}",
        }
