"""End-to-end tests for folder scanning, JobManager, SQLite persistence, and Flask API."""

from pathlib import Path

import numpy as np

from dsp.audio_io import AudioData, read_audio, write_audio
from dsp.bs1770 import measure_loudness
from dsp.true_peak import measure_true_peak_dbtp
from server.app import create_app


def _write_tone(path: Path, amp: float, duration_s: float = 0.5, sr: int = 48000, ch: int = 1):
    n = int(round(sr * duration_s))
    t = np.arange(n, dtype=np.float64) / sr
    sig = (amp * np.sin(2.0 * np.pi * 1000.0 * t))[:, None]
    if ch > 1:
        sig = np.tile(sig, (1, ch))
    meta = AudioData(
        samples=sig,
        sample_rate=sr,
        num_channels=ch,
        bit_depth=24,
        sample_format="pcm_int",
        container="wav",
        ext=".wav",
    )
    write_audio(path, meta, sig, dither=False)


def test_end_to_end_api_scan_process_and_export(tmp_path: Path):
    src_dir = tmp_path / "source"
    deliv_dir = tmp_path / "deliverables"
    out_dir = tmp_path / "output"

    # Pair 1: nested folder, 500ms, source ~ -23 LUFS, deliverable quieter
    _write_tone(src_dir / "ch01" / "vo_001.wav", amp=0.10, duration_s=0.5, ch=1)
    _write_tone(deliv_dir / "ch01" / "vo_001.wav", amp=0.03, duration_s=0.5, ch=1)

    # Pair 2: matched by filename across different subfolders
    _write_tone(src_dir / "raw_en" / "vo_002.wav", amp=0.12, duration_s=0.6, ch=2)
    _write_tone(deliv_dir / "ptbr" / "vo_002.wav", amp=0.25, duration_s=0.6, ch=2)

    # Unmatched deliverable & unmatched source
    _write_tone(deliv_dir / "ptbr" / "extra_deliv.wav", amp=0.10, duration_s=0.5, ch=1)
    _write_tone(src_dir / "missing_line.wav", amp=0.10, duration_s=0.5, ch=1)

    app = create_app(db_path=tmp_path / "jobs.db")
    client = app.test_client()

    assert client.get("/api/health").status_code == 200

    scan_res = client.post(
        "/api/jobs/scan",
        json={
            "source_dir": str(src_dir),
            "deliverables_dir": str(deliv_dir),
            "output_dir": str(out_dir),
            "true_peak_ceiling_dbtp": -0.1,
            "workers": 2,
        },
    )
    assert scan_res.status_code == 200
    snap = scan_res.get_json()
    job_id = snap["job_id"]
    assert snap["matched_pairs"] == 2
    assert snap["unmatched_deliverables"] == 1
    assert snap["unmatched_sources"] == 1

    start_res = client.post(f"/api/jobs/{job_id}/start", json={"run_mode": "process"})
    assert start_res.status_code == 200

    # Wait for background job completion
    import time
    for _ in range(100):
        cur = client.get(f"/api/jobs/{job_id}").get_json()
        if cur["state"] == "completed":
            break
        time.sleep(0.05)
    assert cur["state"] == "completed"
    assert cur["processed_count"] == 2

    # Verify written output files match source LUFS and exact length
    out1 = read_audio(out_dir / "ch01" / "vo_001.wav")
    src1 = read_audio(src_dir / "ch01" / "vo_001.wav")
    assert out1.samples.shape == src1.samples.shape
    l_src1 = measure_loudness(src1.samples, src1.sample_rate).integrated_lufs
    l_out1 = measure_loudness(out1.samples, out1.sample_rate).integrated_lufs
    assert abs(l_src1 - l_out1) < 0.05
    assert measure_true_peak_dbtp(out1.samples) <= -0.1

    out2 = read_audio(out_dir / "ptbr" / "vo_002.wav")
    src2 = read_audio(src_dir / "raw_en" / "vo_002.wav")
    assert out2.samples.shape == src2.samples.shape
    l_src2 = measure_loudness(src2.samples, src2.sample_rate).integrated_lufs
    l_out2 = measure_loudness(out2.samples, out2.sample_rate).integrated_lufs
    assert abs(l_src2 - l_out2) < 0.05
    assert measure_true_peak_dbtp(out2.samples) <= -0.1

    # Verify paginated items & CSV export
    items_res = client.get(f"/api/jobs/{job_id}/items?page=1&page_size=50").get_json()
    assert items_res["total"] == 4
    csv_res = client.get(f"/api/jobs/{job_id}/export?format=csv")
    assert csv_res.status_code == 200
    assert "vo_001.wav" in csv_res.get_data(as_text=True)

    # Verify single file analyzer endpoint
    single_res = client.post("/api/analyze-single", json={"path": str(out_dir / "ch01" / "vo_001.wav")})
    assert single_res.status_code == 200
    assert abs(single_res.get_json()["integrated_lufs"] - l_src1) < 0.05
