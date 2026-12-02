# Loudness Match Studio

ITU-R BS.1770-4 / EBU R128 batch dialogue loudness matching & `-0.1 dBTP` True Peak limiting tool built for videogame localization and Pro Tools / iZotope Insight 2 workflows.

## Architecture (Division of Concerns)

- `dsp/` — **Python + Apple Accelerate (`vDSP`) + NumPy** audio engine:
  - `bs1770.py`: ITU-R BS.1770-4 / EBU R128 K-weighting, channel weights (Mono, Stereo, 5.1, 7.1), Program gating (`-70 LKFS` / `-10 LU`), Ungated mode, and `< 400 ms` short-clip fallback.
  - `true_peak.py`: ITU-R BS.1770-4 Annex 2 4x oversampled 48-tap polyphase FIR True Peak measurement.
  - `limiter.py`: Zero-latency-shift lookahead smooth-release True Peak limiter with iterative LUFS convergence.
  - `audio_io.py`: High-speed native WAV/RIFF I/O preserving exact sample count, sample rate, bit depth, and BWF `bext`/`iXML` metadata chunks (with FFmpeg fallback for compressed formats).
- `core/` — **Batch Orchestration & SQLite WAL Persistence** (`scanner.py`, `database.py`, `worker.py`, `job_manager.py`):
  - Designed for **100,000+ files per project** via `os.scandir`, `ProcessPoolExecutor`, and paginated SQLite queries.
- `server/` — **Flask REST + SSE API & macOS Finder Integration** (`app.py`, `folder_dialog.py`).
- `ui/` — **Modular Studio Web UI** (`index.html`, `css/styles.css`, `js/`).
- `bin/loudness-match` — **Shell Launcher** for both Web UI and headless batch automation.

## Quick Start

Launch the Studio Web UI:
```bash
./bin/loudness-match
```

Or run headless batch processing:
```bash
./bin/loudness-match --headless \
  --source "/path/to/source" \
  --deliverables "/path/to/deliverables" \
  --output "/path/to/output" \
  --ceiling -0.1 \
  --report qc_report.csv
```
