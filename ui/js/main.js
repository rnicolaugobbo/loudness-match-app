/** Main studio application controller */

import { api } from "./api.js";
import { initFolderPanel } from "./components/folderPanel.js";
import { initQcTable } from "./components/qcTable.js";

const appState = {
  currentJobId: null,
  lastJobSnapshot: null,
};

const els = {
  connPill: document.getElementById("connection-pill"),
  btnScan: document.getElementById("btn-scan"),
  btnAnalyze: document.getElementById("btn-analyze"),
  btnProcess: document.getElementById("btn-process"),
  btnCancel: document.getElementById("btn-cancel"),
  btnExportCsv: document.getElementById("btn-export-csv"),
  btnExportJson: document.getElementById("btn-export-json"),
  telemetrySection: document.getElementById("telemetry-section"),
  jobBadge: document.getElementById("job-badge"),
  throughputReadout: document.getElementById("throughput-readout"),
  progressFill: document.getElementById("progress-fill"),
  progressText: document.getElementById("progress-text"),
  etaText: document.getElementById("eta-text"),
  kpiMatched: document.getElementById("kpi-matched"),
  kpiGain: document.getElementById("kpi-gain"),
  kpiLimited: document.getElementById("kpi-limited"),
  kpiShort: document.getElementById("kpi-short"),
  kpiDuration: document.getElementById("kpi-duration"),
  kpiUnmatched: document.getElementById("kpi-unmatched"),
  kpiErrors: document.getElementById("kpi-errors"),
  // Single file dialog
  btnSingleCheck: document.getElementById("btn-single-check"),
  dialogMeter: document.getElementById("dialog-meter"),
  singleFilePath: document.getElementById("single-file-path"),
  btnRunSingle: document.getElementById("btn-run-single"),
  singleMeterOutput: document.getElementById("single-meter-output"),
};

function readSettings() {
  return {
    true_peak_ceiling_dbtp: parseFloat(document.getElementById("cfg-ceiling").value || "-0.1"),
    gate_mode: document.getElementById("cfg-gate-mode").value,
    short_clip_policy: document.getElementById("cfg-short-clip").value,
    workers: parseInt(document.getElementById("cfg-workers").value || "0", 10),
    dither: document.getElementById("cfg-dither").checked,
    copy_unmatched: document.getElementById("cfg-copy-unmatched").checked,
  };
}

function renderTelemetry(snap) {
  if (!snap) return;
  appState.lastJobSnapshot = snap;
  els.telemetrySection.classList.remove("hidden");

  const state = (snap.state || "idle").toUpperCase();
  els.jobBadge.textContent = state;

  const total = snap.matched_pairs || 0;
  const done = snap.processed_count || 0;
  const pct = total > 0 ? Math.min(100, Math.round((done / total) * 1000) / 10) : 0;

  els.progressFill.style.width = `${pct}%`;
  els.progressText.textContent = `${done.toLocaleString()} / ${total.toLocaleString()} matched files (${pct}%)`;

  const prog = snap.progress || {};
  if (prog.files_per_sec) {
    els.throughputReadout.textContent = `${prog.files_per_sec} files/s`;
  } else {
    els.throughputReadout.textContent = "";
  }
  if (prog.eta_seconds !== undefined && prog.eta_seconds !== null && snap.state === "running") {
    els.etaText.textContent = `ETA ${prog.eta_seconds}s`;
  } else {
    els.etaText.textContent = "";
  }

  const b = snap.breakdown || {};
  const gainCount = (b.matched_gain || 0) + (b.analyzed_ready || 0);
  const limitedCount = (b.matched_limited || 0) + (b.analyzed_would_limit || 0);
  const unmatchedCount =
    (snap.unmatched_deliverables || 0) +
    (snap.unmatched_sources || 0) +
    (snap.duplicate_conflicts || 0);

  els.kpiMatched.textContent = total.toLocaleString();
  els.kpiGain.textContent = gainCount.toLocaleString();
  els.kpiLimited.textContent = limitedCount.toLocaleString();
  els.kpiShort.textContent = (b.short_clips || 0).toLocaleString();
  els.kpiDuration.textContent = (b.duration_mismatches || 0).toLocaleString();
  els.kpiUnmatched.textContent = unmatchedCount.toLocaleString();
  els.kpiErrors.textContent = (b.error || 0).toLocaleString();

  const isRunning = snap.state === "running";
  els.btnScan.disabled = isRunning;
  els.btnAnalyze.disabled = isRunning || total === 0;
  els.btnProcess.disabled = isRunning || total === 0;
  els.btnCancel.classList.toggle("hidden", !isRunning);
  els.btnExportCsv.disabled = !appState.currentJobId;
  els.btnExportJson.disabled = !appState.currentJobId;
}

const folderPanel = initFolderPanel();
const qcTable = initQcTable();

async function handleScan() {
  const folders = folderPanel.getFolders();
  if (!folders.source_dir || !folders.deliverables_dir || !folders.output_dir) {
    alert("Please select Source, Deliverables, and Output folders first.");
    return;
  }
  els.btnScan.disabled = true;
  els.btnScan.textContent = "Scanning…";
  try {
    const snap = await api.scanJob({ ...folders, ...readSettings() });
    appState.currentJobId = snap.job_id;
    renderTelemetry(snap);
    qcTable.setJob(snap.job_id);
  } catch (err) {
    alert(`Scan failed: ${err.message}`);
  } finally {
    els.btnScan.disabled = false;
    els.btnScan.textContent = "1. Scan & Match Folders";
  }
}

async function handleStart(runMode) {
  if (!appState.currentJobId) return;
  const rerun =
    appState.lastJobSnapshot &&
    ["completed", "cancelled"].includes(appState.lastJobSnapshot.state);
  try {
    await api.startJob(appState.currentJobId, {
      ...readSettings(),
      run_mode: runMode,
      rerun,
    });
    const snap = await api.getJob(appState.currentJobId);
    renderTelemetry(snap);
  } catch (err) {
    alert(`Could not start batch: ${err.message}`);
  }
}

els.btnScan.addEventListener("click", handleScan);
els.btnAnalyze.addEventListener("click", () => handleStart("analyze"));
els.btnProcess.addEventListener("click", () => handleStart("process"));
els.btnCancel.addEventListener("click", async () => {
  if (appState.currentJobId) {
    await api.cancelJob(appState.currentJobId);
  }
});

els.btnExportCsv.addEventListener("click", () => {
  if (appState.currentJobId) {
    window.location.href = `/api/jobs/${encodeURIComponent(appState.currentJobId)}/export?format=csv`;
  }
});

els.btnExportJson.addEventListener("click", () => {
  if (appState.currentJobId) {
    window.location.href = `/api/jobs/${encodeURIComponent(appState.currentJobId)}/export?format=json`;
  }
});

// Single-file Insight 2 Parity Meter Modal
els.btnSingleCheck.addEventListener("click", () => els.dialogMeter.showModal());
els.btnRunSingle.addEventListener("click", async () => {
  const path = els.singleFilePath.value.trim();
  if (!path) return;
  els.singleMeterOutput.textContent = "Measuring…";
  try {
    const res = await api.analyzeSingle(path, document.getElementById("cfg-gate-mode").value);
    els.singleMeterOutput.textContent = JSON.stringify(res, null, 2);
  } catch (err) {
    els.singleMeterOutput.textContent = `Error: ${err.message}`;
  }
});

// SSE live updates
let lastTableRefresh = 0;
api.subscribeEvents({
  onConnectionChange(ok) {
    els.connPill.textContent = ok ? "Engine Ready" : "Reconnecting…";
    els.connPill.className = `pill ${ok ? "pill-ok" : "pill-err"}`;
  },
  job_progress(snap) {
    if (snap.job_id !== appState.currentJobId) return;
    renderTelemetry(snap);
    const now = Date.now();
    if (now - lastTableRefresh > 1200) {
      lastTableRefresh = now;
      qcTable.refresh();
    }
  },
  job_finished(snap) {
    if (snap.job_id !== appState.currentJobId) return;
    renderTelemetry(snap);
    qcTable.refresh();
  },
  job_failed(payload) {
    if (payload.job_id === appState.currentJobId) {
      alert(`Batch failed: ${payload.error}`);
    }
  },
});

api.health()
  .then((h) => {
    els.connPill.textContent = `Engine Ready (${h.cpu_count} cores)`;
    els.connPill.className = "pill pill-ok";
  })
  .catch(() => {
    els.connPill.textContent = "Server Offline";
    els.connPill.className = "pill pill-err";
  });
