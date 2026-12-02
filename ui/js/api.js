/** API client & Server-Sent Events subscriber */

async function requestJson(url, options = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.error || `HTTP ${res.status}`);
  }
  return data;
}

export const api = {
  health: () => requestJson("/api/health"),

  browseFolder: (role, initialDir = "") =>
    requestJson("/api/browse-folder", {
      method: "POST",
      body: JSON.stringify({ role, initial_dir: initialDir }),
    }),

  validateFolders: (payload) =>
    requestJson("/api/validate-folders", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  scanJob: (payload) =>
    requestJson("/api/jobs/scan", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  startJob: (jobId, payload) =>
    requestJson(`/api/jobs/${encodeURIComponent(jobId)}/start`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  cancelJob: (jobId) =>
    requestJson(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, {
      method: "POST",
    }),

  getJob: (jobId) => requestJson(`/api/jobs/${encodeURIComponent(jobId)}`),

  getJobItems: (jobId, { page = 1, pageSize = 100, filter = "all", search = "" } = {}) => {
    const params = new URLSearchParams({
      page: String(page),
      page_size: String(pageSize),
      filter,
      search,
    });
    return requestJson(`/api/jobs/${encodeURIComponent(jobId)}/items?${params.toString()}`);
  },

  analyzeSingle: (path, gateMode = "program") =>
    requestJson("/api/analyze-single", {
      method: "POST",
      body: JSON.stringify({ path, gate_mode: gateMode }),
    }),

  subscribeEvents(handlers) {
    const es = new EventSource("/api/events");
    es.addEventListener("connected", () => handlers.onConnectionChange?.(true));
    es.onerror = () => handlers.onConnectionChange?.(false);

    for (const evt of ["job_scanned", "job_progress", "job_finished", "job_failed"]) {
      es.addEventListener(evt, (e) => {
        try {
          handlers[evt]?.(JSON.parse(e.data));
        } catch {
          // Ignore malformed event
        }
      });
    }
    return es;
  },
};
