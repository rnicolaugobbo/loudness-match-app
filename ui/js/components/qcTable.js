/** Paginated & searchable QC table for 100,000+ audio files */

import { api } from "../api.js";

function fmtNum(val, suffix = "") {
  if (val === null || val === undefined || Number.isNaN(val)) return "—";
  return `${Number(val).toFixed(2)}${suffix}`;
}

function fmtSigned(val) {
  if (val === null || val === undefined || Number.isNaN(val)) return "—";
  const n = Number(val);
  return `${n >= 0 ? "+" : ""}${n.toFixed(2)}`;
}

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

export function initQcTable() {
  const section = document.getElementById("table-section");
  const tbody = document.getElementById("qc-tbody");
  const searchInput = document.getElementById("input-search");
  const chips = document.querySelectorAll("#filter-chips .chip");
  const paginationInfo = document.getElementById("pagination-info");
  const pageIndicator = document.getElementById("page-indicator");
  const btnPrev = document.getElementById("btn-prev-page");
  const btnNext = document.getElementById("btn-next-page");

  const state = {
    jobId: null,
    page: 1,
    pageSize: 100,
    filter: "all",
    search: "",
    total: 0,
  };

  async function refresh() {
    if (!state.jobId) return;
    section.classList.remove("hidden");
    const data = await api.getJobItems(state.jobId, {
      page: state.page,
      pageSize: state.pageSize,
      filter: state.filter,
      search: state.search,
    });
    state.total = data.total;
    renderRows(data.items);
    updatePagination();
  }

  function renderRows(items) {
    if (!items.length) {
      tbody.innerHTML = `<tr><td colspan="10" style="text-align:center;color:var(--text-muted);padding:20px;">No files match this filter.</td></tr>`;
      return;
    }
    const html = items
      .map((row) => {
        const srcDur = row.source_duration_ms != null ? Number(row.source_duration_ms).toFixed(1) : "—";
        const outDur = row.output_duration_ms != null ? Number(row.output_duration_ms).toFixed(1) : "—";
        const durWarn = row.duration_mismatch ? ' style="color:var(--warn)" title="Source and deliverable lengths differ by >1ms"' : "";
        const shortTag = row.is_short_clip ? ' <span class="tag">&lt;400ms</span>' : "";
        const errTitle = row.error_detail ? ` title="${escapeHtml(row.error_detail)}"` : "";

        return `
          <tr>
            <td title="${escapeHtml(row.rel_path)}">${escapeHtml(row.rel_path)}${shortTag}</td>
            <td><span class="status-pill status-${escapeHtml(row.status)}"${errTitle}>${escapeHtml(row.status)}</span></td>
            <td class="num">${fmtNum(row.source_lufs)}</td>
            <td class="num">${fmtNum(row.deliverable_before_lufs)}</td>
            <td class="num">${fmtNum(row.deliverable_before_tp)}</td>
            <td class="num">${fmtSigned(row.applied_gain_db)}</td>
            <td class="num">${fmtNum(row.output_lufs)}</td>
            <td class="num">${fmtNum(row.output_tp)}</td>
            <td class="num">${row.limiter_engaged ? fmtNum(row.max_gr_db) : "0.00"}</td>
            <td class="num"${durWarn}>${srcDur} / ${outDur}</td>
          </tr>
        `;
      })
      .join("");
    tbody.innerHTML = html;
  }

  function updatePagination() {
    const totalPages = Math.max(1, Math.ceil(state.total / state.pageSize));
    paginationInfo.textContent = `${state.total.toLocaleString()} item(s)`;
    pageIndicator.textContent = `Page ${state.page} / ${totalPages}`;
    btnPrev.disabled = state.page <= 1;
    btnNext.disabled = state.page >= totalPages;
  }

  chips.forEach((chip) => {
    chip.addEventListener("click", () => {
      chips.forEach((c) => c.classList.remove("active"));
      chip.classList.add("active");
      state.filter = chip.getAttribute("data-filter");
      state.page = 1;
      refresh();
    });
  });

  let searchTimer = null;
  searchInput.addEventListener("input", () => {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(() => {
      state.search = searchInput.value.trim();
      state.page = 1;
      refresh();
    }, 220);
  });

  btnPrev.addEventListener("click", () => {
    if (state.page > 1) {
      state.page -= 1;
      refresh();
    }
  });

  btnNext.addEventListener("click", () => {
    const totalPages = Math.max(1, Math.ceil(state.total / state.pageSize));
    if (state.page < totalPages) {
      state.page += 1;
      refresh();
    }
  });

  return {
    setJob(jobId) {
      state.jobId = jobId;
      state.page = 1;
      refresh();
    },
    refresh,
  };
}
