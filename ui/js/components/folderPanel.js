/** Folder selection inputs, native browse buttons, and path validation */

import { api } from "../api.js";

export function initFolderPanel(onFoldersChanged) {
  const inputs = {
    source: document.getElementById("input-source-dir"),
    deliverables: document.getElementById("input-deliverables-dir"),
    output: document.getElementById("input-output-dir"),
  };
  const hints = {
    source: document.getElementById("hint-source"),
    deliverables: document.getElementById("hint-deliverables"),
    output: document.getElementById("hint-output"),
  };
  const warningsBanner = document.getElementById("folder-warnings");

  function getFolders() {
    return {
      source_dir: inputs.source.value.trim(),
      deliverables_dir: inputs.deliverables.value.trim(),
      output_dir: inputs.output.value.trim(),
    };
  }

  async function validate() {
    const payload = getFolders();
    if (!payload.source_dir && !payload.deliverables_dir && !payload.output_dir) {
      warningsBanner.classList.add("hidden");
      return;
    }
    try {
      const res = await api.validateFolders(payload);
      for (const key of ["source", "deliverables", "output"]) {
        const st = res[key];
        const el = hints[key];
        if (!inputs[key].value.trim()) {
          el.textContent = "";
          el.className = "field-status";
        } else if (st.valid) {
          el.textContent = "Folder ready";
          el.className = "field-status ok";
        } else {
          el.textContent = st.reason;
          el.className = "field-status err";
        }
      }
      if (res.warnings && res.warnings.length > 0) {
        warningsBanner.textContent = res.warnings.join(" ");
        warningsBanner.classList.remove("hidden");
      } else {
        warningsBanner.classList.add("hidden");
      }
      onFoldersChanged?.(res);
    } catch {
      // Non-fatal validation check
    }
  }

  document.querySelectorAll("[data-browse]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const role = btn.getAttribute("data-browse");
      btn.disabled = true;
      const origLabel = btn.textContent;
      btn.textContent = "Opening…";
      try {
        const res = await api.browseFolder(role, inputs[role].value.trim());
        if (res.path) {
          inputs[role].value = res.path;
          await validate();
        }
      } catch (err) {
        alert(`Could not open folder picker: ${err.message}`);
      } finally {
        btn.disabled = false;
        btn.textContent = origLabel;
      }
    });
  });

  let debounceTimer = null;
  for (const el of Object.values(inputs)) {
    el.addEventListener("input", () => {
      clearTimeout(debounceTimer);
      debounceTimer = setTimeout(validate, 250);
    });
  }

  return { getFolders, validate };
}
