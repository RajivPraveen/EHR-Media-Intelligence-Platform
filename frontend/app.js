"use strict";

const els = {
  form: document.getElementById("search-form"),
  input: document.getElementById("search-input"),
  type: document.getElementById("filter-type"),
  from: document.getElementById("date-from"),
  to: document.getElementById("date-to"),
  clear: document.getElementById("clear-filters"),
  results: document.getElementById("results"),
  count: document.getElementById("results-count"),
  timing: document.getElementById("results-timing"),
  loading: document.getElementById("loading"),
  empty: document.getElementById("empty-state"),
  metaBadge: document.getElementById("meta-badge"),
  drawer: document.getElementById("drawer"),
  drawerBackdrop: document.getElementById("drawer-backdrop"),
  drawerBody: document.getElementById("drawer-body"),
  drawerTitle: document.getElementById("drawer-title"),
  drawerClose: document.getElementById("drawer-close"),
};

let lastFocusedEl = null;
let activeResultIndex = -1;

function resultButtons() {
  return Array.from(els.results.querySelectorAll(".result-card"));
}

function setActiveResult(index) {
  const buttons = resultButtons();
  if (!buttons.length) return;
  activeResultIndex = Math.max(0, Math.min(index, buttons.length - 1));
  buttons.forEach((btn, i) => {
    const active = i === activeResultIndex;
    btn.classList.toggle("ring-2", active);
    btn.classList.toggle("ring-brand-500", active);
    btn.setAttribute("aria-selected", String(active));
    if (active) btn.focus();
  });
}

const RESOURCE_BADGES = {
  DocumentReference: "bg-indigo-100 text-indigo-700",
  DiagnosticReport: "bg-amber-100 text-amber-700",
  Summary: "bg-emerald-100 text-emerald-700",
  Patient: "bg-slate-100 text-slate-700",
};

const CONFIDENCE_BADGES = {
  high: "bg-emerald-100 text-emerald-700",
  moderate: "bg-amber-100 text-amber-700",
  low: "bg-rose-100 text-rose-700",
};

function esc(str) {
  return String(str ?? "").replace(/[&<>"']/g, (c) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c])
  );
}

function show(el, visible) {
  el.classList.toggle("hidden", !visible);
}

async function loadMeta() {
  try {
    const res = await fetch("/meta");
    if (!res.ok) return;
    const meta = await res.json();
    els.metaBadge.classList.remove("hidden");
    els.metaBadge.innerHTML = `${meta.patients} patients · ${meta.search_units} indexed<br/>
      <span class="text-slate-400">embedder: ${esc(meta.embedder)} · store: ${esc(
      meta.search_backend
    )} · LLM: ${esc(meta.llm_provider)}</span>`;
  } catch (_) {
    /* non-fatal */
  }
}

function scoreBar(score) {
  const pct = Math.max(0, Math.min(100, Math.round(score * 100)));
  return `
    <div class="flex items-center gap-2" title="Relevance ${pct}%">
      <div class="h-1.5 w-16 overflow-hidden rounded-full bg-slate-200">
        <div class="h-full rounded-full bg-brand-500" style="width:${pct}%"></div>
      </div>
      <span class="text-xs font-medium text-slate-500">${pct}%</span>
    </div>`;
}

function resultCard(hit) {
  const badge = RESOURCE_BADGES[hit.resource_type] || "bg-slate-100 text-slate-700";
  const snippet = hit.summary_snippet || hit.snippet || "";
  return `
    <li>
      <button
        type="button"
        data-patient="${esc(hit.patient_id)}"
        class="result-card group flex h-full w-full flex-col rounded-xl border border-slate-200 bg-white p-4 text-left shadow-sm transition hover:border-brand-300 hover:shadow-md focus:outline-none focus:ring-2 focus:ring-brand-500/40"
        aria-label="Open detail for ${esc(hit.patient_name)}"
        aria-selected="false"
        tabindex="0"
      >
        <div class="flex items-start justify-between gap-2">
          <div>
            <p class="font-semibold text-slate-900">${esc(hit.patient_name)}</p>
            <p class="text-xs text-slate-500">MRN ${esc(hit.mrn)} · ${esc(
    hit.date || "undated"
  )}</p>
          </div>
          ${scoreBar(hit.score)}
        </div>
        <div class="mt-2 flex flex-wrap items-center gap-2">
          <span class="inline-flex items-center rounded-full px-2 py-0.5 text-xs font-medium ${badge}">
            ${esc(hit.resource_type)}
          </span>
          <span class="text-xs text-slate-400">${esc(hit.title)}</span>
        </div>
        <p class="mt-3 line-clamp-3 text-sm text-slate-600">${esc(snippet)}</p>
        <span class="mt-3 text-xs font-medium text-brand-600 group-hover:underline">View patient →</span>
      </button>
    </li>`;
}

async function runSearch(evt) {
  if (evt) evt.preventDefault();
  const query = els.input.value.trim();
  if (!query) {
    els.input.focus();
    return;
  }

  const body = { query, top_k: 5 };
  if (els.type.value) body.resource_types = [els.type.value];
  if (els.from.value) body.date_from = els.from.value;
  if (els.to.value) body.date_to = els.to.value;

  show(els.empty, false);
  show(els.loading, true);
  els.results.innerHTML = "";
  els.count.textContent = "";
  els.timing.textContent = "";

  try {
    const res = await fetch("/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `Search failed (${res.status})`);
    }
    const data = await res.json();
    show(els.loading, false);

    els.count.textContent = `${data.count} result${data.count === 1 ? "" : "s"} for “${query}”`;
    els.timing.textContent = `${data.took_ms} ms`;

    if (data.count === 0) {
      els.results.innerHTML = `
        <li class="col-span-full rounded-xl border border-dashed border-slate-300 bg-white p-8 text-center text-sm text-slate-500">
          No records matched your query or filters. Try broadening your search.
        </li>`;
      return;
    }
    els.results.innerHTML = data.results.map(resultCard).join("");
    activeResultIndex = data.results.length ? 0 : -1;
    els.results.querySelectorAll(".result-card").forEach((btn, i) => {
      btn.addEventListener("click", () => openDrawer(btn.dataset.patient, btn));
      btn.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          openDrawer(btn.dataset.patient, btn);
        }
      });
      if (i === 0) btn.setAttribute("aria-selected", "true");
    });
    if (data.results.length) setActiveResult(0);
  } catch (e) {
    show(els.loading, false);
    els.results.innerHTML = `
      <li class="col-span-full rounded-xl border border-rose-200 bg-rose-50 p-6 text-center text-sm text-rose-700">
        ${esc(e.message)}
      </li>`;
  }
}

function pill(text, cls) {
  return `<span class="inline-flex items-center rounded-full px-2 py-0.5 text-xs font-medium ${cls}">${esc(
    text
  )}</span>`;
}

function listBlock(title, items) {
  if (!items || !items.length) return "";
  return `
    <div class="mt-4">
      <h4 class="text-xs font-semibold uppercase tracking-wide text-slate-400">${esc(title)}</h4>
      <ul class="mt-1 space-y-1 text-sm text-slate-700">
        ${items.map((i) => `<li class="flex gap-2"><span class="text-brand-400">•</span><span>${esc(i)}</span></li>`).join("")}
      </ul>
    </div>`;
}

function auditBlock(entries) {
  if (!entries || !entries.length) return "";
  const rows = entries.slice(0, 8).map(
    (e) => `<li class="text-xs text-slate-600"><span class="font-medium">${esc(e.field)}</span> · ${esc(e.action)} — ${esc(e.reason)}</li>`
  );
  const more = entries.length > 8 ? `<li class="text-xs text-slate-400">+${entries.length - 8} more entries</li>` : "";
  return `
    <div class="mt-5">
      <h4 class="text-xs font-semibold uppercase tracking-wide text-slate-400">Data-quality audit log</h4>
      <ul class="mt-2 max-h-36 space-y-1 overflow-y-auto rounded-lg border border-slate-200 bg-slate-50 p-3">${rows.join("")}${more}</ul>
    </div>`;
}

async function openDrawer(patientId, triggerEl) {
  lastFocusedEl = triggerEl || document.activeElement;
  els.drawerBody.innerHTML = `<div class="space-y-3">
      <div class="h-6 w-2/3 animate-pulse rounded bg-slate-100"></div>
      <div class="h-24 w-full animate-pulse rounded bg-slate-100"></div>
    </div>`;
  toggleDrawer(true);

  try {
    const res = await fetch(`/patients/${encodeURIComponent(patientId)}`);
    if (!res.ok) throw new Error(`Could not load patient (${res.status})`);
    const p = await res.json();
    const d = p.demographics;
    const s = p.summary || {};
    els.drawerTitle.textContent = d.name;

    const confCls = CONFIDENCE_BADGES[s.confidence] || "bg-slate-100 text-slate-700";
    const resources = (p.linked_resources || [])
      .map(
        (r) => `
        <li class="flex items-center justify-between rounded-lg border border-slate-200 px-3 py-2 text-sm">
          <span class="font-medium text-slate-700">${esc(r.resource_type)}</span>
          <span class="text-slate-500">${esc(r.title || "")}${
          r.date ? ` · ${esc(r.date)}` : ""
        }</span>
        </li>`
      )
      .join("");

    els.drawerBody.innerHTML = `
      <div class="rounded-lg bg-slate-50 p-3 text-sm">
        <div class="flex flex-wrap gap-x-4 gap-y-1 text-slate-600">
          <span><span class="text-slate-400">MRN</span> ${esc(d.mrn)}</span>
          <span><span class="text-slate-400">DOB</span> ${esc(d.dob || "unknown")}</span>
          <span><span class="text-slate-400">Gender</span> ${esc(d.gender)}</span>
        </div>
        ${
          p.has_warnings
            ? `<p class="mt-2 text-xs text-amber-700">⚠ Data-quality warnings recorded during ingestion (see audit log).</p>`
            : ""
        }
      </div>

      <div class="mt-4 flex items-center gap-2">
        <h3 class="text-sm font-semibold text-slate-900">AI Clinical Summary</h3>
        ${s.confidence ? pill(`confidence: ${s.confidence}`, confCls) : ""}
        ${s.generated_by ? pill(s.generated_by, "bg-slate-100 text-slate-600") : ""}
      </div>
      ${
        s.chief_concern
          ? `<p class="mt-2 text-sm"><span class="font-medium text-slate-700">Chief concern:</span> ${esc(
              s.chief_concern
            )}</p>`
          : ""
      }
      ${s.narrative ? `<p class="mt-2 text-sm text-slate-600">${esc(s.narrative)}</p>` : ""}
      ${listBlock("Key diagnoses", s.key_diagnoses)}
      ${listBlock("Recent media", s.recent_media)}
      ${listBlock("Flagged anomalies", s.flagged_anomalies)}

      ${
        s.disclaimer
          ? `<p class="mt-4 rounded-lg border border-amber-200 bg-amber-50 p-3 text-xs text-amber-800">${esc(
              s.disclaimer
            )}</p>`
          : ""
      }

      <div class="mt-5">
        <h4 class="text-xs font-semibold uppercase tracking-wide text-slate-400">Linked FHIR resources</h4>
        <ul class="mt-2 space-y-1">${resources || '<li class="text-sm text-slate-400">None</li>'}</ul>
      </div>

      ${auditBlock(p.audit_log)}

      <div class="mt-5">
        <a href="/patients/${encodeURIComponent(
          patientId
        )}/bundle" target="_blank" rel="noopener"
          class="text-xs font-medium text-brand-600 hover:underline">Open raw FHIR R4 bundle →</a>
      </div>
    `;
    els.drawerClose.focus();
  } catch (e) {
    els.drawerBody.innerHTML = `<p class="text-sm text-rose-600">${esc(e.message)}</p>`;
  }
}

function toggleDrawer(open) {
  els.drawer.classList.toggle("translate-x-full", !open);
  els.drawer.setAttribute("aria-hidden", String(!open));
  show(els.drawerBackdrop, open);
  document.body.classList.toggle("overflow-hidden", open);
  if (!open && lastFocusedEl) lastFocusedEl.focus();
}

// Events
els.form.addEventListener("submit", runSearch);
els.clear.addEventListener("click", () => {
  els.type.value = "";
  els.from.value = "";
  els.to.value = "";
  if (els.input.value.trim()) runSearch();
});
els.drawerClose.addEventListener("click", () => toggleDrawer(false));
els.drawerBackdrop.addEventListener("click", () => toggleDrawer(false));

document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") toggleDrawer(false);
  if (e.key === "/" && document.activeElement !== els.input) {
    e.preventDefault();
    els.input.focus();
  }
  const buttons = resultButtons();
  if (!buttons.length || els.drawer.getAttribute("aria-hidden") === "false") return;
  if (e.key === "ArrowDown") {
    e.preventDefault();
    setActiveResult(activeResultIndex < 0 ? 0 : activeResultIndex + 1);
  }
  if (e.key === "ArrowUp") {
    e.preventDefault();
    setActiveResult(activeResultIndex < 0 ? 0 : activeResultIndex - 1);
  }
});

document.querySelectorAll(".example-query").forEach((btn) => {
  btn.addEventListener("click", () => {
    els.input.value = btn.dataset.query;
    runSearch();
  });
});

loadMeta();
