(() => {
  const state = {
    records: [],
    reviews: {},
    summary: null,
    coverage: null,
    filtered: [],
    selectedId: null,
    saving: false,
  };

  const el = (id) => document.getElementById(id);

  const refs = {
    datasetPath: el("datasetPath"),
    statTotal: el("statTotal"),
    statReviewed: el("statReviewed"),
    statOk: el("statOk"),
    statIssues: el("statIssues"),
    statFlagged: el("statFlagged"),
    searchInput: el("searchInput"),
    statusFilter: el("statusFilter"),
    flagFilter: el("flagFilter"),
    labelFilter: el("labelFilter"),
    iterFilter: el("iterFilter"),
    styleFilter: el("styleFilter"),
    resetFiltersBtn: el("resetFiltersBtn"),
    queueCount: el("queueCount"),
    queueList: el("queueList"),
    prevBtn: el("prevBtn"),
    nextBtn: el("nextBtn"),
    emptyState: el("emptyState"),
    recordView: el("recordView"),
    recId: el("recId"),
    recIter: el("recIter"),
    recStyle: el("recStyle"),
    recConfidence: el("recConfidence"),
    recPersona: el("recPersona"),
    recVerdictBadge: el("recVerdictBadge"),
    flagCallout: el("flagCallout"),
    recFlagNote: el("recFlagNote"),
    recScenario: el("recScenario"),
    scenarioMeta: el("scenarioMeta"),
    recLabel: el("recLabel"),
    recConfusable: el("recConfusable"),
    recExplanation: el("recExplanation"),
    explanationMeta: el("explanationMeta"),
    recAssumptions: el("recAssumptions"),
    recResources: el("recResources"),
    recSources: el("recSources"),
    autoAdvanceToggle: el("autoAdvanceToggle"),
    reviewerNoteInput: el("reviewerNoteInput"),
    saveNoteBtn: el("saveNoteBtn"),
    clearVerdictBtn: el("clearVerdictBtn"),
    saveStatus: el("saveStatus"),
    reloadBtn: el("reloadBtn"),
    exportBtn: el("exportBtn"),
    exportMenu: el("exportMenu"),
    coverageBtn: el("coverageBtn"),
    coverageModal: el("coverageModal"),
    coverageBackdrop: el("coverageBackdrop"),
    closeCoverageBtn: el("closeCoverageBtn"),
    coverageBody: el("coverageBody"),
  };

  const verdictBtns = Array.from(document.querySelectorAll(".verdict-btn"));

  function countWords(text) {
    return (text || "").trim().split(/\s+/).filter(Boolean).length;
  }

  function countSentences(text) {
    return (text || "").trim().split(/(?<=[.!?])\s+/).filter(Boolean).length;
  }

  function getReview(id) {
    return state.reviews[id] || { verdict: "", note: "" };
  }

  async function loadDataset(preserveSelection = true) {
    const prevId = preserveSelection ? state.selectedId : null;
    const res = await fetch("/api/dataset");
    if (!res.ok) {
      throw new Error(`Failed to load dataset (${res.status})`);
    }
    const data = await res.json();
    state.records = data.records || [];
    state.reviews = data.reviews || {};
    state.summary = data.summary || null;
    state.coverage = data.coverage || null;
    refs.datasetPath.textContent = `Read-only: data/finetune/train.jsonl (${state.records.length} rows)`;
    populateFilterOptions();
    renderStats();
    applyFilters(prevId);
  }

  function populateFilterOptions() {
    const currentLabel = refs.labelFilter.value;
    const currentIter = refs.iterFilter.value;
    const currentStyle = refs.styleFilter.value;

    const labelCounts = new Map();
    const iters = new Set();
    const styles = new Set();

    for (const r of state.records) {
      labelCounts.set(r.label, (labelCounts.get(r.label) || 0) + 1);
      if (r.iteration !== undefined && r.iteration !== null) iters.add(r.iteration);
      if (r.style) styles.add(r.style);
    }

    refs.labelFilter.innerHTML = `<option value="all">Label: All (${state.records.length})</option>`;
    for (const [label, count] of Array.from(labelCounts.entries()).sort((a, b) => a[0].localeCompare(b[0]))) {
      const opt = document.createElement("option");
      opt.value = label;
      opt.textContent = `${label} (${count})`;
      refs.labelFilter.appendChild(opt);
    }
    if (labelCounts.has(currentLabel)) refs.labelFilter.value = currentLabel;

    refs.iterFilter.innerHTML = `<option value="all">Iter: All</option>`;
    for (const it of Array.from(iters).sort((a, b) => Number(a) - Number(b))) {
      const opt = document.createElement("option");
      opt.value = String(it);
      opt.textContent = `Iter ${it}`;
      refs.iterFilter.appendChild(opt);
    }
    if (iters.has(Number(currentIter)) || iters.has(currentIter)) refs.iterFilter.value = currentIter;

    refs.styleFilter.innerHTML = `<option value="all">Style: All</option>`;
    for (const st of Array.from(styles).sort()) {
      const opt = document.createElement("option");
      opt.value = st;
      opt.textContent = st;
      refs.styleFilter.appendChild(opt);
    }
    if (styles.has(currentStyle)) refs.styleFilter.value = currentStyle;
  }

  function renderStats() {
    const s = state.summary;
    if (!s) return;
    const v = s.verdicts || {};
    const okCount = v.ok || 0;
    const issueCount = (v.wrong_label || 0) + (v.wrong_fact || 0) + (v.overclaims || 0) + (v.unclear || 0);
    refs.statTotal.textContent = String(s.total);
    refs.statReviewed.textContent = String(s.reviewed);
    refs.statOk.textContent = String(okCount);
    refs.statIssues.textContent = String(issueCount);
    refs.statFlagged.textContent = `${s.flagged_reviewed} / ${s.flagged_total}`;
  }

  function applyFilters(preferredId = null) {
    const q = refs.searchInput.value.trim().toLowerCase();
    const status = refs.statusFilter.value;
    const flag = refs.flagFilter.value;
    const label = refs.labelFilter.value;
    const iter = refs.iterFilter.value;
    const style = refs.styleFilter.value;

    state.filtered = state.records.filter((r) => {
      const rev = getReview(r.id);
      const verdict = rev.verdict || "";
      if (status === "unreviewed" && verdict) return false;
      if (status === "reviewed" && !verdict) return false;
      if (status === "ok" && verdict !== "ok") return false;
      if (status === "issues" && (!verdict || verdict === "ok")) return false;

      if (flag === "flagged" && !r.review_flag) return false;
      if (flag === "unflagged" && r.review_flag) return false;
      if (label !== "all" && r.label !== label) return false;
      if (iter !== "all" && String(r.iteration) !== iter) return false;
      if (style !== "all" && r.style !== style) return false;

      if (q) {
        const hay = [
          r.id,
          r.scenario,
          r.explanation,
          r.label,
          r.confusable_with || "",
          r.review_note || "",
          rev.note || "",
        ]
          .join(" ")
          .toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });

    refs.queueCount.textContent = `${state.filtered.length} of ${state.records.length}`;

    if (preferredId && state.filtered.some((r) => r.id === preferredId)) {
      state.selectedId = preferredId;
    } else if (!state.filtered.some((r) => r.id === state.selectedId)) {
      state.selectedId = state.filtered.length ? state.filtered[0].id : null;
    }

    renderQueue();
    renderSelected();
  }

  function renderQueue() {
    refs.queueList.innerHTML = "";
    const frag = document.createDocumentFragment();
    for (const r of state.filtered) {
      const li = document.createElement("li");
      li.className = "queue-item" + (r.id === state.selectedId ? " active" : "");
      li.dataset.id = r.id;

      const top = document.createElement("div");
      top.className = "queue-item-top";

      const idSpan = document.createElement("span");
      idSpan.className = "queue-item-id";
      idSpan.textContent = r.id;

      const badges = document.createElement("span");
      badges.className = "queue-item-badges";

      if (r.review_flag) {
        const flagBadge = document.createElement("span");
        flagBadge.className = "mini-badge mini-flag";
        flagBadge.textContent = "flag";
        badges.appendChild(flagBadge);
      }

      const rev = getReview(r.id);
      if (rev.verdict) {
        const vb = document.createElement("span");
        vb.className = "mini-badge " + (rev.verdict === "ok" ? "mini-ok" : "mini-issue");
        vb.textContent = rev.verdict === "ok" ? "✓ ok" : rev.verdict;
        badges.appendChild(vb);
      }

      top.appendChild(idSpan);
      top.appendChild(badges);

      const lbl = document.createElement("div");
      lbl.className = "queue-item-label";
      lbl.textContent = r.label;

      const snip = document.createElement("div");
      snip.className = "queue-item-snippet";
      snip.textContent = r.scenario;

      li.appendChild(top);
      li.appendChild(lbl);
      li.appendChild(snip);
      li.addEventListener("click", () => selectRecord(r.id));
      frag.appendChild(li);
    }
    refs.queueList.appendChild(frag);
    const activeEl = refs.queueList.querySelector(".queue-item.active");
    if (activeEl) {
      activeEl.scrollIntoView({ block: "nearest" });
    }
  }

  function selectRecord(id) {
    state.selectedId = id;
    renderQueue();
    renderSelected();
  }

  function stepSelection(delta) {
    if (!state.filtered.length) return;
    const idx = state.filtered.findIndex((r) => r.id === state.selectedId);
    const nextIdx = idx === -1 ? 0 : Math.max(0, Math.min(state.filtered.length - 1, idx + delta));
    selectRecord(state.filtered[nextIdx].id);
  }

  function findNextUnreviewedId(afterId) {
    if (!state.filtered.length) return null;
    const idx = state.filtered.findIndex((r) => r.id === afterId);
    for (let i = idx + 1; i < state.filtered.length; i++) {
      if (!getReview(state.filtered[i].id).verdict) {
        return state.filtered[i].id;
      }
    }
    for (let i = 0; i < idx; i++) {
      if (!getReview(state.filtered[i].id).verdict) {
        return state.filtered[i].id;
      }
    }
    return idx + 1 < state.filtered.length ? state.filtered[idx + 1].id : null;
  }

  function renderSelected() {
    const rec = state.filtered.find((r) => r.id === state.selectedId);
    if (!rec) {
      refs.emptyState.classList.remove("hidden");
      refs.recordView.classList.add("hidden");
      return;
    }
    refs.emptyState.classList.add("hidden");
    refs.recordView.classList.remove("hidden");

    const rev = getReview(rec.id);
    const persona = rec.persona || {};

    refs.recId.textContent = rec.id;
    refs.recIter.textContent = `iter ${rec.iteration}`;
    refs.recStyle.textContent = `style: ${rec.style}`;
    refs.recConfidence.textContent = `conf: ${rec.generator_confidence}`;
    refs.recPersona.textContent = `${persona.status || "?"} · intl:${String(persona.international)} · dep:${persona.dependent || "?"}`;

    refs.recVerdictBadge.className = "verdict-badge";
    if (rev.verdict === "ok") {
      refs.recVerdictBadge.textContent = "Approved (ok)";
      refs.recVerdictBadge.classList.add("ok");
    } else if (rev.verdict) {
      refs.recVerdictBadge.textContent = `Issue: ${rev.verdict}`;
      refs.recVerdictBadge.classList.add("issue");
    } else {
      refs.recVerdictBadge.textContent = "Unreviewed";
    }

    if (rec.review_flag) {
      refs.flagCallout.classList.remove("hidden");
      refs.recFlagNote.textContent = rec.review_note || "Flagged for accountant verification.";
    } else {
      refs.flagCallout.classList.add("hidden");
    }

    refs.recScenario.textContent = rec.scenario;
    refs.scenarioMeta.textContent = `${countWords(rec.scenario)} words`;

    refs.recLabel.textContent = rec.label;
    refs.recConfusable.textContent = rec.confusable_with || "None";

    refs.recExplanation.textContent = rec.explanation;
    refs.explanationMeta.textContent = `${countSentences(rec.explanation)} sentences`;

    refs.recAssumptions.innerHTML = "";
    const assumptions = rec.assumptions || [];
    if (!assumptions.length) {
      const li = document.createElement("li");
      li.className = "muted-text";
      li.textContent = "None";
      refs.recAssumptions.appendChild(li);
    } else {
      for (const a of assumptions) {
        const li = document.createElement("li");
        li.textContent = a;
        refs.recAssumptions.appendChild(li);
      }
    }

    renderChips(refs.recResources, rec.related_resources || []);
    renderChips(refs.recSources, rec.sources || []);

    for (const btn of verdictBtns) {
      btn.classList.toggle("selected", btn.dataset.verdict === rev.verdict);
    }
    refs.reviewerNoteInput.value = rev.note || "";
    refs.saveStatus.textContent = rev.updated_at ? `Saved (${rev.updated_at.slice(0, 19).replace("T", " ")} UTC)` : "";
  }

  function renderChips(container, items) {
    container.innerHTML = "";
    if (!items.length) {
      const span = document.createElement("span");
      span.className = "muted-text";
      span.textContent = "None";
      container.appendChild(span);
      return;
    }
    for (const item of items) {
      const span = document.createElement("span");
      span.className = "chip";
      span.textContent = item;
      container.appendChild(span);
    }
  }

  async function saveReview(verdict, note, advance = false) {
    if (!state.selectedId || state.saving) return;
    const id = state.selectedId;
    state.saving = true;
    refs.saveStatus.textContent = "Saving...";
    try {
      const res = await fetch("/api/review", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ id, verdict, note }),
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.error || `Save failed (${res.status})`);
      }
      if (data.review) {
        state.reviews[id] = data.review;
      } else {
        delete state.reviews[id];
      }
      if (data.summary) state.summary = data.summary;
      renderStats();

      let nextId = id;
      if (advance && refs.autoAdvanceToggle.checked) {
        const candidate = findNextUnreviewedId(id);
        if (candidate) nextId = candidate;
      }
      applyFilters(nextId);
      refs.saveStatus.textContent = data.review ? "Saved" : "Cleared";
    } catch (err) {
      refs.saveStatus.textContent = err.message;
    } finally {
      state.saving = false;
    }
  }

  function openCoverageModal() {
    const cov = state.coverage;
    if (!cov || !cov.labels) {
      refs.coverageBody.innerHTML = `<p class="muted-text">No coverage.json found. Total loaded records: ${state.records.length}.</p>`;
    } else {
      const rows = Object.entries(cov.labels)
        .map(([label, info]) => {
          const pct = Math.min(100, Math.round((info.count / Math.max(1, info.quota)) * 100));
          return `<tr>
            <td>${escapeHtml(label)}</td>
            <td>${info.count} / ${info.quota}</td>
            <td>${info.remaining}</td>
            <td><div class="cov-bar-wrap"><div class="cov-bar-fill" style="width:${pct}%"></div></div></td>
          </tr>`;
        })
        .join("");
      refs.coverageBody.innerHTML = `
        <p><strong>Accepted total:</strong> ${cov.total} / ${cov.target_total} · <strong>Confusable non-null:</strong> ${cov.confusable_with_nonnull_pct}%</p>
        <table class="cov-table">
          <thead><tr><th>Label</th><th>Count / Quota</th><th>Remaining</th><th>Progress</th></tr></thead>
          <tbody>${rows}</tbody>
        </table>`;
    }
    refs.coverageModal.classList.remove("hidden");
  }

  function escapeHtml(s) {
    return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  }

  // Event listeners
  for (const input of [refs.searchInput, refs.statusFilter, refs.flagFilter, refs.labelFilter, refs.iterFilter, refs.styleFilter]) {
    input.addEventListener("input", () => applyFilters());
    input.addEventListener("change", () => applyFilters());
  }

  refs.resetFiltersBtn.addEventListener("click", () => {
    refs.searchInput.value = "";
    refs.statusFilter.value = "all";
    refs.flagFilter.value = "all";
    refs.labelFilter.value = "all";
    refs.iterFilter.value = "all";
    refs.styleFilter.value = "all";
    applyFilters();
  });

  refs.prevBtn.addEventListener("click", () => stepSelection(-1));
  refs.nextBtn.addEventListener("click", () => stepSelection(1));

  for (const btn of verdictBtns) {
    btn.addEventListener("click", () => {
      saveReview(btn.dataset.verdict, refs.reviewerNoteInput.value, true);
    });
  }

  refs.clearVerdictBtn.addEventListener("click", () => {
    refs.reviewerNoteInput.value = "";
    saveReview("", "", false);
  });

  refs.saveNoteBtn.addEventListener("click", () => {
    const current = getReview(state.selectedId);
    saveReview(current.verdict || "", refs.reviewerNoteInput.value, false);
  });

  refs.reloadBtn.addEventListener("click", () => loadDataset(true));

  refs.exportBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    refs.exportMenu.classList.toggle("hidden");
  });
  document.addEventListener("click", () => refs.exportMenu.classList.add("hidden"));

  refs.coverageBtn.addEventListener("click", openCoverageModal);
  refs.closeCoverageBtn.addEventListener("click", () => refs.coverageModal.classList.add("hidden"));
  refs.coverageBackdrop.addEventListener("click", () => refs.coverageModal.classList.add("hidden"));

  document.addEventListener("keydown", (e) => {
    const tag = document.activeElement ? document.activeElement.tagName : "";
    const inInput = tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT";

    if (e.key === "Escape") {
      refs.coverageModal.classList.add("hidden");
      refs.exportMenu.classList.add("hidden");
      if (inInput) document.activeElement.blur();
      return;
    }

    if (inInput) {
      if (e.key === "Enter" && document.activeElement === refs.reviewerNoteInput) {
        e.preventDefault();
        const current = getReview(state.selectedId);
        saveReview(current.verdict || "", refs.reviewerNoteInput.value, false);
      }
      return;
    }

    if (e.key === "j" || e.key === "ArrowDown") {
      e.preventDefault();
      stepSelection(1);
    } else if (e.key === "k" || e.key === "ArrowUp") {
      e.preventDefault();
      stepSelection(-1);
    } else if (e.key === "/" ) {
      e.preventDefault();
      refs.searchInput.focus();
    } else if (e.key === "n") {
      e.preventDefault();
      refs.reviewerNoteInput.focus();
    } else if (e.key === "1" || e.key === "a") {
      e.preventDefault();
      saveReview("ok", refs.reviewerNoteInput.value, true);
    } else if (e.key === "2") {
      e.preventDefault();
      saveReview("wrong_label", refs.reviewerNoteInput.value, true);
    } else if (e.key === "3") {
      e.preventDefault();
      saveReview("wrong_fact", refs.reviewerNoteInput.value, true);
    } else if (e.key === "4") {
      e.preventDefault();
      saveReview("overclaims", refs.reviewerNoteInput.value, true);
    } else if (e.key === "5") {
      e.preventDefault();
      saveReview("unclear", refs.reviewerNoteInput.value, true);
    } else if (e.key === "0") {
      e.preventDefault();
      refs.reviewerNoteInput.value = "";
      saveReview("", "", false);
    }
  });

  loadDataset(false).catch((err) => {
    refs.datasetPath.textContent = err.message;
  });
})();
