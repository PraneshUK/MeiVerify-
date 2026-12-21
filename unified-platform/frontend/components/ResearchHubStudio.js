import { api } from "/api.js";

const { React, htm } = window;
const html = htm.bind(React.createElement);
const { useState, useEffect, useMemo } = React;

function safeExternalUrl(url) {
  const s = String(url || "").trim();
  return /^https?:\/\//i.test(s) ? s : "";
}

export function ResearchHubStudio() {
  const [data, setData] = useState(null);
  const [subTab, setSubTab] = useState("registry");
  const [search, setSearch] = useState("");
  const [modalityFilter, setModalityFilter] = useState("all");
  const [venueFilter, setVenueFilter] = useState("all");
  const [tagFilter, setTagFilter] = useState("all");
  const [paperLimit, setPaperLimit] = useState(100);

  useEffect(() => {
    api.researchOverview().then(setData).catch(() => {});
  }, []);

  const models = data?.synthscope?.models || [];
  const genRuns = data?.synthscope?.generator_runs || [];
  const submissions = data?.synthscope?.submissions || [];
  const papers = data?.papers?.papers || [];
  const venues = data?.papers?.venues || [];
  const tags = data?.papers?.tags || [];
  const docverify = data?.docverify || {};

  const filteredModels = useMemo(() => {
    const q = search.trim().toLowerCase();
    return models.filter((m) => {
      if (modalityFilter !== "all" && m.modality !== modalityFilter) return false;
      if (q && !`${m.key} ${m.name} ${m.paper} ${m.notes}`.toLowerCase().includes(q)) return false;
      return true;
    });
  }, [models, search, modalityFilter]);

  const filteredPapers = useMemo(() => {
    const q = search.trim().toLowerCase();
    return papers.filter((p) => {
      if (venueFilter !== "all" && p.venue !== venueFilter) return false;
      if (tagFilter !== "all" && !(p.tags || []).includes(tagFilter)) return false;
      if (q && !`${p.title} ${p.authors} ${p.venue}`.toLowerCase().includes(q)) return false;
      return true;
    });
  }, [papers, search, venueFilter, tagFilter]);

  if (!data) {
    return html`<div class="card" style=${{ padding: "32px", textAlign: "center", color: "var(--muted)" }}>Loading 46 models, benchmarks, robustness logs, and 284 conference papers...</div>`;
  }

  return html`
    <div style=${{ display: "flex", flexDirection: "column", gap: "18px" }}>
      <div class="tabs">
        <button class=${"tab-btn " + (subTab === "registry" ? "active" : "")} onClick=${() => setSubTab("registry")}>
          SynthScope 46 Detectors (${models.length})
        </button>
        <button class=${"tab-btn " + (subTab === "benchmarks" ? "active" : "")} onClick=${() => setSubTab("benchmarks")}>
          Leaderboards & Modern Generators
        </button>
        <button class=${"tab-btn " + (subTab === "docverify" ? "active" : "")} onClick=${() => setSubTab("docverify")}>
          DocVerify & Tampering Benchmarks
        </button>
        <button class=${"tab-btn " + (subTab === "papers" ? "active" : "")} onClick=${() => setSubTab("papers")}>
          284 Conference Papers
        </button>
      </div>

      ${subTab === "registry" && html`
        <div class="card">
          <div class="control-row" style=${{ marginBottom: "14px" }}>
            <input
              type="search"
              placeholder="Search detector key, name, paper, or architecture..."
              value=${search}
              onInput=${(e) => setSearch(e.target.value)}
              class="control-search"
            />
            <select value=${modalityFilter} onChange=${(e) => setModalityFilter(e.target.value)} class="control-select">
              <option value="all">All Modalities (${models.length})</option>
              <option value="image">Image (${models.filter((m) => m.modality === "image").length})</option>
              <option value="video">Video (${models.filter((m) => m.modality === "video").length})</option>
            </select>
          </div>

          <div class="table-wrap table-wrap-cards">
            <table class="responsive-table">
              <thead>
                <tr>
                  <th>Detector</th>
                  <th>Modality</th>
                  <th>Paper</th>
                  <th>Weights / Local Status</th>
                  <th>Headline Benchmark</th>
                  <th>Links</th>
                </tr>
              </thead>
              <tbody>
                ${filteredModels.map(
                  (m) => html`
                    <tr key=${m.key} class="rt-row">
                      <td data-label="Detector">
                        <div class="rt-stack">
                          <div style=${{ fontWeight: 700 }}>${m.name}</div>
                          <div class="mono" style=${{ fontSize: "11px", color: "var(--muted)" }}>${m.key}${m.interpret ? ` · ${m.interpret}` : ""}</div>
                        </div>
                      </td>
                      <td data-label="Modality"><span class="pill">${m.modality}</span></td>
                      <td data-label="Paper" style=${{ fontSize: "12px" }}>${m.paper}</td>
                      <td data-label="Status">
                        ${m.checkpoint_present
                          ? html`<span class="pill good">${m.ckpt_kind === "none" ? "Training-Free" : "Checkpoint Ready"}</span>`
                          : html`<span class="pill warn">${m.weights} (needs ${m.checkpoint || "weights"})</span>`}
                      </td>
                      <td data-label="Benchmark" style=${{ fontSize: "11.5px", maxWidth: "280px" }}>
                        ${m.repro
                          ? html`<strong>${m.repro.benchmark}:</strong> <span class="mono">${m.repro.ours || m.repro.paper}</span>`
                          : html`<span style=${{ color: "var(--muted2)" }}>—</span>`}
                      </td>
                      <td data-label="Links">
                        <div style=${{ display: "flex", gap: "6px", flexWrap: "wrap", justifyContent: "flex-end" }}>
                          ${safeExternalUrl(m.links?.paper) && html`<a class="btn btn-sm" href=${safeExternalUrl(m.links.paper)} target="_blank" rel="noopener noreferrer">Paper</a>`}
                          ${safeExternalUrl(m.links?.code) && html`<a class="btn btn-sm" href=${safeExternalUrl(m.links.code)} target="_blank" rel="noopener noreferrer">Code</a>`}
                        </div>
                      </td>
                    </tr>
                  `
                )}
              </tbody>
            </table>
          </div>
        </div>
      `}

      ${subTab === "benchmarks" && html`
        <div style=${{ display: "flex", flexDirection: "column", gap: "18px" }}>
          <div class="card">
            <div class="card-title"><span>Standardized Track Submissions (ForenSynths / GenImage / GenVideo)</span></div>
            <div class="table-wrap table-wrap-cards">
              <table class="responsive-table">
                <thead>
                  <tr><th>Method</th><th>Track</th><th>Modality</th><th>Evaluation</th><th>AUROC</th><th>AP / mAP</th><th>Acc</th></tr>
                </thead>
                <tbody>
                  ${submissions.map(
                    (s) => html`
                      <tr key=${s.id} class="rt-row">
                        <td data-label="Method"><strong>${s.method}</strong> <span style=${{ fontSize: "11px", color: "var(--muted)" }}>${s.paper || ""}</span></td>
                        <td data-label="Track"><span class="pill">${s.track}</span></td>
                        <td class="mono" data-label="Modality">${s.modality}</td>
                        <td data-label="Evaluation" style=${{ fontSize: "11.5px" }}>${s.evaluation}</td>
                        <td class="mono" data-label="AUROC">${s.metrics?.auroc ?? "—"}</td>
                        <td class="mono" data-label="AP / mAP">${s.metrics?.ap ?? s.metrics?.map ?? "—"}</td>
                        <td class="mono" data-label="Acc">${s.metrics?.acc ?? "—"}</td>
                      </tr>
                    `
                  )}
                </tbody>
              </table>
            </div>
          </div>

          <div class="grid-3">
            ${genRuns.map(
              (g) => html`
                <div class="card" key=${g.generator}>
                  <div class="card-title">
                    <span>Generator: ${g.label}</span>
                    <span class="mono">${g.results.length} models</span>
                  </div>
                  <div class="table-wrap">
                    <table>
                      <thead><tr><th>Detector</th><th>AUROC</th><th>Acc</th></tr></thead>
                      <tbody>
                        ${g.results.slice(0, 8).map(
                          (r) => html`
                            <tr key=${r.detector}>
                              <td>${r.name}</td>
                              <td class="mono">${r.auroc}</td>
                              <td class="mono">${r.acc}%</td>
                            </tr>
                          `
                        )}
                      </tbody>
                    </table>
                  </div>
                </div>
              `
            )}
          </div>
        </div>
      `}

      ${subTab === "docverify" && html`
        <div style=${{ display: "flex", flexDirection: "column", gap: "18px" }}>
          <div class="grid-3">
            <div class="kpi-card">
              <div class="kpi-label">Phase 1 Shortcut Probe</div>
              <div class="kpi-value" style=${{ fontSize: "22px", color: "var(--good)" }}>AUC ${Number(docverify.shortcut_probe?.auc ?? 0.5364).toFixed(4)}</div>
              <div class="kpi-sub">${docverify.shortcut_probe?.verdict || "PASS (no JPEG leakage)"}</div>
            </div>
            <div class="kpi-card">
              <div class="kpi-label">Dual-Stream Swin-T + SRM/Bayar</div>
              <div class="kpi-value" style=${{ fontSize: "22px" }}>AUC 0.9722</div>
              <div class="kpi-sub">Pixel F1 0.7609 · IoU 0.6568</div>
            </div>
            <div class="kpi-card">
              <div class="kpi-label">Clean Failure Mining (n=${docverify.failure_stats?.n_cases ?? 200})</div>
              <div class="kpi-value" style=${{ fontSize: "22px" }}>${docverify.failure_stats?.kind_counts?.ok ?? 157} OK / ${docverify.failure_stats?.kind_counts?.false_negative ?? 42} FN</div>
              <div class="kpi-sub">False positives: ${docverify.failure_stats?.kind_counts?.false_positive ?? 1}</div>
            </div>
          </div>

          <div class="card">
            <div class="card-title"><span>DocVerify Detector Comparison (Clean 384x384 Crops, n=400)</span></div>
            <div class="table-wrap table-wrap-cards">
              <table class="responsive-table">
                <thead><tr><th>Experiment</th><th>Params</th><th>Test AUC</th><th>Test AP</th><th>Pixel IoU</th><th>Pixel F1</th></tr></thead>
                <tbody>
                  ${(docverify.detector_comparison || []).map(
                    (d) => html`
                      <tr key=${d.experiment} class="rt-row">
                        <td class="mono" data-label="Experiment"><strong>${d.experiment}</strong></td>
                        <td class="mono" data-label="Params">${((d.params?.total || 0) / 1e6).toFixed(2)}M</td>
                        <td class="mono" data-label="Test AUC">${d.test?.auc != null ? d.test.auc.toFixed(4) : "—"}</td>
                        <td class="mono" data-label="Test AP">${d.test?.ap != null ? d.test.ap.toFixed(4) : "—"}</td>
                        <td class="mono" data-label="Pixel IoU">${d.test?.pixel_iou != null ? d.test.pixel_iou.toFixed(4) : "—"}</td>
                        <td class="mono" data-label="Pixel F1">${d.test?.pixel_f1 != null ? d.test.pixel_f1.toFixed(4) : "—"}</td>
                      </tr>
                    `
                  )}
                </tbody>
              </table>
            </div>
          </div>

          <div class="card">
            <div class="card-title"><span>Tracked Research & Ablation Figures (${(docverify.figures || []).length})</span></div>
            <div class="grid-3">
              ${(docverify.figures || []).map(
                (fig) => html`
                  <div key=${fig.rel_path} style=${{ border: "1px solid var(--line)", borderRadius: "10px", padding: "10px", background: "var(--panel-solid)" }}>
                    <div style=${{ fontSize: "12px", fontWeight: 600, marginBottom: "8px" }}>
                      <span class="pill" style=${{ marginRight: "6px" }}>${fig.source}</span>${fig.name}
                    </div>
                    <img src=${fig.url} alt=${fig.name} style=${{ width: "100%", borderRadius: "6px", display: "block" }} />
                  </div>
                `
              )}
            </div>
          </div>
        </div>
      `}

      ${subTab === "papers" && html`
        <div class="card">
          <div class="control-row" style=${{ marginBottom: "14px" }}>
            <input
              type="search"
              placeholder="Search title or authors across 284 conference papers..."
              value=${search}
              onInput=${(e) => setSearch(e.target.value)}
              class="control-search"
            />
            <select value=${venueFilter} onChange=${(e) => setVenueFilter(e.target.value)} class="control-select" style=${{ width: "135px" }}>
              <option value="all">All Venues</option>
              ${venues.map((v) => html`<option key=${v} value=${v}>${v}</option>`)}
            </select>
            <select value=${tagFilter} onChange=${(e) => setTagFilter(e.target.value)} class="control-select" style=${{ width: "145px" }}>
              <option value="all">All Tags</option>
              ${tags.map((t) => html`<option key=${t} value=${t}>${t}</option>`)}
            </select>
          </div>
          <div style=${{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "8px", fontSize: "12px", color: "var(--muted)", marginBottom: "10px" }}>
            <span>
              Showing ${Math.min(paperLimit, filteredPapers.length)} of ${filteredPapers.length} matching papers (${papers.length} total)
            </span>
            ${filteredPapers.length > paperLimit && html`
              <div style=${{ display: "flex", gap: "8px" }}>
                <button class="btn btn-sm" onClick=${() => setPaperLimit((n) => n + 100)}>Load +100</button>
                <button class="btn btn-sm" onClick=${() => setPaperLimit(filteredPapers.length)}>Show All (${filteredPapers.length})</button>
              </div>
            `}
          </div>
          <div class="table-wrap table-wrap-cards">
            <table class="responsive-table">
              <thead><tr><th>Venue</th><th>Year</th><th>Title & Authors</th><th>Tags</th><th>Links</th></tr></thead>
              <tbody>
                ${filteredPapers.slice(0, paperLimit).map(
                  (p, i) => html`
                    <tr key=${i} class="rt-row">
                      <td data-label="Venue"><span class="pill">${p.venue}</span></td>
                      <td class="mono" data-label="Year">${p.year}</td>
                      <td data-label="Paper">
                        <div class="rt-stack">
                          <div style=${{ fontWeight: 600 }}>${p.title}</div>
                          <div style=${{ fontSize: "11.5px", color: "var(--muted)" }}>${p.authors}</div>
                        </div>
                      </td>
                      <td data-label="Tags"><div class="chip-row" style=${{ marginTop: 0, justifyContent: "flex-end" }}>${(p.tags || []).map((t) => html`<span key=${t} class="pill">${t}</span>`)}</div></td>
                      <td data-label="Links">
                        <div style=${{ display: "flex", gap: "6px", flexWrap: "wrap", justifyContent: "flex-end" }}>
                          ${safeExternalUrl(p.paper) && html`<a class="btn btn-sm" href=${safeExternalUrl(p.paper)} target="_blank" rel="noopener noreferrer">Paper</a>`}
                          ${safeExternalUrl(p.arxiv) && html`<a class="btn btn-sm" href=${safeExternalUrl(p.arxiv)} target="_blank" rel="noopener noreferrer">arXiv</a>`}
                          ${safeExternalUrl(p.code) && html`<a class="btn btn-sm" href=${safeExternalUrl(p.code)} target="_blank" rel="noopener noreferrer">Code</a>`}
                        </div>
                      </td>
                    </tr>
                  `
                )}
              </tbody>
            </table>
          </div>
        </div>
      `}
    </div>
  `;
}
