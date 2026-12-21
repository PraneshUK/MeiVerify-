import { api, verdictTone } from "/api.js";
import { CircularGauge, DocxReportCard, DropZone, isDocxPreview, VerdictPill } from "/components/Shared.js";

const { React, htm } = window;
const html = htm.bind(React.createElement);
const { useState, useEffect } = React;

function GhostSweepChart({ sweep = [] }) {
  if (!sweep.length) return null;
  const w = 520;
  const h = 150;
  const padL = 42;
  const padR = 16;
  const padT = 14;
  const padB = 26;
  const iw = w - padL - padR;
  const ih = h - padT - padB;
  const maxZ = Math.max(3.5, ...sweep.map((s) => Number(s.outlier_z) || 0));

  const pts = sweep.map((s, idx) => {
    const x = padL + (sweep.length === 1 ? iw / 2 : (idx / (sweep.length - 1)) * iw);
    const y = padT + ih * (1 - Math.min(maxZ, Math.max(0, Number(s.outlier_z) || 0)) / maxZ);
    return { x, y, s };
  });
  const lineD = pts.map((p, i) => `${i === 0 ? "M" : "L"}${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ");

  return html`
    <svg viewBox=${`0 0 ${w} ${h}`} style=${{ width: "100%", height: "150px", display: "block" }}>
      ${[0, maxZ * 0.5, maxZ].map((v, i) => {
        const y = padT + ih * (1 - v / maxZ);
        return html`
          <g key=${i}>
            <line x1=${padL} y1=${y} x2=${w - padR} y2=${y} stroke="var(--line)" stroke-dasharray="3 3" />
            <text x=${padL - 8} y=${y + 4} text-anchor="end" fill="var(--muted2)" font-size="10" font-family="var(--font-mono)">${v.toFixed(1)}</text>
          </g>
        `;
      })}
      <path d=${lineD} fill="none" stroke="var(--accent)" stroke-width="2.3" />
      ${pts.map(
        (p) => html`
          <g key=${p.s.q}>
            <circle cx=${p.x} cy=${p.y} r="4" fill="var(--panel-solid)" stroke="var(--accent)" stroke-width="2">
              <title>${`Q${p.s.q}: outlier_z=${p.s.outlier_z}, mean_mse=${p.s.mean_mse}`}</title>
            </circle>
            <text x=${p.x} y=${h - 6} text-anchor="middle" fill="var(--muted)" font-size="10" font-family="var(--font-mono)">Q${p.s.q}</text>
          </g>
        `
      )}
    </svg>
  `;
}

export function CompTraceStudio({ samples, handoff, onScanDone }) {
  const [file, setFile] = useState(null);
  const [sampleName, setSampleName] = useState("");
  const [previewUrl, setPreviewUrl] = useState("");
  const [streamMode, setStreamMode] = useState("full");
  const [maskThreshold, setMaskThreshold] = useState(0.52);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);
  const [metaInfo, setMetaInfo] = useState(null);
  const [activeMap, setActiveMap] = useState("localization_overlay");

  useEffect(() => {
    api.comptraceMeta().then(setMetaInfo).catch(() => {});
  }, []);

  useEffect(() => {
    if (handoff && handoff.file) {
      setFile(handoff.file);
      setSampleName("");
      setPreviewUrl(URL.createObjectURL(handoff.file));
      setResult(null);
      setError("");
    }
  }, [handoff]);

  const handleFile = (f) => {
    setFile(f);
    setSampleName("");
    setPreviewUrl(URL.createObjectURL(f));
    setError("");
  };

  const pickSample = (s) => {
    setFile(null);
    setSampleName(s.name);
    setPreviewUrl(s.url);
    setError("");
  };

  const runAnalysis = async () => {
    if (!file && !sampleName) {
      setError("Upload an image/.docx or select a demo sample.");
      return;
    }
    setLoading(true);
    setError("");
    try {
      const fd = new FormData();
      if (file) fd.append("file", file);
      else fd.append("sample_name", sampleName);
      fd.append("stream_mode", streamMode);
      fd.append("mask_threshold", String(maskThreshold));
      const res = await api.analyzeCompTrace(fd);
      setResult(res);
      setActiveMap("localization_overlay");
      onScanDone();
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  const demoList = samples.comptrace || [];
  const docList = samples.documents || [];
  const cmQuick = (samples.copy_move || []).slice(0, 3);
  const docxName = isDocxPreview(previewUrl, file, sampleName);

  const mapTabs = [
    ["localization_overlay", "Splicing Overlay"],
    ["localization_heatmap", "Localization Heatmap"],
    ["binary_mask", "Binary Mask"],
    ["jpeg_ghost", "JPEG Ghost"],
    ["dct_anomaly", "8x8 DCT Anomaly"],
    ["bag_mismatch", "Grid Phase Mismatch"],
    ["original", "Original"],
  ];

  return html`
    <div class="grid-sidebar">
      <div class="card">
        <div class="card-title">
          <span>CompTrace Splicing Input</span>
          <span class="pill">RGB+DCT</span>
        </div>

        <${DropZone}
          label="Drop image or .docx to trace compression artifacts"
          previewUrl=${previewUrl}
          docxName=${docxName}
          onFile=${handleFile}
        />

        ${(demoList.length > 0 || cmQuick.length > 0 || docList.length > 0) && html`
          <div style=${{ marginTop: "12px" }}>
            <div style=${{ fontSize: "11.5px", color: "var(--muted)", fontWeight: 600 }}>Demo Samples:</div>
            <div class="chip-row">
              ${demoList.map(
                (s) => html`
                  <button
                    key=${s.name}
                    class="chip"
                    style=${sampleName === s.name ? { borderColor: "var(--accent)", color: "var(--text)" } : {}}
                    onClick=${() => pickSample(s)}
                  >
                    ${s.label}
                  </button>
                `
              )}
              ${cmQuick.map(
                (s) => html`
                  <button
                    key=${s.name}
                    class="chip"
                    style=${sampleName === s.name ? { borderColor: "var(--accent)", color: "var(--text)" } : {}}
                    onClick=${() => pickSample(s)}
                  >
                    ${s.name}
                  </button>
                `
              )}
              ${docList.map(
                (s) => html`
                  <button
                    key=${s.name}
                    class="chip"
                    style=${sampleName === s.name ? { borderColor: "var(--accent)", color: "var(--text)" } : {}}
                    onClick=${() => pickSample(s)}
                  >
                    ${s.name}
                  </button>
                `
              )}
            </div>
          </div>
        `}

        <label class="field-label">Analysis Stream</label>
        <select value=${streamMode} onChange=${(e) => setStreamMode(e.target.value)}>
          <option value="full">Dual-Stream (JPEG Ghost + 8x8 DCT + Grid Phase)</option>
          <option value="dct_only">DCT-Only Stream (8x8 DCT + Grid Phase)</option>
        </select>

        <label class="field-label">
          Localization Mask Threshold: <span class="mono">${maskThreshold.toFixed(2)}</span>
        </label>
        <input
          type="range"
          min="0.25"
          max="0.85"
          step="0.01"
          value=${maskThreshold}
          onChange=${(e) => setMaskThreshold(Number(e.target.value))}
          style=${{ width: "100%" }}
        />

        ${error && html`<div class="alert alert-bad" style=${{ marginTop: "12px" }}>${error}</div>`}

        <button class="btn btn-primary btn-full" style=${{ marginTop: "14px" }} disabled=${loading} onClick=${runAnalysis}>
          ${loading ? "Tracing 8x8 DCT & Grid Artifacts..." : "Run CompTrace Splicing Scan"}
        </button>
      </div>

      <div style=${{ display: "flex", flexDirection: "column", gap: "18px" }}>
        ${result && html`
          <div class="card">
            <div style=${{ display: "flex", alignItems: "center", justifyContent: "space-between", flexWrap: "wrap", gap: "20px" }}>
              <div style=${{ display: "flex", alignItems: "center", gap: "20px", flexWrap: "wrap" }}>
                <${CircularGauge} value=${result.risk_score} label="Splice Risk" tone=${verdictTone(result.verdict)} />
                <div>
                  <div style=${{ display: "flex", alignItems: "center", gap: "10px", marginBottom: "6px" }}>
                    <span style=${{ fontSize: "20px", fontWeight: 800 }}>${result.verdict}</span>
                    <${VerdictPill} verdict=${result.verdict} />
                  </div>
                  <div style=${{ fontSize: "12.5px", color: "var(--muted)" }}>
                    Engine: <strong>${result.mode}</strong>
                  </div>
                  <div class="chip-row" style=${{ marginTop: "8px" }}>
                    <span class="pill">Flagged Area: <strong class="mono">${result.tamper_area_pct}%</strong></span>
                    <span class="pill">Ghost Peak Z: <strong class="mono">${result.metrics.ghost_peak_z}</strong></span>
                    <span class="pill">Grid Mismatch: <strong class="mono">${(result.metrics.grid_mismatch_frac * 100).toFixed(1)}%</strong></span>
                    <span class="pill">DCT Comb: <strong class="mono">${result.metrics.dct_comb_score}</strong></span>
                    ${result.metrics.qtable_quality_est != null && html`
                      <span class="pill">Est. Quality: <strong class="mono">Q${result.metrics.qtable_quality_est}</strong></span>
                    `}
                  </div>
                </div>
              </div>
            </div>
          </div>

          ${result.docx_report && html`<${DocxReportCard} report=${result.docx_report} />`}

          <div class="card">
            <div class="card-title">
              <span>Splicing Localization & Compression Artifact Maps</span>
              <span class="mono" style=${{ fontSize: "11px" }}>
                ${result.meta?.width}x${result.meta?.height} ${result.meta?.format}
              </span>
            </div>
            <div class="tabs">
              ${mapTabs.map(
                ([key, label]) => html`
                  <button
                    key=${key}
                    class=${"tab-btn " + (activeMap === key ? "active" : "")}
                    onClick=${() => setActiveMap(key)}
                  >
                    ${label}
                  </button>
                `
              )}
            </div>
            <div class="stage-img-box" style=${{ minHeight: "260px" }}>
              <img src=${result.visuals[activeMap] || result.visuals.original} alt=${activeMap} />
            </div>
            ${(result.detected_regions || []).length > 0 && html`
              <div style=${{ marginTop: "12px" }}>
                <div style=${{ fontSize: "11.5px", color: "var(--muted)", fontWeight: 700, marginBottom: "6px" }}>
                  Candidate Spliced Regions (${result.detected_regions.length})
                </div>
                <div class="table-wrap table-wrap-cards">
                  <table class="responsive-table">
                    <thead>
                      <tr><th>Region (x, y, w, h)</th><th>Area %</th><th>Peak Score</th><th>Mean Score</th></tr>
                    </thead>
                    <tbody>
                      ${result.detected_regions.map(
                        (r, i) => html`
                          <tr key=${i} class="rt-row">
                            <td class="mono" data-label="Region">${r.box.join(", ")}</td>
                            <td class="mono" data-label="Area %">${r.area_pct}%</td>
                            <td class="mono" data-label="Peak Score"><strong>${r.peak_score}</strong></td>
                            <td class="mono" data-label="Mean Score">${r.mean_score}</td>
                          </tr>
                        `
                      )}
                    </tbody>
                  </table>
                </div>
              </div>
            `}
          </div>

          <div class="grid-2">
            <div class="card">
              <div class="card-title">
                <span>Multi-Quality JPEG Ghost Curve</span>
                <span class="mono" style=${{ fontSize: "11px" }}>Peak @ Q${result.metrics.best_ghost_q}</span>
              </div>
              <${GhostSweepChart} sweep=${result.ghost_sweep || []} />
              <div style=${{ fontSize: "11.5px", color: "var(--muted)", marginTop: "6px" }}>
                Sharp z-score peaks at a specific quality reveal patches saved under a different compression history than the background.
              </div>
            </div>

            <div class="card">
              <div class="card-title">
                <span>JPEG Quantization Tables (8x8)</span>
                <span class="pill">${result.qtables.is_jpeg ? (result.metrics.double_jpeg_detected ? "Double-JPEG Signal" : "Single-Table Profile") : "Non-JPEG"}</span>
              </div>
              <div style=${{ fontSize: "12px", color: "var(--muted)", marginBottom: "10px" }}>
                ${result.qtables.table_profile}
              </div>
              ${result.qtables.luma_heatmap_url
                ? html`
                    <div class="grid-2">
                      <div>
                        <div style=${{ fontSize: "11px", color: "var(--muted)", marginBottom: "4px", fontWeight: 600 }}>Luminance (Y)</div>
                        <div class="stage-img-box" style=${{ minHeight: "150px" }}>
                          <img src=${result.qtables.luma_heatmap_url} alt="Luma quantization table" />
                        </div>
                      </div>
                      ${result.qtables.chroma_heatmap_url && html`
                        <div>
                          <div style=${{ fontSize: "11px", color: "var(--muted)", marginBottom: "4px", fontWeight: 600 }}>Chrominance (CbCr)</div>
                          <div class="stage-img-box" style=${{ minHeight: "150px" }}>
                            <img src=${result.qtables.chroma_heatmap_url} alt="Chroma quantization table" />
                          </div>
                        </div>
                      `}
                    </div>
                  `
                : html`<div style=${{ padding: "22px", border: "1px solid var(--line)", borderRadius: "9px", color: "var(--muted)", textAlign: "center", fontSize: "12px" }}>No embedded JPEG quantization table (upload a JPEG to inspect 8x8 Y/CbCr quantization matrices).</div>`}
            </div>
          </div>
        `}

        <div class="card">
          <div class="card-title">
            <span>CompTrace-DCT Architecture & Indexed Training Protocol</span>
            <span class="mono" style=${{ fontSize: "11px" }}>
              ${metaInfo?.total_indexed_rows ? `${metaInfo.total_indexed_rows.toLocaleString()} Indexed Entries` : "HRNetV2-W48 Dual-Stream"}
            </span>
          </div>
          <div style=${{ fontSize: "12px", color: "var(--muted)", marginBottom: "10px" }}>
            ${metaInfo?.architecture || "Dual-Stream HRNetV2-W48 (RGB + 8x8 DCT Volume & Quantization Table)"}
            ${" · "}
            Weights status: <strong class="mono">${metaInfo?.checkpoints_installed ? "Trained Checkpoint Loaded" : "Training-Free Forensic Mode Active (drop .pth.tar in models/comptrace/)"}</strong>
          </div>
          <div class="table-wrap table-wrap-cards">
            <table class="responsive-table">
              <thead>
                <tr><th>Dataset Group</th><th>Indexed Entries</th></tr>
              </thead>
              <tbody>
                ${(metaInfo?.datasets || []).map(
                  (d) => html`
                    <tr key=${d.dataset} class="rt-row">
                      <td data-label="Dataset Group">${d.dataset}</td>
                      <td class="mono" data-label="Indexed Entries"><strong>${d.indexed_entries.toLocaleString()}</strong></td>
                    </tr>
                  `
                )}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  `;
}
