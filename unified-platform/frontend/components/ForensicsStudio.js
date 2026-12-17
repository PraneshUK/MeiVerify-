import { api } from "/api.js";
import { DocxReportCard, DropZone, isDocxPreview, VerdictPill } from "/components/Shared.js";

const { React, htm } = window;
const html = htm.bind(React.createElement);
const { useState, useEffect } = React;

const VIEW_TABS = [
  { id: "ela_overlay", label: "ELA Overlay" },
  { id: "ela", label: "ELA Raw" },
  { id: "srm_combined", label: "SRM Noise Residuals" },
  { id: "wavelet_heatmap", label: "Wavelet DWT" },
  { id: "attribution_overlay", label: "Text Style & Tamper Boxes" },
  { id: "edge_canny", label: "Canny Edges" },
  { id: "edge_sobel", label: "Sobel" },
  { id: "edge_laplacian", label: "Laplacian" },
  { id: "edge_prewitt_x", label: "Prewitt X" },
  { id: "edge_prewitt_y", label: "Prewitt Y" },
];

export function ForensicsStudio({ samples, handoff, onScanDone }) {
  const [file, setFile] = useState(null);
  const [sampleName, setSampleName] = useState("");
  const [previewUrl, setPreviewUrl] = useState("");
  const [elaQuality, setElaQuality] = useState(95);
  const [elaScale, setElaScale] = useState(15);
  const [waveletName, setWaveletName] = useState("db1");
  const [waveletLevel, setWaveletLevel] = useState(3);
  const [normalizeJpeg, setNormalizeJpeg] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);
  const [activeView, setActiveView] = useState("ela_overlay");

  useEffect(() => {
    if (handoff && handoff.file) {
      setFile(handoff.file);
      setSampleName("");
      setPreviewUrl(URL.createObjectURL(handoff.file));
      setResult(null);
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
      setError("Please upload an image or pick a bundled sample first.");
      return;
    }
    setLoading(true);
    setError("");
    try {
      const fd = new FormData();
      if (file) fd.append("file", file);
      else fd.append("sample_name", sampleName);
      fd.append("ela_quality", String(elaQuality));
      fd.append("ela_scale", String(elaScale));
      fd.append("wavelet_name", waveletName);
      fd.append("wavelet_level", String(waveletLevel));
      fd.append("normalize_jpeg", String(normalizeJpeg));
      const res = await api.analyzeForensics(fd);
      setResult(res);
      onScanDone();
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  const gate = result?.validity_gate;
  const attr = result?.attribution;

  return html`
    <div class="grid-sidebar">
      <div class="card">
        <div class="card-title">
          <span>Input & Forensic Controls</span>
          <span class="pill">Stage A+C</span>
        </div>

        <${DropZone}
          label="Upload document (.png/.jpg/.docx)"
          previewUrl=${previewUrl}
          docxName=${isDocxPreview(previewUrl, file, sampleName)}
          onFile=${handleFile}
        />

        ${((samples.copy_move || []).length > 0 || (samples.documents || []).length > 0) && html`
          <div style=${{ marginTop: "12px" }}>
            <div style=${{ fontSize: "11.5px", color: "var(--muted)", fontWeight: 600 }}>Bundled Document Samples:</div>
            <div class="chip-row">
              ${[...(samples.copy_move || []), ...(samples.documents || [])].map(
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

        <label class="field-label">ELA JPEG Re-compression Quality: <span class="mono">${elaQuality}</span></label>
        <input type="range" min="70" max="99" value=${elaQuality} onInput=${(e) => setElaQuality(Number(e.target.value))} />

        <label class="field-label">ELA Amplification Scale: <span class="mono">${elaScale}x</span></label>
        <input type="range" min="5" max="30" value=${elaScale} onInput=${(e) => setElaScale(Number(e.target.value))} />

        <div class="grid-2">
          <div>
            <label class="field-label">Wavelet Basis</label>
            <select value=${waveletName} onChange=${(e) => setWaveletName(e.target.value)}>
              <option value="db1">db1 (Haar)</option>
              <option value="db2">db2</option>
              <option value="db4">db4</option>
              <option value="sym4">sym4</option>
            </select>
          </div>
          <div>
            <label class="field-label">DWT Levels</label>
            <select value=${waveletLevel} onChange=${(e) => setWaveletLevel(Number(e.target.value))}>
              ${[1, 2, 3, 4, 5].map((lvl) => html`<option key=${lvl} value=${lvl}>Level ${lvl}</option>`)}
            </select>
          </div>
        </div>

        <label style=${{ display: "flex", alignItems: "center", gap: "8px", marginTop: "14px", fontSize: "12.5px", color: "var(--muted)", cursor: "pointer" }}>
          <input type="checkbox" checked=${normalizeJpeg} onChange=${(e) => setNormalizeJpeg(e.target.checked)} />
          <span>Pre-normalize JPEG at q=92 (strips page-wide QT confounds)</span>
        </label>

        ${error && html`<div class="alert alert-bad" style=${{ marginTop: "12px" }}>${error}</div>`}

        <button class="btn btn-primary btn-full" style=${{ marginTop: "14px" }} disabled=${loading} onClick=${runAnalysis}>
          ${loading ? "Running Multi-Signal Forensics..." : "Run Document Forensics"}
        </button>
      </div>

      <div style=${{ display: "flex", flexDirection: "column", gap: "18px" }}>
        ${!result
          ? html`
              <div class="card" style=${{ padding: "36px 24px", textAlign: "center", color: "var(--muted)" }}>
                Upload any document or choose a bundled sample (like <span class="mono">cheque22.png</span>) to run:
                <div class="chip-row" style=${{ justifyContent: "center", marginTop: "12px" }}>
                  <span class="pill">Error Level Analysis</span>
                  <span class="pill">3-Kernel Fridrich SRM</span>
                  <span class="pill">2D DWT Wavelet</span>
                  <span class="pill">5 Edge Operators</span>
                  <span class="pill">Forensic Validity Gate</span>
                  <span class="pill">Typography Style Outliers</span>
                </div>
              </div>
            `
          : html`
              <div class="grid-4">
                <div class="kpi-card">
                  <div class="kpi-label">Tamper Verdict</div>
                  <div style=${{ marginTop: "8px" }}><${VerdictPill} verdict=${result.verdict} /></div>
                  <div class="kpi-sub" style=${{ marginTop: "8px" }}>Risk: <strong class="mono">${result.risk_score}%</strong></div>
                </div>
                <div class="kpi-card">
                  <div class="kpi-label">Forensic Validity Gate</div>
                  <div style=${{ marginTop: "8px" }}><${VerdictPill} verdict=${gate.verdict} /></div>
                  <div class="kpi-sub" style=${{ marginTop: "8px" }}>Q~${gate.quality_est ?? "N/A"} · Block ${gate.blockiness}</div>
                </div>
                <div class="kpi-card">
                  <div class="kpi-label">ELA Intensity / p95</div>
                  <div class="kpi-value" style=${{ fontSize: "22px" }}>${result.ela_score.toFixed(4)}</div>
                  <div class="kpi-sub">p95=${result.ela_p95} · SRM=${result.srm_mean}</div>
                </div>
                <div class="kpi-card">
                  <div class="kpi-label">Token Attribution</div>
                  <div class="kpi-value" style=${{ fontSize: "22px" }}>${attr.flagged_count} / ${attr.token_count}</div>
                  <div class="kpi-sub">Median H=${attr.body_median_height_px}px · Stroke=${attr.body_median_stroke_px}px</div>
                </div>
              </div>

              ${(gate.reasons || []).length > 0 && html`
                <div class="alert" style=${{ background: "rgba(91, 140, 255, 0.08)", borderColor: "var(--line-strong)", color: "var(--text)" }}>
                  <strong>JPEG Compression Note (${gate.verdict}):</strong>
                  <ul style=${{ margin: "6px 0 0 18px", padding: 0, color: "var(--muted)" }}>
                    ${gate.reasons.map((r, i) => html`<li key=${i}>${r}</li>`)}
                  </ul>
                </div>
              `}

              <${DocxReportCard} report=${result.docx_report} />

              <div class="card">
                <div class="card-title">
                  <span>Multi-Signal Visual Forensics</span>
                  <span class="mono" style=${{ fontSize: "11px" }}>${result.wavelet_engine}</span>
                </div>

                <div class="tabs">
                  ${VIEW_TABS.map(
                    (t) => html`
                      <button
                        key=${t.id}
                        class=${"tab-btn " + (activeView === t.id ? "active" : "")}
                        onClick=${() => setActiveView(t.id)}
                      >
                        ${t.label}
                      </button>
                    `
                  )}
                </div>

                <div class="grid-2">
                  <div>
                    <div style=${{ fontSize: "11.5px", color: "var(--muted)", marginBottom: "6px", fontWeight: 600 }}>Original Input (${result.meta.width}x${result.meta.height})</div>
                    <div class="stage-img-box"><img src=${result.visuals.original} alt="Original" /></div>
                  </div>
                  <div>
                    <div style=${{ fontSize: "11.5px", color: "var(--muted)", marginBottom: "6px", fontWeight: 600 }}>
                      ${VIEW_TABS.find((t) => t.id === activeView)?.label}
                    </div>
                    <div class="stage-img-box"><img src=${result.visuals[activeView]} alt=${activeView} /></div>
                  </div>
                </div>
              </div>

              ${(attr.flagged_tokens || []).length > 0 && html`
                <div class="card">
                  <div class="card-title">
                    <span>Flagged Text Tokens (ELA/SRM + Stroke-Width Attribution)</span>
                    <span class="mono" style=${{ fontSize: "11px" }}>Top ${attr.flagged_tokens.length}</span>
                  </div>
                  <div class="table-wrap table-wrap-cards">
                    <table class="responsive-table">
                      <thead>
                        <tr>
                          <th>Box [x, y, w, h]</th>
                          <th>Reason</th>
                          <th>Forensic Max</th>
                          <th>Hot Pixel %</th>
                          <th>Stroke (px)</th>
                          <th>Style Outlier Ratio</th>
                        </tr>
                      </thead>
                      <tbody>
                        ${attr.flagged_tokens.map(
                          (tok, idx) => html`
                            <tr key=${idx} class="rt-row">
                              <td class="mono" data-label="Box">[${tok.box.join(", ")}]</td>
                              <td data-label="Reason"><span class=${"pill " + (tok.reason.includes("forensic") ? "bad" : "warn")}>${tok.reason}</span></td>
                              <td class="mono" data-label="Forensic Max">${tok.forensic_max}</td>
                              <td class="mono" data-label="Hot Pixel %">${(tok.hot_frac * 100).toFixed(1)}%</td>
                              <td class="mono" data-label="Stroke (px)">${tok.stroke}</td>
                              <td class="mono" data-label="Style Outlier">${tok.style_ratio}x</td>
                            </tr>
                          `
                        )}
                      </tbody>
                    </table>
                  </div>
                </div>
              `}
            `}
      </div>
    </div>
  `;
}
