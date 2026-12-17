import { api, dataUrlToFile } from "/api.js";
import { DropZone, isDocxPreview, VerdictPill } from "/components/Shared.js";

const { React, htm } = window;
const html = htm.bind(React.createElement);
const { useState } = React;

const PERTURBATIONS = [
  { id: "print_scan", label: "Print & Scan (rotation + paper + moiré)", defaults: { rotation_deg: 2.0, paper_texture: 0.06, moire: 0.04, resample: 0.85 } },
  { id: "realistic_upload", label: "Realistic Messaging Upload", defaults: { downscale: 0.7, jpeg_quality: 60, blur_sigma: 0.8 } },
  { id: "jpeg_recompress", label: "JPEG Recompression", defaults: { quality: 45 } },
  { id: "downscale_upscale", label: "Downscale & Upscale Resampling", defaults: { scale: 0.5 } },
  { id: "gaussian_blur", label: "Gaussian Blur", defaults: { sigma: 1.2 } },
  { id: "motion_blur", label: "Motion Blur", defaults: { kernel: 7 } },
  { id: "brightness_contrast", label: "Brightness / Contrast Shift", defaults: { brightness: 0.25, contrast: 0.25 } },
  { id: "noise", label: "Sensor Gaussian + Poisson Noise", defaults: { gaussian_std: 12, poisson_scale: 0.03 } },
  { id: "screenshot", label: "Low-DPI Screenshot Re-render", defaults: { dpi: 72 } },
];

export function TamperLabStudio({ samples, onSendTo, onScanDone }) {
  const [mode, setMode] = useState("synth");
  const [seed, setSeed] = useState(42);
  const [manipType, setManipType] = useState("text_replace");
  const [jpegQ, setJpegQ] = useState(82);
  const [synthFile, setSynthFile] = useState(null);
  const [synthPreview, setSynthPreview] = useState("");
  const [synthRes, setSynthRes] = useState(null);

  const [pertFile, setPertFile] = useState(null);
  const [pertSample, setPertSample] = useState("");
  const [pertPreview, setPertPreview] = useState("");
  const [pertOp, setPertOp] = useState("print_scan");
  const [pertSeverity, setPertSeverity] = useState(1.0);
  const [pertRes, setPertRes] = useState(null);

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const runSynthesize = async () => {
    setLoading(true);
    setError("");
    try {
      const fd = new FormData();
      if (synthFile) fd.append("file", synthFile);
      fd.append("seed", String(seed));
      fd.append("manip_type", manipType);
      fd.append("jpeg_quality", String(jpegQ));
      const res = await api.synthesizeTamper(fd);
      setSynthRes(res);
      onScanDone();
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  const runPerturb = async () => {
    if (!pertFile && !pertSample) {
      setError("Upload an image or select a bundled sample for perturbation stress testing.");
      return;
    }
    setLoading(true);
    setError("");
    try {
      const opDef = PERTURBATIONS.find((p) => p.id === pertOp);
      const scaled = { ...(opDef?.defaults || {}) };
      if (pertOp === "jpeg_recompress") scaled.quality = Math.max(20, Math.round(95 - pertSeverity * 35));
      if (pertOp === "downscale_upscale") scaled.scale = Math.max(0.25, Number((1.0 - pertSeverity * 0.35).toFixed(2)));
      if (pertOp === "gaussian_blur") scaled.sigma = Number((0.6 * pertSeverity).toFixed(2));
      if (pertOp === "print_scan") {
        scaled.rotation_deg = Number((1.5 * pertSeverity).toFixed(2));
        scaled.paper_texture = Number((0.05 * pertSeverity).toFixed(3));
        scaled.moire = Number((0.03 * pertSeverity).toFixed(3));
        scaled.resample = Number(Math.max(0.65, 1.0 - 0.12 * pertSeverity).toFixed(2));
      }

      const fd = new FormData();
      if (pertFile) fd.append("file", pertFile);
      else fd.append("sample_name", pertSample);
      fd.append("perturbation", pertOp);
      fd.append("params_json", JSON.stringify(scaled));
      const res = await api.perturbStress(fd);
      setPertRes(res);
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  const handoffTampered = async (targetTab) => {
    if (!synthRes) return;
    const f = await dataUrlToFile(synthRes.visuals.tampered, synthRes.filename || "synthetic_tamper.jpg");
    onSendTo(targetTab, f);
  };

  return html`
    <div style=${{ display: "flex", flexDirection: "column", gap: "18px" }}>
      <div class="tabs">
        <button class=${"tab-btn " + (mode === "synth" ? "active" : "")} onClick=${() => { setMode("synth"); setError(""); }}>
          Synthetic Forgery Generator (DocVerify)
        </button>
        <button class=${"tab-btn " + (mode === "perturb" ? "active" : "")} onClick=${() => { setMode("perturb"); setError(""); }}>
          9-Family Robustness Stress Simulator
        </button>
      </div>

      ${error && html`<div class="alert alert-bad">${error}</div>`}

      ${mode === "synth" && html`
        <div class="grid-sidebar">
          <div class="card">
            <div class="card-title"><span>Synthetic Tamper Generator</span></div>
            <p style=${{ fontSize: "12px", color: "var(--muted)", marginTop: 0 }}>
              Procedurally generates an authentic form/invoice (or uses your uploaded document), applies matched-history tampering, and outputs the ground-truth pixel mask + shortcut probe.
            </p>

            <label class="field-label">Tamper Operation</label>
            <select value=${manipType} onChange=${(e) => setManipType(e.target.value)}>
              <option value="text_replace">Text Replacement (Inpaint + Re-render)</option>
              <option value="copy_move">Copy-Move (Poisson / Alpha Clone)</option>
              <option value="splice">Cross-Document Splice</option>
              <option value="erasure">Erasure (Telea / Navier-Stokes Inpaint)</option>
            </select>

            <label class="field-label">Final Matched JPEG Quality: <span class="mono">q${jpegQ}</span></label>
            <input type="range" min="40" max="95" value=${jpegQ} onInput=${(e) => setJpegQ(Number(e.target.value))} />

            <label class="field-label">Generator Seed</label>
            <input type="number" value=${seed} onChange=${(e) => setSeed(Number(e.target.value) || 1)} />

            <div style=${{ marginTop: "12px" }}>
              <${DropZone}
                label="Optional: upload custom image or .docx"
                previewUrl=${synthPreview}
                docxName=${isDocxPreview(synthPreview, synthFile, "")}
                onFile=${(f) => { setSynthFile(f); setSynthPreview(URL.createObjectURL(f)); }}
              />
              ${synthFile && html`
                <button class="btn btn-sm" style=${{ marginTop: "8px" }} onClick=${() => { setSynthFile(null); setSynthPreview(""); }}>
                  Revert to Procedural Form
                </button>
              `}
            </div>

            <button class="btn btn-primary btn-full" style=${{ marginTop: "14px" }} disabled=${loading} onClick=${runSynthesize}>
              ${loading ? "Synthesizing..." : "Generate Synthetic Tampered Sample"}
            </button>
          </div>

          <div>
            ${!synthRes
              ? html`<div class="card" style=${{ padding: "36px", textAlign: "center", color: "var(--muted)" }}>Click <strong>Generate Synthetic Tampered Sample</strong> to create a paired authentic/tampered document with ground-truth mask and forensic signals.</div>`
              : html`
                  <div class="card" style=${{ marginBottom: "16px", display: "flex", flexWrap: "wrap", alignItems: "center", justifyContent: "space-between", gap: "12px" }}>
                    <div>
                      <span class="pill warn">${synthRes.manip_type}</span>
                      <span class="mono" style=${{ marginLeft: "10px", fontSize: "12.5px" }}>Tampered Area: ${synthRes.region_area_pct}% · ELA: ${synthRes.ela_score} · SRM: ${synthRes.srm_mean}</span>
                    </div>
                    <div class="control-row mobile-full">
                      <button class="btn btn-sm btn-primary mobile-full" onClick=${() => handoffTampered("forensics")}>Inspect in Document Forensics →</button>
                      <button class="btn btn-sm mobile-full" onClick=${() => handoffTampered("copy-move")}>Inspect in Copy-Move →</button>
                    </div>
                  </div>
                  <div class="grid-3">
                    <div class="card">
                      <div class="card-title"><span>Authentic Base</span></div>
                      <div class="stage-img-box"><img src=${synthRes.visuals.authentic} alt="Authentic" /></div>
                    </div>
                    <div class="card">
                      <div class="card-title"><span>Tampered (q${synthRes.final_jpeg_quality})</span></div>
                      <div class="stage-img-box"><img src=${synthRes.visuals.tampered} alt="Tampered" /></div>
                    </div>
                    <div class="card">
                      <div class="card-title"><span>GT Tamper Mask Overlay</span></div>
                      <div class="stage-img-box"><img src=${synthRes.visuals.gt_overlay} alt="GT Overlay" /></div>
                    </div>
                  </div>
                `}
          </div>
        </div>
      `}

      ${mode === "perturb" && html`
        <div class="grid-sidebar">
          <div class="card">
            <div class="card-title"><span>Perturbation Controls</span></div>
            <${DropZone}
              label="Upload image or .docx to stress-test"
              previewUrl=${pertPreview}
              docxName=${isDocxPreview(pertPreview, pertFile, pertSample)}
              onFile=${(f) => { setPertFile(f); setPertSample(""); setPertPreview(URL.createObjectURL(f)); }}
            />
            ${((samples.copy_move || []).length > 0 || (samples.documents || []).length > 0) && html`
              <div class="chip-row" style=${{ marginTop: "10px" }}>
                ${[...(samples.copy_move || []), ...(samples.documents || [])].map(
                  (s) => html`
                    <button
                      key=${s.name}
                      class="chip"
                      style=${pertSample === s.name ? { borderColor: "var(--accent)", color: "var(--text)" } : {}}
                      onClick=${() => { setPertFile(null); setPertSample(s.name); setPertPreview(s.url); }}
                    >
                      ${s.name}
                    </button>
                  `
                )}
              </div>
            `}
            <label class="field-label">Perturbation Family</label>
            <select value=${pertOp} onChange=${(e) => setPertOp(e.target.value)}>
              ${PERTURBATIONS.map((p) => html`<option key=${p.id} value=${p.id}>${p.label}</option>`)}
            </select>

            <label class="field-label">Severity Multiplier: <span class="mono">${pertSeverity.toFixed(1)}x</span></label>
            <input type="range" min="0.5" max="2.0" step="0.1" value=${pertSeverity} onInput=${(e) => setPertSeverity(Number(e.target.value))} />

            <button class="btn btn-primary btn-full" style=${{ marginTop: "14px" }} disabled=${loading} onClick=${runPerturb}>
              ${loading ? "Applying Degradation..." : "Run Robustness Stress Test"}
            </button>
          </div>

          <div>
            ${!pertRes
              ? html`<div class="card" style=${{ padding: "36px", textAlign: "center", color: "var(--muted)" }}>Test how real-world degradations (<span class="mono">print_scan</span>, <span class="mono">realistic_upload</span>, <span class="mono">jpeg_recompress</span>) destroy ELA, SRM, and 8x8 JPEG blockiness.</div>`
              : html`
                  <div class="grid-4" style=${{ marginBottom: "16px" }}>
                    <div class="kpi-card">
                      <div class="kpi-label">Gate Before → After</div>
                      <div style=${{ marginTop: "8px", display: "flex", gap: "6px", flexWrap: "wrap" }}>
                        <${VerdictPill} verdict=${pertRes.before.gate.verdict} />
                        <span>→</span>
                        <${VerdictPill} verdict=${pertRes.after.gate.verdict} />
                      </div>
                    </div>
                    <div class="kpi-card">
                      <div class="kpi-label">ELA Δ</div>
                      <div class="kpi-value" style=${{ fontSize: "21px" }}>${pertRes.deltas.ela_score_delta >= 0 ? "+" : ""}${pertRes.deltas.ela_score_delta}</div>
                      <div class="kpi-sub">p99 Δ ${pertRes.deltas.ela_p99_delta}</div>
                    </div>
                    <div class="kpi-card">
                      <div class="kpi-label">SRM Mean Δ</div>
                      <div class="kpi-value" style=${{ fontSize: "21px" }}>${pertRes.deltas.srm_mean_delta >= 0 ? "+" : ""}${pertRes.deltas.srm_mean_delta}</div>
                      <div class="kpi-sub">Noise residual shift</div>
                    </div>
                    <div class="kpi-card">
                      <div class="kpi-label">8x8 Blockiness Δ</div>
                      <div class="kpi-value" style=${{ fontSize: "21px" }}>${pertRes.deltas.blockiness_delta >= 0 ? "+" : ""}${pertRes.deltas.blockiness_delta}</div>
                      <div class="kpi-sub">Grid integrity</div>
                    </div>
                  </div>
                  <div class="grid-2">
                    <div class="card">
                      <div class="card-title"><span>Original vs Perturbed (${pertRes.perturbation})</span></div>
                      <div class="grid-2">
                        <div class="stage-img-box"><img src=${pertRes.visuals.original} alt="Before" /></div>
                        <div class="stage-img-box"><img src=${pertRes.visuals.perturbed} alt="After" /></div>
                      </div>
                    </div>
                    <div class="card">
                      <div class="card-title"><span>ELA Degradation (Before vs After)</span></div>
                      <div class="grid-2">
                        <div class="stage-img-box"><img src=${pertRes.visuals.ela_before} alt="ELA before" /></div>
                        <div class="stage-img-box"><img src=${pertRes.visuals.ela_after} alt="ELA after" /></div>
                      </div>
                    </div>
                  </div>
                `}
          </div>
        </div>
      `}
    </div>
  `;
}
