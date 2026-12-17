import { api, verdictTone } from "/api.js";
import { CircularGauge, DropZone, isDocxPreview, VerdictPill } from "/components/Shared.js";

const { React, htm } = window;
const html = htm.bind(React.createElement);
const { useState, useEffect } = React;

export function SignatureStudio({ samples, onScanDone }) {
  const writers = samples.signature_writers || [];
  const [selectedWriter, setSelectedWriter] = useState("");
  const [refFile, setRefFile] = useState(null);
  const [qryFile, setQryFile] = useState(null);
  const [refSample, setRefSample] = useState("");
  const [qrySample, setQrySample] = useState("");
  const [refPreview, setRefPreview] = useState("");
  const [qryPreview, setQryPreview] = useState("");
  const [threshold, setThreshold] = useState(72);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);

  useEffect(() => {
    if (writers.length && !selectedWriter) {
      const def = writers.find((w) => w.id === "test/021") || writers[0];
      setSelectedWriter(def.id);
    }
  }, [writers, selectedWriter]);

  const activeWriter = writers.find((w) => w.id === selectedWriter);

  const pickPair = (mode) => {
    if (!activeWriter) return;
    const g1 = activeWriter.genuine[0];
    const g2 = activeWriter.genuine[1] || g1;
    const f1 = activeWriter.forged[0];
    if (g1) {
      const rp = `${activeWriter.id}/${g1}`;
      setRefFile(null);
      setRefSample(rp);
      setRefPreview(`/api/samples/signature/${rp}`);
    }
    const q = mode === "genuine" ? g2 : (f1 || g2);
    if (q) {
      const qp = `${activeWriter.id}/${q}`;
      setQryFile(null);
      setQrySample(qp);
      setQryPreview(`/api/samples/signature/${qp}`);
    }
    setResult(null);
    setError("");
  };

  const runVerify = async () => {
    if ((!refFile && !refSample) || (!qryFile && !qrySample)) {
      setError("Please provide both a Reference signature and a Query signature (upload or pick a preset pair).");
      return;
    }
    setLoading(true);
    setError("");
    try {
      const fd = new FormData();
      if (refFile) fd.append("reference_file", refFile);
      else fd.append("reference_sample", refSample);
      if (qryFile) fd.append("query_file", qryFile);
      else fd.append("query_sample", qrySample);
      fd.append("threshold", String(threshold / 100));
      const res = await api.verifySignature(fd);
      setResult(res);
      onScanDone();
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  return html`
    <div style=${{ display: "flex", flexDirection: "column", gap: "18px" }}>
      <div class="card">
        <div class="card-title">
          <span>Bundled SigComp Writer Explorer (DocAuth-master Dataset)</span>
          <span class="mono" style=${{ fontSize: "11px" }}>${writers.length} Writer Sets</span>
        </div>

        <div class="control-row">
          <div class="control-search">
            <select value=${selectedWriter} onChange=${(e) => setSelectedWriter(e.target.value)}>
              ${writers.map((w) => html`<option key=${w.id} value=${w.id}>${w.id} (${w.genuine.length} genuine, ${w.forged.length} forged)</option>`)}
            </select>
          </div>
          <button class="btn mobile-full" onClick=${() => pickPair("genuine")}>Load Genuine Pair</button>
          <button class="btn mobile-full" onClick=${() => pickPair("forged")}>Load Forged Pair</button>
        </div>

        ${activeWriter && html`
          <div class="grid-2" style=${{ marginTop: "12px" }}>
            <div>
              <div style=${{ fontSize: "11px", color: "var(--muted)", fontWeight: 600 }}>Pick Reference Signature:</div>
              <div class="chip-row">
                ${[...activeWriter.genuine.slice(0, 4), ...activeWriter.forged.slice(0, 3)].map((fn) => {
                  const p = `${activeWriter.id}/${fn}`;
                  return html`
                    <button
                      key=${p}
                      class="chip"
                      style=${refSample === p ? { borderColor: "var(--accent)", color: "var(--text)" } : {}}
                      onClick=${() => { setRefFile(null); setRefSample(p); setRefPreview(`/api/samples/signature/${p}`); }}
                    >
                      ${fn}
                    </button>
                  `;
                })}
              </div>
            </div>
            <div>
              <div style=${{ fontSize: "11px", color: "var(--muted)", fontWeight: 600 }}>Pick Query Signature:</div>
              <div class="chip-row">
                ${[...activeWriter.genuine.slice(0, 4), ...activeWriter.forged.slice(0, 4)].map((fn) => {
                  const p = `${activeWriter.id}/${fn}`;
                  return html`
                    <button
                      key=${p}
                      class="chip"
                      style=${qrySample === p ? { borderColor: "var(--accent2)", color: "var(--text)" } : {}}
                      onClick=${() => { setQryFile(null); setQrySample(p); setQryPreview(`/api/samples/signature/${p}`); }}
                    >
                      ${fn}
                    </button>
                  `;
                })}
              </div>
            </div>
          </div>
        `}
      </div>

      <div class="grid-2">
        <div class="card">
          <div class="card-title"><span>Reference Signature (Genuine Anchor)</span></div>
          <${DropZone}
            label="Upload Reference Signature (image or .docx)"
            previewUrl=${refPreview}
            docxName=${isDocxPreview(refPreview, refFile, refSample)}
            onFile=${(f) => { setRefFile(f); setRefSample(""); setRefPreview(URL.createObjectURL(f)); }}
          />
        </div>
        <div class="card">
          <div class="card-title"><span>Query Signature (Candidate)</span></div>
          <${DropZone}
            label="Upload Query Signature (image or .docx)"
            previewUrl=${qryPreview}
            docxName=${isDocxPreview(qryPreview, qryFile, qrySample)}
            onFile=${(f) => { setQryFile(f); setQrySample(""); setQryPreview(URL.createObjectURL(f)); }}
          />
        </div>
      </div>

      <div class="card control-row" style=${{ justifyContent: "space-between", gap: "16px" }}>
        <div class="control-search">
          <label class="field-label" style=${{ marginTop: 0 }}>Match Threshold: <span class="mono">${threshold}%</span></label>
          <input type="range" min="50" max="90" value=${threshold} onInput=${(e) => setThreshold(Number(e.target.value))} />
        </div>
        <button class="btn btn-primary mobile-full" style=${{ minWidth: "220px" }} disabled=${loading} onClick=${runVerify}>
          ${loading ? "Computing Siamese Similarity..." : "Verify Signatures"}
        </button>
      </div>

      ${error && html`<div class="alert alert-bad">${error}</div>`}

      ${result && html`
        <div class="grid-2">
          <div class="card" style=${{ display: "flex", alignItems: "center", gap: "22px", flexWrap: "wrap" }}>
            <${CircularGauge} value=${result.confidence} label="Similarity" tone=${verdictTone(result.verdict)} />
            <div style=${{ flex: 1, minWidth: "200px" }}>
              <div style=${{ display: "flex", alignItems: "center", gap: "10px", marginBottom: "8px" }}>
                <span style=${{ fontSize: "19px", fontWeight: 800 }}>Verdict:</span>
                <${VerdictPill} verdict=${result.verdict} />
              </div>
              <div style=${{ fontSize: "12.5px", color: "var(--muted)", marginBottom: "10px" }}>
                Model: <strong>${result.model}</strong> · Threshold: <span class="mono">${result.threshold}%</span>
              </div>
              <div class="grid-2" style=${{ gap: "8px", fontSize: "12px" }}>
                <div>Deep Cosine: <strong class="mono">${result.metrics.deep_cosine_similarity}</strong></div>
                <div>Ink IoU: <strong class="mono">${result.metrics.ink_overlap_iou}</strong></div>
                <div>Aspect Ratio Sim: <strong class="mono">${result.metrics.aspect_ratio_similarity}</strong></div>
                <div>Hu Moments Sim: <strong class="mono">${result.metrics.hu_moment_similarity}</strong></div>
                <div>Stroke Ratio: <strong class="mono">${result.metrics.stroke_width_consistency}</strong></div>
                <div>Stroke Widths: <strong class="mono">${result.metrics.ref_stroke_px} vs ${result.metrics.qry_stroke_px}px</strong></div>
              </div>
            </div>
          </div>

          <div class="card">
            <div class="card-title">
              <span>Aligned Ink Overlap Map</span>
              <span style=${{ fontSize: "11px" }}>Cyan=Ref · Magenta=Query · Mint=Overlap</span>
            </div>
            <div class="stage-img-box" style=${{ minHeight: "190px" }}>
              <img src=${result.visuals.aligned_diff} alt="Aligned ink overlay" />
            </div>
          </div>
        </div>
      `}
    </div>
  `;
}
