import { api } from "/api.js";
import { DocxReportCard, DropZone, isDocxPreview, VerdictPill } from "/components/Shared.js";

const { React, htm } = window;
const html = htm.bind(React.createElement);
const { useState, useEffect } = React;

const VIEWS = [
  { id: "match_vectors", label: "Matched Vectors" },
  { id: "heatmap_overlay", label: "Heatmap Overlay" },
  { id: "annotated_regions", label: "Annotated Bounding Regions" },
  { id: "heatmap_only", label: "Density Map" },
];

export function CopyMoveStudio({ samples, handoff, onScanDone }) {
  const [file, setFile] = useState(null);
  const [sampleName, setSampleName] = useState("");
  const [previewUrl, setPreviewUrl] = useState("");
  const [nfeatures, setNfeatures] = useState(4000);
  const [minDist, setMinDist] = useState(32);
  const [minCluster, setMinCluster] = useState(5);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);
  const [activeView, setActiveView] = useState("match_vectors");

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

  const runDetect = async () => {
    if (!file && !sampleName) {
      setError("Upload an image or pick a bundled copy-move test image.");
      return;
    }
    setLoading(true);
    setError("");
    try {
      const fd = new FormData();
      if (file) fd.append("file", file);
      else fd.append("sample_name", sampleName);
      fd.append("nfeatures", String(nfeatures));
      fd.append("min_distance", String(minDist));
      fd.append("min_cluster", String(minCluster));
      const res = await api.detectCopyMove(fd);
      setResult(res);
      onScanDone();
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  return html`
    <div class="grid-sidebar">
      <div class="card">
        <div class="card-title">
          <span>Copy-Move Parameters</span>
          <span class="pill">ORB + Clustering</span>
        </div>

        <${DropZone}
          label="Upload document, .docx, or photo"
          previewUrl=${previewUrl}
          docxName=${isDocxPreview(previewUrl, file, sampleName)}
          onFile=${handleFile}
        />

        ${((samples.copy_move || []).length > 0 || (samples.documents || []).length > 0) && html`
          <div style=${{ marginTop: "12px" }}>
            <div style=${{ fontSize: "11.5px", color: "var(--muted)", fontWeight: 600 }}>Bundled Copy-Move & DOCX Samples:</div>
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

        <label class="field-label">ORB Keypoints Budget: <span class="mono">${nfeatures}</span></label>
        <input type="range" min="1500" max="6000" step="500" value=${nfeatures} onInput=${(e) => setNfeatures(Number(e.target.value))} />

        <label class="field-label">Min Spatial Separation (px): <span class="mono">${minDist}</span></label>
        <input type="range" min="15" max="80" value=${minDist} onInput=${(e) => setMinDist(Number(e.target.value))} />

        <label class="field-label">Min Displacement Cluster Pairs: <span class="mono">${minCluster}</span></label>
        <input type="range" min="3" max="15" value=${minCluster} onInput=${(e) => setMinCluster(Number(e.target.value))} />

        ${error && html`<div class="alert alert-bad" style=${{ marginTop: "12px" }}>${error}</div>`}

        <button class="btn btn-primary btn-full" style=${{ marginTop: "14px" }} disabled=${loading} onClick=${runDetect}>
          ${loading ? "Matching Descriptors..." : "Detect Copy-Move Forgery"}
        </button>
      </div>

      <div style=${{ display: "flex", flexDirection: "column", gap: "18px" }}>
        ${!result
          ? html`
              <div class="card" style=${{ padding: "36px 24px", textAlign: "center", color: "var(--muted)" }}>
                Select <span class="mono">cheque22.png</span> or <span class="mono">Test-2.png</span> (or upload your own document) to combine <strong>DocAuth ORB+RANSAC</strong> homography matching with <strong>Document-Tampering-Detection (dx, dy)</strong> displacement clustering.
              </div>
            `
          : html`
              <div class="grid-4">
                <div class="kpi-card">
                  <div class="kpi-label">Copy-Move Verdict</div>
                  <div style=${{ marginTop: "8px" }}><${VerdictPill} verdict=${result.verdict} /></div>
                  <div class="kpi-sub" style=${{ marginTop: "8px" }}>Risk Score: <strong class="mono">${result.risk_score}%</strong></div>
                </div>
                <div class="kpi-card">
                  <div class="kpi-label">RANSAC Homography</div>
                  <div class="kpi-value" style=${{ fontSize: "22px" }}>${result.orb_ransac.inliers} inliers</div>
                  <div class="kpi-sub">${result.orb_ransac.good_matches} cross-matches / ${result.orb_ransac.keypoints} KP</div>
                </div>
                <div class="kpi-card">
                  <div class="kpi-label">Displacement Clusters</div>
                  <div class="kpi-value" style=${{ fontSize: "22px" }}>${result.displacement_clustering.num_clusters}</div>
                  <div class="kpi-sub">Peak cluster: ${result.displacement_clustering.peak_cluster_size} pairs</div>
                </div>
                <div class="kpi-card">
                  <div class="kpi-label">Localized Regions</div>
                  <div class="kpi-value" style=${{ fontSize: "22px" }}>${result.detected_region_count}</div>
                  <div class="kpi-sub">Bounding clusters >= 100 px²</div>
                </div>
              </div>

              <${DocxReportCard} report=${result.docx_report} />

              <div class="card">
                <div class="card-title">
                  <span>Duplicated Region Localization</span>
                  <span class="mono" style=${{ fontSize: "11px" }}>Score ${result.combined_score}</span>
                </div>

                <div class="tabs">
                  ${VIEWS.map(
                    (v) => html`
                      <button
                        key=${v.id}
                        class=${"tab-btn " + (activeView === v.id ? "active" : "")}
                        onClick=${() => setActiveView(v.id)}
                      >
                        ${v.label}
                      </button>
                    `
                  )}
                </div>

                <div class="grid-2">
                  <div>
                    <div style=${{ fontSize: "11.5px", color: "var(--muted)", marginBottom: "6px", fontWeight: 600 }}>Original Document</div>
                    <div class="stage-img-box"><img src=${result.visuals.original} alt="Original" /></div>
                  </div>
                  <div>
                    <div style=${{ fontSize: "11.5px", color: "var(--muted)", marginBottom: "6px", fontWeight: 600 }}>
                      ${VIEWS.find((v) => v.id === activeView)?.label}
                    </div>
                    <div class="stage-img-box"><img src=${result.visuals[activeView]} alt=${activeView} /></div>
                  </div>
                </div>
              </div>

              ${(result.displacement_clustering.top_clusters || []).length > 0 && html`
                <div class="card">
                  <div class="card-title"><span>Dominant (dx, dy) Copy-Move Offset Vectors</span></div>
                  <div class="table-wrap table-wrap-cards">
                    <table class="responsive-table">
                      <thead>
                        <tr><th>#</th><th>Shift ΔX (px)</th><th>Shift ΔY (px)</th><th>Consistent Keypoint Pairs</th></tr>
                      </thead>
                      <tbody>
                        ${result.displacement_clustering.top_clusters.map(
                          (c, idx) => html`
                            <tr key=${idx} class="rt-row">
                              <td class="mono" data-label="#">${idx + 1}</td>
                              <td class="mono" data-label="Shift ΔX">${c.dx_px}</td>
                              <td class="mono" data-label="Shift ΔY">${c.dy_px}</td>
                              <td class="mono" data-label="Pairs"><strong>${c.pair_count}</strong></td>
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
