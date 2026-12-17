import { api, verdictTone } from "/api.js";
import { CircularGauge, DocxReportCard, DropZone, isDocxPreview, VerdictPill } from "/components/Shared.js";

const { React, htm } = window;
const html = htm.bind(React.createElement);
const { useState, useEffect } = React;

export function AiDetectorStudio({ samples, handoff, onScanDone }) {
  const [file, setFile] = useState(null);
  const [sampleName, setSampleName] = useState("");
  const [previewUrl, setPreviewUrl] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);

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

  const runDetect = async () => {
    if (!file && !sampleName) {
      setError("Please upload an image or choose a sample.");
      return;
    }
    setLoading(true);
    setError("");
    try {
      const fd = new FormData();
      if (file) fd.append("file", file);
      else fd.append("sample_name", sampleName);
      fd.append("include_cloud", "false");
      const res = await api.detectAiImage(fd);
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
          <span>AI Media Inspection</span>
          <span class="pill">VerifAI Metadata Only</span>
        </div>

        <${DropZone}
          label="Upload image or .docx for EXIF & C2PA metadata check"
          previewUrl=${previewUrl}
          docxName=${isDocxPreview(previewUrl, file, sampleName)}
          onFile=${handleFile}
        />

        ${((samples.copy_move || []).length > 0 || (samples.documents || []).length > 0) && html`
          <div style=${{ marginTop: "12px" }}>
            <div style=${{ fontSize: "11.5px", color: "var(--muted)", fontWeight: 600 }}>Quick Test Samples:</div>
            <div class="chip-row">
              ${[...(samples.copy_move || []), ...(samples.documents || [])].map(
                (s) => html`
                  <button
                    key=${s.name}
                    class="chip"
                    style=${sampleName === s.name ? { borderColor: "var(--accent)", color: "var(--text)" } : {}}
                    onClick=${() => { setFile(null); setSampleName(s.name); setPreviewUrl(s.url); }}
                  >
                    ${s.name}
                  </button>
                `
              )}
            </div>
          </div>
        `}

        ${error && html`<div class="alert alert-bad" style=${{ marginTop: "12px" }}>${error}</div>`}

        <button class="btn btn-primary btn-full" style=${{ marginTop: "14px" }} disabled=${loading} onClick=${runDetect}>
          ${loading ? "Analyzing EXIF, C2PA & Entropy..." : "Analyze Metadata, EXIF & C2PA"}
        </button>
      </div>

      <div style=${{ display: "flex", flexDirection: "column", gap: "18px" }}>
        ${!result
          ? html`
              <div class="card" style=${{ padding: "36px 24px", textAlign: "center", color: "var(--muted)" }}>
                Upload any image or <span class="mono">.docx</span> to run <strong>Metadata, EXIF & C2PA Analyzer (VerifAI)</strong> — inspecting camera EXIF headers, C2PA credentials, SynthID / ChatGPT / Gemini / Midjourney / SDXL / ComfyUI markers, and byte Shannon entropy.
              </div>
            `
          : html`
              <div class="card" style=${{ display: "flex", alignItems: "center", justifyContent: "space-between", flexWrap: "wrap", gap: "20px" }}>
                <div style=${{ display: "flex", alignItems: "center", gap: "18px", flexWrap: "wrap" }}>
                  <${CircularGauge} value=${result.confidence} label="Confidence" tone=${verdictTone(result.verdict)} />
                  <div style=${{ minWidth: 0, flex: "1 1 180px" }}>
                    <div style=${{ display: "flex", alignItems: "center", flexWrap: "wrap", gap: "10px", marginBottom: "6px" }}>
                      <span style=${{ fontSize: "20px", fontWeight: 800 }}>${result.verdict_label}</span>
                      <span class="pill">${result.consensusLevel}</span>
                    </div>
                    <div style=${{ fontSize: "13px", color: "var(--muted)" }}>
                      Metadata Score: <strong class="mono">${result.combinedAiScore}% AI</strong> vs <strong class="mono">${result.combinedHumanScore}% Real</strong>
                    </div>
                    <div style=${{ fontSize: "12px", color: "var(--muted2)", marginTop: "4px" }}>
                      Engine: Metadata, EXIF & C2PA Analyzer (VerifAI) · ${result.analysisTimeMs} ms
                    </div>
                  </div>
                </div>
              </div>

              <div class="grid-2">
                <div class="card">
                  <div class="card-title"><span>Active Analyzer</span></div>
                  <div style=${{ display: "flex", flexDirection: "column", gap: "12px" }}>
                    ${result.models.map(
                      (m) => html`
                        <div key=${m.modelId} style=${{ padding: "12px 14px", borderRadius: "10px", border: "1px solid var(--line)" }}>
                          <div style=${{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "8px", marginBottom: "6px" }}>
                            <div>
                              <div style=${{ fontWeight: 700, fontSize: "13.5px" }}>${m.model}</div>
                              <div style=${{ fontSize: "11px", color: "var(--muted2)" }}>${m.architecture}</div>
                            </div>
                            <${VerdictPill} verdict=${m.verdict === "ai" ? `${m.aiScore}% AI` : `${m.humanScore}% Real`} />
                          </div>
                          <div class="bar-track" style=${{ marginTop: "8px" }}>
                            <div
                              class="bar-fill"
                              style=${{
                                width: `${m.aiScore}%`,
                                background: m.verdict === "ai" ? "var(--bad)" : "var(--good)",
                              }}
                            ></div>
                          </div>
                          <div style=${{ fontSize: "12px", color: "var(--muted)", marginTop: "8px" }}>${m.details}</div>
                        </div>
                      `
                    )}
                  </div>
                </div>

                <div class="card">
                  <div class="card-title"><span>File Metadata, EXIF & C2PA Telemetry</span></div>
                  <div style=${{ fontSize: "12.5px", display: "flex", flexDirection: "column", gap: "8px" }}>
                    <div>Entropy: <strong class="mono">${result.metadata.entropy} bits/byte</strong></div>
                    <div>Format: <strong class="mono">${result.meta.format} (${result.meta.width}x${result.meta.height})</strong></div>
                    <div class="chip-row" style=${{ marginTop: "2px" }}>
                      <span class=${"pill " + (result.metadata.verified_camera ? "good" : "")}>
                        Camera EXIF: ${result.metadata.verified_camera ? "Verified" : "Not Found"}
                      </span>
                      <span class=${"pill " + (result.metadata.explicit_ai_marker ? "bad" : "good")}>
                        AI Marker: ${result.metadata.explicit_ai_marker ? "Detected" : "None"}
                      </span>
                    </div>
                    <hr style=${{ border: 0, borderTop: "1px solid var(--line)", margin: "4px 0" }} />
                    ${(result.metadata.signals || []).map((sig, i) => html`<div key=${i} style=${{ color: "var(--muted)" }}>• ${sig}</div>`)}
                  </div>
                </div>
              </div>

              <${DocxReportCard} report=${result.docx_report} />

              ${result.visuals?.original && html`
                <div class="card">
                  <div class="card-title"><span>Analyzed Asset Preview</span></div>
                  <div class="stage-img-box"><img src=${result.visuals.original} alt="Analyzed Asset" /></div>
                </div>
              `}
            `}
      </div>
    </div>
  `;
}
