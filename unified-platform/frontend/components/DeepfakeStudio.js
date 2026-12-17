import { api, verdictTone } from "/api.js";
import { CircularGauge, DropZone, VerdictPill } from "/components/Shared.js";

const { React, htm } = window;
const html = htm.bind(React.createElement);
const { useState, useEffect } = React;

function FrameTimelineSvg({ perFrame = [] }) {
  if (!perFrame.length) return null;
  const w = 640;
  const h = 150;
  const padL = 36;
  const padR = 14;
  const padT = 14;
  const padB = 22;
  const iw = w - padL - padR;
  const ih = h - padT - padB;

  const srmPts = perFrame.map((f, idx) => {
    const x = padL + (perFrame.length === 1 ? iw / 2 : (idx / (perFrame.length - 1)) * iw);
    const val = Math.min(3.5, Math.max(0, f.srm_contrast || 0)) / 3.5;
    const y = padT + ih * (1 - val);
    return { x, y, f };
  });
  const srmD = srmPts.map((p, i) => `${i === 0 ? "M" : "L"}${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ");

  return html`
    <svg viewBox=${`0 0 ${w} ${h}`} style=${{ width: "100%", height: "150px", display: "block" }}>
      ${[0, 1.0, 2.0, 3.0].map((v) => {
        const y = padT + ih * (1 - v / 3.5);
        return html`
          <g key=${v}>
            <line x1=${padL} y1=${y} x2=${w - padR} y2=${y} stroke="var(--line)" stroke-dasharray="3 3" />
            <text x=${padL - 6} y=${y + 4} text-anchor="end" fill="var(--muted2)" font-size="10" font-family="var(--font-mono)">${v.toFixed(1)}</text>
          </g>
        `;
      })}
      <path d=${srmD} fill="none" stroke="var(--accent)" stroke-width="2.2" />
      ${srmPts.map(
        (p, idx) => html`
          <circle key=${idx} cx=${p.x} cy=${p.y} r="3.5" fill="var(--panel-solid)" stroke="var(--accent)" stroke-width="2">
            <title>${`Frame ${p.f.frame}: SRM=${p.f.srm_contrast}, Jitter=${p.f.temporal_jitter ?? 0}`}</title>
          </circle>
        `
      )}
    </svg>
  `;
}

export function DeepfakeStudio({ samples, onScanDone }) {
  const [file, setFile] = useState(null);
  const [sampleName, setSampleName] = useState("");
  const [previewUrl, setPreviewUrl] = useState("");
  const [isVideoPreview, setIsVideoPreview] = useState(false);
  const [videoNote, setVideoNote] = useState("");
  const [seqLen, setSeqLen] = useState(20);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);
  const [metaInfo, setMetaInfo] = useState(null);
  const [activeStrip, setActiveStrip] = useState("heatmaps");

  useEffect(() => {
    api.deepfakeMeta().then(setMetaInfo).catch(() => {});
  }, []);

  const handleFile = (f) => {
    setFile(f);
    setSampleName("");
    const url = URL.createObjectURL(f);
    setPreviewUrl(url);
    const isVid = String(f.type || "").startsWith("video/") || /\.(mp4|avi|mov|webm|mkv|gif)$/i.test(f.name || "");
    setIsVideoPreview(isVid);
    setVideoNote("");
    setError("");
  };

  const pickSample = (s) => {
    setFile(null);
    setSampleName(s.name);
    setPreviewUrl(s.url);
    setIsVideoPreview(true);
    setVideoNote("");
    setError("");
  };

  const runDetect = async () => {
    if (!file && !sampleName) {
      setError("Upload a video/face photo or choose a demo video sample.");
      return;
    }
    setLoading(true);
    setError("");
    try {
      const fd = new FormData();
      if (file) fd.append("file", file);
      else fd.append("sample_name", sampleName);
      fd.append("sequence_length", String(seqLen));
      const res = await api.detectDeepfake(fd);
      setResult(res);
      onScanDone();
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  const demoVideos = samples.deepfake_videos || [];

  return html`
    <div class="grid-sidebar">
      <div class="card">
        <div class="card-title">
          <span>Deepfake Video & Face Input</span>
          <span class="pill">ResNeXt50+LSTM</span>
        </div>

        <${DropZone}
          label="Upload video (.mp4/.avi/.mov) or face photo"
          previewUrl=${isVideoPreview ? "" : previewUrl}
          onFile=${handleFile}
          accept="video/*,image/*"
        />

        ${isVideoPreview && previewUrl && html`
          <div class="preview-box" style=${{ marginTop: "12px", background: "#060a14", flexDirection: "column", gap: "8px", padding: "8px" }}>
            <video
              key=${previewUrl}
              controls
              playsInline
              muted
              preload="metadata"
              onError=${() => setVideoNote("Browser cannot preview this video codec directly — click Run Deepfake Detection to decode frames on the server.")}
              style=${{ width: "100%", maxHeight: "240px", display: "block" }}
            >
              <source src=${previewUrl} />
            </video>
            <div class="mono" style=${{ fontSize: "11px", color: "var(--muted)" }}>
              Selected: ${file ? file.name : sampleName}
            </div>
            ${videoNote && html`<div style=${{ fontSize: "11px", color: "var(--warn)", textAlign: "center" }}>${videoNote}</div>`}
          </div>
        `}

        ${demoVideos.length > 0 && html`
          <div style=${{ marginTop: "12px" }}>
            <div style=${{ fontSize: "11.5px", color: "var(--muted)", fontWeight: 600 }}>Demo Portrait Videos:</div>
            <div class="chip-row">
              ${demoVideos.map(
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
            </div>
          </div>
        `}

        <label class="field-label">Sequence Frame Budget (ResNeXt+LSTM): <span class="mono">${seqLen} frames</span></label>
        <select value=${seqLen} onChange=${(e) => setSeqLen(Number(e.target.value))}>
          <option value="10">10 frames (Fast)</option>
          <option value="20">20 frames (Balanced)</option>
          <option value="40">40 frames (Thorough)</option>
          <option value="60">60 frames (Deep Sequence)</option>
        </select>

        ${error && html`<div class="alert alert-bad" style=${{ marginTop: "12px" }}>${error}</div>`}

        <button class="btn btn-primary btn-full" style=${{ marginTop: "14px" }} disabled=${loading} onClick=${runDetect}>
          ${loading ? "Extracting Faces & Analyzing..." : "Run Deepfake Detection"}
        </button>
      </div>

      <div style=${{ display: "flex", flexDirection: "column", gap: "18px" }}>
        ${result && html`
          <div class="card" style=${{ display: "flex", alignItems: "center", justifyContent: "space-between", flexWrap: "wrap", gap: "20px" }}>
            <div style=${{ display: "flex", alignItems: "center", gap: "20px", flexWrap: "wrap" }}>
              <${CircularGauge} value=${result.confidence} label=${result.verdict === "REAL" ? "Real Score" : "Fake Score"} tone=${verdictTone(result.verdict_label)} />
              <div>
                <div style=${{ display: "flex", alignItems: "center", gap: "10px", marginBottom: "6px" }}>
                  <span style=${{ fontSize: "20px", fontWeight: 800 }}>${result.verdict_label}</span>
                  <${VerdictPill} verdict=${result.verdict} />
                </div>
                <div style=${{ fontSize: "12.5px", color: "var(--muted)" }}>
                  Engine: <strong>${result.mode}</strong>
                </div>
                <div style=${{ fontSize: "12px", color: "var(--muted2)", marginTop: "4px" }}>
                  Faces detected: <strong class="mono">${result.faces_detected}/${result.sampled_frames}</strong> sampled frames
                  ${result.fps ? ` · ${result.fps} fps (${result.total_frames} total)` : ""}
                </div>
                ${result.faces_detected > 0 && html`
                  <div class="chip-row" style=${{ marginTop: "8px" }}>
                    <span class="pill">SRM Face/BG Contrast: <strong class="mono">${result.metrics.mean_srm_contrast}x</strong></span>
                    <span class="pill">NPR Face/BG: <strong class="mono">${result.metrics.mean_npr_contrast}x</strong></span>
                    <span class="pill">Temporal Jitter: <strong class="mono">${result.metrics.mean_temporal_jitter}</strong></span>
                  </div>
                `}
              </div>
            </div>
          </div>

          <div class="card">
            <div class="card-title">
              <span>Frame Splitting, Face Cropping & Forensic Heatmaps</span>
              <span class="mono" style=${{ fontSize: "11px" }}>${result.media_kind.toUpperCase()}</span>
            </div>

            <div class="tabs">
              <button class=${"tab-btn " + (activeStrip === "heatmaps" ? "active" : "")} onClick=${() => setActiveStrip("heatmaps")}>
                Face Forensic Heatmaps (${(result.visuals.heatmaps || []).length})
              </button>
              <button class=${"tab-btn " + (activeStrip === "face_cropped_frames" ? "active" : "")} onClick=${() => setActiveStrip("face_cropped_frames")}>
                Face-Cropped Frames (${(result.visuals.face_cropped_frames || []).length})
              </button>
              <button class=${"tab-btn " + (activeStrip === "preprocessed_frames" ? "active" : "")} onClick=${() => setActiveStrip("preprocessed_frames")}>
                Sampled Frames (${(result.visuals.preprocessed_frames || []).length})
              </button>
            </div>

            <div style=${{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(145px, 1fr))", gap: "10px" }}>
              ${(result.visuals[activeStrip] || []).map(
                (src, idx) => html`
                  <div key=${idx} style=${{ border: "1px solid var(--line)", borderRadius: "8px", overflow: "hidden", background: "#0a0f1d" }}>
                    <img src=${src} alt=${`Frame ${idx + 1}`} style=${{ width: "100%", height: "130px", objectFit: "cover", display: "block" }} />
                  </div>
                `
              )}
            </div>
          </div>

          ${(result.per_frame || []).length > 1 && html`
            <div class="card">
              <div class="card-title">
                <span>Per-Frame Face Boundary SRM Contrast Trajectory</span>
                <span class="mono" style=${{ fontSize: "11px" }}>1.0 = neutral background match</span>
              </div>
              <${FrameTimelineSvg} perFrame=${result.per_frame} />
            </div>
          `}
        `}

        <div class="card">
          <div class="card-title">
            <span>Deepfake Detection Architecture & Training Benchmarks</span>
            <span class="mono" style=${{ fontSize: "11px" }}>
              ${metaInfo?.dataset_labels_total ? `${metaInfo.dataset_labels_total.toLocaleString()} Labeled Videos` : "ResNeXt50 + LSTM"}
            </span>
          </div>
          <div style=${{ display: "flex", flexDirection: "column", gap: "14px" }}>
            <div class="stage-img-box" style=${{ minHeight: "180px", background: "#fff", padding: "8px" }}>
              <img src="/api/deepfake/architecture" alt="ResNeXt50 + LSTM System Architecture" />
            </div>
            <div class="table-wrap table-wrap-cards">
              <table class="responsive-table">
                <thead>
                  <tr><th>Model Checkpoint</th><th>Frames</th><th>Acc (%)</th></tr>
                </thead>
                <tbody>
                  ${(metaInfo?.benchmarks || []).map(
                    (b) => html`
                      <tr key=${b.model} class="rt-row">
                        <td class="mono" data-label="Checkpoint" style=${{ fontSize: "11px" }}>${b.model}</td>
                        <td class="mono" data-label="Frames">${b.frames}</td>
                        <td class="mono" data-label="Acc (%)"><strong>${b.accuracy}%</strong></td>
                      </tr>
                    `
                  )}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      </div>
    </div>
  `;
}
