import { verdictTone } from "/api.js";

const { React, htm } = window;
const html = htm.bind(React.createElement);
const { useRef, useState } = React;

export function VerdictPill({ verdict }) {
  const tone = verdictTone(verdict);
  return html`<span class=${"pill " + tone}>${verdict || "N/A"}</span>`;
}

export function isDocxPreview(previewUrl, fileObj, sampleName) {
  if (fileObj && String(fileObj.name || "").toLowerCase().endsWith(".docx")) return fileObj.name;
  if (sampleName && String(sampleName).toLowerCase().endsWith(".docx")) return sampleName;
  if (previewUrl && String(previewUrl).toLowerCase().endsWith(".docx")) return previewUrl.split("/").pop();
  return "";
}

export function DropZone({
  label = "Drop image or .docx file, or click to upload",
  previewUrl,
  docxName = "",
  onFile,
  accept = "image/*,.docx,application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}) {
  const inputRef = useRef(null);
  const [drag, setDrag] = useState(false);

  const handleFiles = (files) => {
    if (files && files[0]) onFile(files[0]);
  };

  return html`
    <div>
      <div
        class=${"dropzone " + (drag ? "drag" : "")}
        onClick=${() => inputRef.current && inputRef.current.click()}
        onDragOver=${(e) => { e.preventDefault(); setDrag(true); }}
        onDragLeave=${() => setDrag(false)}
        onDrop=${(e) => {
          e.preventDefault();
          setDrag(false);
          handleFiles(e.dataTransfer.files);
        }}
      >
        <input
          ref=${inputRef}
          type="file"
          accept=${accept}
          style=${{ display: "none" }}
          onChange=${(e) => {
            handleFiles(e.target.files);
            e.target.value = "";
          }}
        />
        <div style=${{ fontWeight: 600, fontSize: "13px" }}>${label}</div>
        <div style=${{ fontSize: "11.5px", marginTop: "4px", opacity: 0.78 }}>PNG, JPEG, WebP, BMP, TIFF, DOCX · Tap or Drop</div>
      </div>
      ${docxName
        ? html`
            <div class="preview-box" style=${{ padding: "18px", flexDirection: "column", gap: "8px", minHeight: "110px", background: "rgba(91,140,255,0.08)" }}>
              <span class="pill">WORD (.DOCX)</span>
              <div class="mono" style=${{ fontSize: "12.5px", fontWeight: 700, wordBreak: "break-all", textAlign: "center" }}>${docxName}</div>
              <div style=${{ fontSize: "11.5px", color: "var(--muted)" }}>OOXML Package, Metadata & Embedded Media Ready</div>
            </div>
          `
        : previewUrl && html`
            <div class="preview-box">
              <img src=${previewUrl} alt="Preview" />
            </div>
          `}
    </div>
  `;
}

export function DocxReportCard({ report }) {
  if (!report) return null;
  const cm = report.core_meta || {};
  const am = report.app_meta || {};
  const st = report.structure || {};
  const fonts = Object.entries(st.fonts_used || {});
  const media = report.embedded_media || [];

  return html`
    <div class="card" style=${{ display: "flex", flexDirection: "column", gap: "14px" }}>
      <div class="card-title">
        <span>DOCX OOXML Package & Metadata Forensics</span>
        <span class="pill warn">OOXML Risk: ${report.ooxml_risk_score}% · Target: ${report.primary_visual_source}</span>
      </div>

      ${(report.findings || []).length > 0 && html`
        <div style=${{ display: "flex", flexDirection: "column", gap: "6px" }}>
          ${report.findings.map(
            (f, i) => html`
              <div key=${i} class=${"alert " + (f.severity === "bad" ? "alert-bad" : f.severity === "warn" ? "alert-warn" : "alert-good")}>
                ${f.text}
              </div>
            `
          )}
        </div>
      `}

      <div class="grid-3" style=${{ fontSize: "12px" }}>
        <div style=${{ padding: "10px 12px", border: "1px solid var(--line)", borderRadius: "9px" }}>
          <div style=${{ color: "var(--muted)", fontWeight: 700, marginBottom: "6px" }}>Authoring & Timestamps</div>
          <div>Creator: <strong class="mono">${cm.creator || "—"}</strong></div>
          <div>Last Modified By: <strong class="mono">${cm.lastModifiedBy || "—"}</strong></div>
          <div>Revision: <strong class="mono">${cm.revision || "—"}</strong> · Edit Min: <strong class="mono">${am.total_time_min || "—"}</strong></div>
          <div>Created: <span class="mono">${cm.created || "—"}</span></div>
          <div>Modified: <span class="mono">${cm.modified || "—"}</span></div>
        </div>

        <div style=${{ padding: "10px 12px", border: "1px solid var(--line)", borderRadius: "9px" }}>
          <div style=${{ color: "var(--muted)", fontWeight: 700, marginBottom: "6px" }}>Application & XML Structure</div>
          <div>App: <strong class="mono">${am.application || "—"} ${am.app_version || ""}</strong></div>
          <div>Paragraphs / Tables: <strong class="mono">${st.paragraph_count} / ${st.table_count}</strong></div>
          <div>Tracked Ins / Del: <strong class="mono">${st.tracked_insertions} / ${st.tracked_deletions}</strong></div>
          <div>Macros / Sig: <strong class="mono">${st.has_macros ? "YES" : "No"} / ${st.has_digital_signature ? "Signed" : "Unsigned"}</strong></div>
          <div>Embedded Images: <strong class="mono">${st.embedded_image_count}</strong></div>
        </div>

        <div style=${{ padding: "10px 12px", border: "1px solid var(--line)", borderRadius: "9px" }}>
          <div style=${{ color: "var(--muted)", fontWeight: 700, marginBottom: "6px" }}>Run Typography (${fonts.length} fonts)</div>
          <div class="chip-row" style=${{ marginTop: 0 }}>
            ${fonts.length === 0
              ? html`<span style=${{ color: "var(--muted2)" }}>Default style runs</span>`
              : fonts.map(([fn, cnt]) => html`<span key=${fn} class="pill">${fn} (${cnt})</span>`)}
          </div>
          ${(st.external_links || []).length > 0 && html`
            <div style=${{ marginTop: "8px", fontSize: "11px", color: "var(--warn)" }}>
              External rels: ${st.external_links.join(", ")}
            </div>
          `}
        </div>
      </div>

      ${report.text_preview && html`
        <div style=${{ padding: "10px 12px", border: "1px solid var(--line)", borderRadius: "9px", background: "rgba(130,152,204,0.04)" }}>
          <div style=${{ fontSize: "11px", color: "var(--muted)", fontWeight: 700, marginBottom: "5px" }}>Extracted Document Text Preview</div>
          <pre class="mono" style=${{ margin: 0, fontSize: "11.5px", whiteSpace: "pre-wrap", maxHeight: "130px", overflowY: "auto" }}>${report.text_preview}</pre>
        </div>
      `}

      <div class="grid-2">
        <div>
          <div style=${{ fontSize: "11.5px", color: "var(--muted)", marginBottom: "6px", fontWeight: 600 }}>Rendered DOCX Forensic Sheet</div>
          <div class="stage-img-box"><img src=${report.rendered_sheet_url} alt="DOCX Sheet" /></div>
        </div>
        <div>
          <div style=${{ fontSize: "11.5px", color: "var(--muted)", marginBottom: "6px", fontWeight: 600 }}>
            Embedded Media ELA Inspection (${media.length})
          </div>
          ${media.length === 0
            ? html`<div style=${{ padding: "24px", border: "1px solid var(--line)", borderRadius: "9px", color: "var(--muted)", textAlign: "center" }}>No raster images embedded in word/media/. Pixel forensics ran on the rendered document sheet.</div>`
            : html`
                <div style=${{ display: "flex", flexDirection: "column", gap: "10px" }}>
                  ${media.map(
                    (m) => html`
                      <div key=${m.path} style=${{ padding: "10px", border: "1px solid var(--line)", borderRadius: "9px" }}>
                        <div style=${{ display: "flex", justifyContent: "space-between", flexWrap: "wrap", gap: "6px", fontSize: "12px", marginBottom: "6px" }}>
                          <strong class="mono">${m.name} (${m.width}x${m.height})</strong>
                          <span class="mono">ELA=${m.ela_score} · SRM=${m.srm_mean}</span>
                        </div>
                        <div class="grid-2">
                          <div class="stage-img-box" style=${{ minHeight: "100px" }}><img src=${m.thumbnail_url} alt=${m.name} /></div>
                          <div class="stage-img-box" style=${{ minHeight: "100px" }}><img src=${m.ela_url} alt="Embedded ELA" /></div>
                        </div>
                      </div>
                    `
                  )}
                </div>
              `}
        </div>
      </div>
    </div>
  `;
}

export function CircularGauge({ value = 0, label = "Confidence", tone = "good" }) {
  const pct = Math.max(0, Math.min(100, Number(value) || 0));
  const r = 46;
  const circ = 2 * Math.PI * r;
  const dashOffset = circ * (1 - pct / 100);
  const strokeColor = tone === "bad" ? "var(--bad)" : tone === "warn" ? "var(--warn)" : "var(--good)";

  return html`
    <div style=${{ display: "flex", alignItems: "center", gap: "18px" }}>
      <svg width="116" height="116" viewBox="0 0 116 116">
        <circle cx="58" cy="58" r=${r} fill="none" stroke="rgba(130,152,204,0.18)" stroke-width="10" />
        <circle
          cx="58"
          cy="58"
          r=${r}
          fill="none"
          stroke=${strokeColor}
          stroke-width="10"
          stroke-linecap="round"
          stroke-dasharray=${circ}
          stroke-dashoffset=${dashOffset}
          transform="rotate(-90 58 58)"
        />
        <text x="58" y="56" text-anchor="middle" fill="currentColor" font-size="20" font-weight="800" font-family="var(--font-mono)">
          ${pct.toFixed(1)}%
        </text>
        <text x="58" y="74" text-anchor="middle" fill="var(--muted)" font-size="10.5" font-weight="600">
          ${label}
        </text>
      </svg>
    </div>
  `;
}
