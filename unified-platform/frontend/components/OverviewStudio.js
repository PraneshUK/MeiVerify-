import { api } from "/api.js";
import { VerdictPill } from "/components/Shared.js";

const { React, htm } = window;
const html = htm.bind(React.createElement);
const { useState } = React;

const INTEGRATED_REPOS = [
  {
    name: "DocAuth-master",
    role: "ELA, Edges, Wavelet DWT, Copy-Move ORB+RANSAC, Siamese Signatures, Prexit Ledger",
    tab: "forensics",
    badge: "Active",
  },
  {
    name: "Document-Tampering-Detection",
    role: "JPEG Validity Gate, 3x SRM Residuals, Offset Clustering, Typography Style Attribution",
    tab: "forensics",
    badge: "Active",
  },
  {
    name: "docverify-main",
    role: "Synthetic Tamper Generator (4 ops), 9 Perturbation Stress Ops, Dual-Stream Benchmarks",
    tab: "tamper-lab",
    badge: "Active",
  },
  {
    name: "ai-image-detector-main (VerifAI)",
    role: "Metadata, EXIF, C2PA / Prompt Marker & Shannon Entropy Engine",
    tab: "ai-detect",
    badge: "Active",
  },
  {
    name: "SynthScope-main",
    role: "NPR/FFT/SAFE-HH/AIDE-DCT Maps, 46-Detector Registry, Leaderboards, 284 Papers",
    tab: "research",
    badge: "Active",
  },
  {
    name: "Deepfake_detection_using_deep_learning",
    role: "ResNeXt50+LSTM Video Deepfake, Face Cropping, Temporal Jitter & Boundary Forensics",
    tab: "deepfake",
    badge: "Active",
  },
  {
    name: "CompTrace-DCT",
    role: "Dual-Stream RGB+DCT Splicing Localization, JPEG Q-Tables, 8x8 Grid Phase & Ghost Maps",
    tab: "comptrace",
    badge: "Active",
  },
];

function RiskTrendSvg({ timeline = [] }) {
  if (!timeline.length) {
    return html`<div style=${{ padding: "28px 0", textAlign: "center", color: "var(--muted)", fontSize: "13px" }}>
      Run any forensic, signature, copy-move, or AI scan to populate the live risk trend chart.
    </div>`;
  }
  const w = 680;
  const h = 190;
  const padL = 36;
  const padR = 16;
  const padT = 16;
  const padB = 26;
  const innerW = w - padL - padR;
  const innerH = h - padT - padB;
  const pts = timeline.map((t, idx) => {
    const x = padL + (timeline.length === 1 ? innerW / 2 : (idx / (timeline.length - 1)) * innerW);
    const y = padT + innerH * (1 - Math.min(100, Math.max(0, t.risk_score || 0)) / 100);
    return { x, y, ...t };
  });
  const lineD = pts.map((p, i) => `${i === 0 ? "M" : "L"}${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ");
  const areaD = `${lineD} L${pts[pts.length - 1].x.toFixed(1)},${padT + innerH} L${pts[0].x.toFixed(1)},${padT + innerH} Z`;

  return html`
    <svg viewBox=${`0 0 ${w} ${h}`} style=${{ width: "100%", height: "190px", display: "block" }}>
      <defs>
        <linearGradient id="trendFill" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="var(--accent)" stop-opacity="0.38" />
          <stop offset="100%" stop-color="var(--accent)" stop-opacity="0.02" />
        </linearGradient>
      </defs>
      ${[0, 25, 50, 75, 100].map((v) => {
        const y = padT + innerH * (1 - v / 100);
        return html`
          <g key=${v}>
            <line x1=${padL} y1=${y} x2=${w - padR} y2=${y} stroke="var(--line)" stroke-dasharray="3 3" />
            <text x=${padL - 8} y=${y + 4} text-anchor="end" fill="var(--muted2)" font-size="10" font-family="var(--font-mono)">${v}</text>
          </g>
        `;
      })}
      <path d=${areaD} fill="url(#trendFill)" />
      <path d=${lineD} fill="none" stroke="var(--accent)" stroke-width="2.4" />
      ${pts.map(
        (p) => html`
          <circle key=${p.id} cx=${p.x} cy=${p.y} r="4" fill="var(--panel-solid)" stroke="var(--accent)" stroke-width="2">
            <title>${`${p.module}: ${p.risk_score}% (${p.verdict})`}</title>
          </circle>
        `
      )}
    </svg>
  `;
}

export function OverviewStudio({ scansData, health, onNavigate, onRefresh }) {
  const [filterMod, setFilterMod] = useState("");
  const [expandedId, setExpandedId] = useState(null);
  const analytics = scansData.analytics || {};
  const scans = (scansData.scans || []).filter((s) => !filterMod || s.module === filterMod);

  const handleClear = async () => {
    await api.clearScans();
    onRefresh();
  };

  return html`
    <div style=${{ display: "flex", flexDirection: "column", gap: "20px" }}>
      <div class="grid-4">
        <div class="kpi-card">
          <div class="kpi-label">Scanned Assets</div>
          <div class="kpi-value">${analytics.total_scanned ?? 0}</div>
          <div class="kpi-sub">Persistent SQLite ledger</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Flagged / Forged / AI</div>
          <div class="kpi-value" style=${{ color: "var(--bad)" }}>${analytics.flagged_count ?? 0}</div>
          <div class="kpi-sub">Risk >= 50% or anomalous verdict</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Average Risk Score</div>
          <div class="kpi-value" style=${{ color: "var(--accent2)" }}>${(analytics.avg_risk_score ?? 0).toFixed(1)}%</div>
          <div class="kpi-sub">Across all active modules</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Indexed Models & Papers</div>
          <div class="kpi-value">${health?.registered_detectors ?? 46} <span style=${{ fontSize: "15px", color: "var(--muted)" }}>/ ${health?.conference_papers ?? 284}</span></div>
          <div class="kpi-sub">SynthScope + DocVerify + DocAuth</div>
        </div>
      </div>

      <div class="grid-2">
        <div class="card" style=${{ display: "flex", flexDirection: "column", justifyContent: "space-between" }}>
          <div class="card-title">
            <span>Scan Risk Telemetry</span>
            <span class="mono" style=${{ fontSize: "11px" }}>Last 30 scans</span>
          </div>
          <${RiskTrendSvg} timeline=${analytics.timeline || []} />
          <div style=${{ borderTop: "1px solid var(--line)", paddingTop: "12px", marginTop: "10px" }}>
            <div style=${{ fontSize: "11px", color: "var(--muted)", fontWeight: 600, marginBottom: "8px", textTransform: "uppercase", letterSpacing: "0.06em" }}>
              Module Activity Breakdown
            </div>
            <div class="chip-row" style=${{ marginTop: 0 }}>
              ${Object.entries(analytics.by_module || {}).length === 0
                ? html`<span class="pill">No scans recorded yet</span>`
                : Object.entries(analytics.by_module || {}).map(
                    ([mod, cnt]) => html`<span key=${mod} class="pill">${mod}: <strong class="mono">${cnt}</strong></span>`
                  )}
            </div>
          </div>
        </div>

        <div class="card">
          <div class="card-title">
            <span>Combined 7-Repository Architecture</span>
            <span class="pill good">All Modules Wired</span>
          </div>
          <div style=${{ display: "flex", flexDirection: "column", gap: "9px" }}>
            ${INTEGRATED_REPOS.map(
              (r) => html`
                <div
                  key=${r.name}
                  style=${{
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "space-between",
                    gap: "12px",
                    padding: "8px 11px",
                    borderRadius: "9px",
                    border: "1px solid var(--line)",
                    background: "rgba(130,152,204,0.04)",
                  }}
                >
                  <div>
                    <div style=${{ fontWeight: 700, fontSize: "13px" }}>${r.name}</div>
                    <div style=${{ fontSize: "11.5px", color: "var(--muted)", marginTop: "2px" }}>${r.role}</div>
                  </div>
                  <button class="btn btn-sm" onClick=${() => onNavigate(r.tab)}>Open</button>
                </div>
              `
            )}
          </div>
        </div>
      </div>

      <div class="card">
        <div class="card-title">
          <span>Scanned Documents & Media Ledger (Prexit Mode)</span>
          <div class="control-row mobile-full" style=${{ justifyContent: "flex-end" }}>
            <select
              class="control-select"
              value=${filterMod}
              onChange=${(e) => setFilterMod(e.target.value)}
              style=${{ padding: "6px 8px", fontSize: "12px" }}
            >
              <option value="">All Modules</option>
              <option value="forensics">Document Forensics</option>
              <option value="comptrace">Splicing & DCT (CompTrace)</option>
              <option value="copy-move">Copy-Move Forgery</option>
              <option value="signature">Signature Verify</option>
              <option value="ai-detect">AI Image Detector</option>
              <option value="deepfake">Deepfake Video</option>
              <option value="tamper-lab">Tamper Lab</option>
            </select>
            ${scans.length > 0 && html`<button class="btn btn-sm mobile-full" onClick=${handleClear}>Clear Ledger</button>`}
          </div>
        </div>

        ${scans.length === 0
          ? html`
              <div style=${{ padding: "26px", textAlign: "center", color: "var(--muted)" }}>
                No scans logged yet. Launch <strong>Document Forensics</strong>, <strong>Copy-Move</strong>, <strong>Signature Verify</strong>, or <strong>AI Media Detector</strong> to inspect files or bundled samples.
              </div>
            `
          : html`
              <div class="table-wrap table-wrap-cards">
                <table class="responsive-table">
                  <thead>
                    <tr>
                      <th>#</th>
                      <th>Preview</th>
                      <th>Document / Media</th>
                      <th>Module</th>
                      <th>Method / Gate</th>
                      <th>Risk %</th>
                      <th>Verdict</th>
                      <th>Timestamp</th>
                      <th></th>
                    </tr>
                  </thead>
                  <tbody>
                    ${scans.map(
                      (s) => html`
                        <${React.Fragment} key=${s.id}>
                          <tr class="rt-row">
                            <td class="mono" data-label="#">${s.id}</td>
                            <td data-label="Preview">
                              ${s.thumbnail_url
                                ? html`<img src=${s.thumbnail_url} alt="" style=${{ width: "42px", height: "30px", objectFit: "cover", borderRadius: "5px", border: "1px solid var(--line)" }} />`
                                : "—"}
                            </td>
                            <td data-label="Document / Media" style=${{ maxWidth: "240px" }}>
                              <div class="rt-stack">
                                <div style=${{ fontWeight: 600, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }} title=${s.filename}>${s.filename}</div>
                                <div style=${{ fontSize: "11px", color: "var(--muted)" }}>${s.summary}</div>
                              </div>
                            </td>
                            <td data-label="Module"><span class="pill">${s.module}</span></td>
                            <td class="mono" data-label="Method / Gate" style=${{ fontSize: "11px", whiteSpace: "nowrap" }}>${s.forensic_gate || "—"}</td>
                            <td class="mono" data-label="Risk %" style=${{ fontWeight: 700, whiteSpace: "nowrap" }}>${Number(s.risk_score).toFixed(1)}%</td>
                            <td data-label="Verdict"><${VerdictPill} verdict=${s.verdict} /></td>
                            <td class="mono" data-label="Timestamp" style=${{ fontSize: "11px", color: "var(--muted)", whiteSpace: "nowrap" }}>${s.created_at.replace("T", " ").slice(5, 16)}</td>
                            <td data-label="">
                              <button class="btn btn-sm mobile-full" onClick=${() => setExpandedId(expandedId === s.id ? null : s.id)}>
                                ${expandedId === s.id ? "Hide Details" : "Details"}
                              </button>
                            </td>
                          </tr>
                          ${expandedId === s.id && html`
                            <tr class="rt-detail">
                              <td colspan="9" style=${{ background: "rgba(91,140,255,0.06)" }}>
                                <pre class="mono" style=${{ margin: 0, fontSize: "11.5px", whiteSpace: "pre-wrap", wordBreak: "break-word" }}>${JSON.stringify(s.details, null, 2)}</pre>
                              </td>
                            </tr>
                          `}
                        </${React.Fragment}>
                      `
                    )}
                  </tbody>
                </table>
              </div>
            `}
      </div>
    </div>
  `;
}
