import { api } from "/api.js";
import { OverviewStudio } from "/components/OverviewStudio.js";
import { ForensicsStudio } from "/components/ForensicsStudio.js";
import { CompTraceStudio } from "/components/CompTraceStudio.js";
import { CopyMoveStudio } from "/components/CopyMoveStudio.js";
import { SignatureStudio } from "/components/SignatureStudio.js";
import { AiDetectorStudio } from "/components/AiDetectorStudio.js";
import { DeepfakeStudio } from "/components/DeepfakeStudio.js";
import { TamperLabStudio } from "/components/TamperLabStudio.js";
import { ResearchHubStudio } from "/components/ResearchHubStudio.js";

const { React, ReactDOM, htm } = window;
const html = htm.bind(React.createElement);
const { useState, useEffect, useCallback } = React;

function BrandLogo() {
  return html`
    <svg
      width="24"
      height="24"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.9"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      style=${{ display: "block" }}
    >
      <polygon points="12 2 20 6.2 20 14.2 12 22 4 14.2 4 6.2" />
      <circle cx="12" cy="11.5" r="3.6" strokeWidth="1.7" />
      <circle cx="12" cy="11.5" r="1.2" fill="currentColor" stroke="none" />
      <path d="M12 5v2.2M12 15.8V18M6.2 11.5h2M15.8 11.5h2" strokeWidth="1.65" />
    </svg>
  `;
}

function NavIcon({ id, size = 16 }) {
  const props = {
    width: size,
    height: size,
    viewBox: "0 0 24 24",
    fill: "none",
    stroke: "currentColor",
    strokeWidth: "1.85",
    strokeLinecap: "round",
    strokeLinejoin: "round",
    "aria-hidden": "true",
    style: { flexShrink: 0, display: "block" },
  };
  switch (id) {
    case "overview":
      return html`<svg ...${props}>
        <polygon points="12 2 21 7 21 17 12 22 3 17 3 7" />
        <circle cx="12" cy="12" r="3" />
        <path d="M12 2v4M12 18v4M3 7l3.5 2M17.5 15L21 17" />
      </svg>`;
    case "forensics":
      return html`<svg ...${props}>
        <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" />
        <polyline points="14 2 14 8 20 8" />
        <line x1="7" y1="13" x2="17" y2="13" />
        <line x1="9" y1="17" x2="15" y2="17" />
      </svg>`;
    case "comptrace":
      return html`<svg ...${props}>
        <rect x="3" y="3" width="18" height="18" rx="2" />
        <line x1="3" y1="9" x2="21" y2="9" />
        <line x1="3" y1="15" x2="21" y2="15" />
        <line x1="9" y1="3" x2="9" y2="21" />
        <line x1="15" y1="3" x2="15" y2="21" />
        <circle cx="15" cy="9" r="2.2" fill="currentColor" stroke="none" />
      </svg>`;
    case "copy-move":
      return html`<svg ...${props}>
        <rect x="8" y="8" width="12" height="12" rx="2" />
        <path d="M4 16c-1.1 0-2-.9-2-2V4c0-1.1.9-2 2-2h10c1.1 0 2 .9 2 2" />
        <path d="M12 12l4 4M16 12l-4 4" />
      </svg>`;
    case "signature":
      return html`<svg ...${props}>
        <path d="M12 19l7-7 3 3-7 7-3-3z" />
        <path d="M18 13l-1.5-7.5L2 2l3.5 14.5L13 18l5-5z" />
        <path d="M2 2l7.586 7.586" />
        <circle cx="11" cy="11" r="1.5" />
      </svg>`;
    case "ai-detect":
      return html`<svg ...${props}>
        <rect x="5" y="5" width="14" height="14" rx="2" />
        <rect x="9" y="9" width="6" height="6" />
        <path d="M9 1v4M15 1v4M9 19v4M15 19v4M1 9h4M1 15h4M19 9h4M19 15h4" />
      </svg>`;
    case "deepfake":
      return html`<svg ...${props}>
        <rect x="2" y="4" width="20" height="16" rx="2" />
        <polygon points="10 8.5 16 12 10 15.5 10 8.5" />
      </svg>`;
    case "tamper-lab":
      return html`<svg ...${props}>
        <line x1="4" y1="21" x2="4" y2="14" />
        <line x1="4" y1="10" x2="4" y2="3" />
        <line x1="12" y1="21" x2="12" y2="12" />
        <line x1="12" y1="8" x2="12" y2="3" />
        <line x1="20" y1="21" x2="20" y2="16" />
        <line x1="20" y1="12" x2="20" y2="3" />
        <line x1="1" y1="14" x2="7" y2="14" />
        <line x1="9" y1="8" x2="15" y2="8" />
        <line x1="17" y1="16" x2="23" y2="16" />
      </svg>`;
    case "research":
      return html`<svg ...${props}>
        <path d="M12 2L2 7l10 5 10-5-10-5z" />
        <path d="M2 17l10 5 10-5" />
        <path d="M2 12l10 5 10-5" />
      </svg>`;
    case "theme-sun":
      return html`<svg ...${props}>
        <circle cx="12" cy="12" r="4" />
        <path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41" />
      </svg>`;
    case "menu":
      return html`<svg ...${props}>
        <line x1="3" y1="6" x2="21" y2="6" />
        <line x1="3" y1="12" x2="21" y2="12" />
        <line x1="3" y1="18" x2="21" y2="18" />
      </svg>`;
    case "close":
      return html`<svg ...${props}>
        <line x1="18" y1="6" x2="6" y2="18" />
        <line x1="6" y1="6" x2="18" y2="18" />
      </svg>`;
    case "theme-moon":
    default:
      return html`<svg ...${props}>
        <path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z" />
      </svg>`;
  }
}

const NAV_ITEMS = [
  { id: "overview", label: "Command & Ledger", tag: "Prexit" },
  { id: "forensics", label: "Document Forensics", tag: "ELA+SRM" },
  { id: "comptrace", label: "Splicing & DCT", tag: "CompTrace" },
  { id: "copy-move", label: "Copy-Move Forgery", tag: "ORB+Clust" },
  { id: "signature", label: "Signature Verify", tag: "Siamese" },
  { id: "ai-detect", label: "AI Media Detector", tag: "VerifAI" },
  { id: "deepfake", label: "Deepfake Video", tag: "ResNeXt" },
  { id: "tamper-lab", label: "Tamper & Stress Lab", tag: "DocVerify" },
  { id: "research", label: "Models & Research", tag: "46+284" },
];

const TITLES = {
  overview: ["Unified Forensics Command Center", "Live scan ledger, KPI telemetry, and combined capabilities across all 7 repositories"],
  forensics: ["Document Forensics & Token Attribution", "ELA compression maps, Fridrich SRM noise residuals, DWT wavelets, edges, ingest gate & typography outliers"],
  comptrace: ["CompTrace — JPEG Compression & Splicing Localization", "Dual-stream 8x8 DCT artifact tracing, quantization table inspection, block-grid phase mismatch & JPEG ghost heatmaps"],
  "copy-move": ["Copy-Move Forgery & Self-Similarity", "Dual-tier ORB + RANSAC homography matching combined with (dx, dy) displacement clustering"],
  signature: ["Offline Signature Verification Studio", "ResNet18 Siamese embeddings + geometric ink morphology with genuine/forged writer browser"],
  "ai-detect": ["AI Media Metadata, EXIF & C2PA Detector", "VerifAI EXIF camera hardware tags, C2PA / SynthID / GenAI provenance markers, prompt chunks & Shannon entropy"],
  deepfake: ["Deepfake Video & Face Forensics", "ResNeXt50 + LSTM architecture (Deepfake_detection_using_deep_learning), face cropping & temporal/boundary forensics"],
  "tamper-lab": ["Synthetic Tamper & Robustness Perturbation Lab", "Procedural forgery synthesis (copy-move, splice, text-replace, erasure) & 9-family degradation stress testing"],
  research: ["Detector Registry, Benchmarks & 284 Papers", "SynthScope 46-model catalog, leaderboards, DocVerify robustness matrix, and conference paper index"],
};

const VALID_TABS = new Set(NAV_ITEMS.map((n) => n.id));

function getInitialTab() {
  const h = window.location.hash.replace(/^#\/?/, "").trim();
  return VALID_TABS.has(h) ? h : "overview";
}

function App() {
  const [tab, setTab] = useState(getInitialTab);
  const [lightTheme, setLightTheme] = useState(false);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [health, setHealth] = useState(null);
  const [samples, setSamples] = useState({ copy_move: [], signature_writers: [], design_mockups: [] });
  const [scansData, setScansData] = useState({ scans: [], analytics: { total_scanned: 0, flagged_count: 0, authentic_count: 0, avg_risk_score: 0, timeline: [], by_module: {} } });
  const [handoffFile, setHandoffFile] = useState(null);

  const selectTab = useCallback((nextTab) => {
    const resolved = VALID_TABS.has(nextTab) ? nextTab : "overview";
    setTab(resolved);
    setDrawerOpen(false);
    if (window.location.hash !== `#${resolved}`) {
      window.history.pushState(null, "", `#${resolved}`);
    }
    if (window.innerWidth <= 1024) {
      window.scrollTo({ top: 0, behavior: "smooth" });
    }
  }, []);

  useEffect(() => {
    const onHash = () => setTab(getInitialTab());
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  useEffect(() => {
    const onKey = (e) => {
      if (e.key === "Escape") setDrawerOpen(false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const refreshScans = useCallback(async () => {
    try {
      const res = await api.scans(60);
      setScansData(res);
    } catch (_) {}
  }, []);

  useEffect(() => {
    document.body.classList.toggle("theme-light", lightTheme);
  }, [lightTheme]);

  useEffect(() => {
    api.health().then(setHealth).catch(() => {});
    api.samples().then(setSamples).catch(() => {});
    refreshScans();
  }, [refreshScans]);

  const sendToStudio = (targetTab, fileObj) => {
    setHandoffFile({ file: fileObj, ts: Date.now() });
    selectTab(targetTab);
  };

  const [title, subtitle] = TITLES[tab] || TITLES.overview;

  return html`
    <div class="app-shell">
      <div
        class=${"drawer-backdrop " + (drawerOpen ? "open" : "")}
        onClick=${() => setDrawerOpen(false)}
        aria-hidden="true"
      ></div>

      <aside class=${"sidebar " + (drawerOpen ? "open" : "")} aria-label="Primary navigation">
        <div class="brand">
          <div class="brand-mark" aria-label="MeiVerify Logo"><${BrandLogo} /></div>
          <div style=${{ flex: 1, minWidth: 0 }}>
            <div class="brand-title">MeiVerify</div>
            <div class="brand-sub">SYS_V7 // FORENSIC CORE</div>
          </div>
          <button
            type="button"
            class="drawer-close-btn"
            aria-label="Close navigation menu"
            onClick=${() => setDrawerOpen(false)}
          >
            <${NavIcon} id="close" size=${18} />
          </button>
        </div>

        <div>
          <div class="nav-section-label">MODULES</div>
          <nav class="nav-list">
            ${NAV_ITEMS.map(
              (item) => html`
                <button
                  key=${item.id}
                  type="button"
                  class=${"nav-btn " + (tab === item.id ? "active" : "")}
                  onClick=${() => selectTab(item.id)}
                >
                  <${NavIcon} id=${item.id} />
                  <span>${item.label}</span>
                  <span class="nav-badge">${item.tag}</span>
                </button>
              `
            )}
          </nav>
        </div>

        <div class="sidebar-footer">
          <div style=${{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <span>Scans Logged</span>
            <strong class="mono">${scansData.analytics?.total_scanned ?? 0}</strong>
          </div>
          <div style=${{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <span>Detectors Indexed</span>
            <strong class="mono">${health?.registered_detectors ?? 46}</strong>
          </div>
          <div style=${{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <span>Papers Curated</span>
            <strong class="mono">${health?.conference_papers ?? 284}</strong>
          </div>
          ${health?.lan_url && html`
            <div style=${{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "8px", paddingTop: "2px" }}>
              <span>Mobile LAN</span>
              <span class="mono" style=${{ fontSize: "10.5px", color: "var(--accent)", wordBreak: "break-all", textAlign: "right" }}>
                ${health.lan_url.replace(/^https?:\/\//, "")}
              </span>
            </div>
          `}
          <button
            type="button"
            class="btn btn-sm btn-full theme-toggle-btn"
            onClick=${() => setLightTheme((v) => !v)}
          >
            <span style=${{ display: "inline-flex", alignItems: "center", justifyContent: "center", gap: "8px" }}>
              <${NavIcon} id=${lightTheme ? "theme-moon" : "theme-sun"} size=${15} />
              <span>${lightTheme ? "CYBER DARK HUD" : "ICE LAB MODE"}</span>
            </span>
          </button>
        </div>
      </aside>

      <div class="main-area">
        <header class="topbar">
          <div class="topbar-left">
            <button
              type="button"
              class="mobile-menu-btn"
              aria-label="Open navigation menu"
              aria-expanded=${drawerOpen ? "true" : "false"}
              onClick=${() => setDrawerOpen((v) => !v)}
            >
              <${NavIcon} id="menu" size=${18} />
            </button>
            <div class="topbar-title">
              <h1>${title}</h1>
              <p class="topbar-subtitle">${subtitle}</p>
            </div>
          </div>
          <div class="topbar-actions">
            <span class=${"pill " + (health ? "good" : "warn")}>
              <span class="status-dot" style=${{ background: health ? "var(--good)" : "var(--warn)" }}></span>
              ${health ? "SYS::ONLINE" : "LINKING..."}
            </span>
            <span class="pill desktop-only-pill">NODE::8050</span>
            <span class="pill desktop-only-pill">7 REPOS ARMED</span>
          </div>
        </header>

        <nav class="mobile-module-strip" aria-label="Quick module switcher">
          ${NAV_ITEMS.map(
            (item) => html`
              <button
                key=${item.id}
                type="button"
                class=${"mobile-pill-btn " + (tab === item.id ? "active" : "")}
                onClick=${() => selectTab(item.id)}
              >
                <${NavIcon} id=${item.id} size=${14} />
                <span>${item.label}</span>
              </button>
            `
          )}
        </nav>

        <main class="content">
          ${tab === "overview" && html`<${OverviewStudio} scansData=${scansData} health=${health} samples=${samples} onNavigate=${selectTab} onRefresh=${refreshScans} />`}
          ${tab === "forensics" && html`<${ForensicsStudio} samples=${samples} handoff=${handoffFile} onScanDone=${refreshScans} />`}
          ${tab === "comptrace" && html`<${CompTraceStudio} samples=${samples} handoff=${handoffFile} onScanDone=${refreshScans} />`}
          ${tab === "copy-move" && html`<${CopyMoveStudio} samples=${samples} handoff=${handoffFile} onScanDone=${refreshScans} />`}
          ${tab === "signature" && html`<${SignatureStudio} samples=${samples} onScanDone=${refreshScans} />`}
          ${tab === "ai-detect" && html`<${AiDetectorStudio} samples=${samples} handoff=${handoffFile} onScanDone=${refreshScans} />`}
          ${tab === "deepfake" && html`<${DeepfakeStudio} samples=${samples} onScanDone=${refreshScans} />`}
          ${tab === "tamper-lab" && html`<${TamperLabStudio} samples=${samples} onSendTo=${sendToStudio} onScanDone=${refreshScans} />`}
          ${tab === "research" && html`<${ResearchHubStudio} />`}
        </main>
      </div>
    </div>
  `;
}

ReactDOM.createRoot(document.getElementById("root")).render(html`<${App} />`);
