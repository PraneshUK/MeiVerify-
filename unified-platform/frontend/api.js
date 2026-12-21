const BASE = "";

async function requestJson(url, options = {}) {
  const res = await fetch(BASE + url, options);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || data.error || `HTTP ${res.status}`);
  }
  return data;
}

export const api = {
  health: () => requestJson("/api/health"),
  scans: (limit = 50, module = "") =>
    requestJson(`/api/scans?limit=${limit}${module ? `&module=${encodeURIComponent(module)}` : ""}`),
  clearScans: () => requestJson("/api/scans", { method: "DELETE" }),
  samples: () => requestJson("/api/samples"),
  researchOverview: () => requestJson("/api/research/overview"),

  analyzeForensics: (formData) =>
    requestJson("/api/forensics/analyze", { method: "POST", body: formData }),
  detectCopyMove: (formData) =>
    requestJson("/api/copy-move/detect", { method: "POST", body: formData }),
  analyzeCompTrace: (formData) =>
    requestJson("/api/comptrace/analyze", { method: "POST", body: formData }),
  comptraceMeta: () => requestJson("/api/comptrace/meta"),
  verifySignature: (formData) =>
    requestJson("/api/signature/verify", { method: "POST", body: formData }),
  detectAiImage: (formData) =>
    requestJson("/api/ai-detect/analyze", { method: "POST", body: formData }),
  detectDeepfake: (formData) =>
    requestJson("/api/deepfake/analyze", { method: "POST", body: formData }),
  deepfakeMeta: () => requestJson("/api/deepfake/meta"),
  synthesizeTamper: (formData) =>
    requestJson("/api/tamper-lab/synthesize", { method: "POST", body: formData }),
  perturbStress: (formData) =>
    requestJson("/api/tamper-lab/perturb", { method: "POST", body: formData }),
};

export function verdictTone(verdict) {
  const v = String(verdict || "").toLowerCase().trim();
  if (
    ["authentic", "genuine", "likely real", "real", "human", "forensic-ok", "ok", "strong consensus"].includes(v) ||
    v.endsWith("% real")
  ) {
    return "good";
  }
  if (["limited-jpeg", "visual-only", "info"].includes(v)) return "";
  if (
    ["suspicious", "suspicious face motion", "no face detected", "uncertain", "suspect", "synthesized", "moderate consensus", "weak consensus"].includes(v)
  ) {
    return "warn";
  }
  return "bad";
}

export async function dataUrlToFile(dataUrl, filename = "synthetic_tamper.jpg") {
  const res = await fetch(dataUrl);
  const blob = await res.blob();
  return new File([blob], filename, { type: blob.type || "image/jpeg" });
}
