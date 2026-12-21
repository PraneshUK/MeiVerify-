"""DOCX (OOXML) Forensic Inspection, Metadata Audit, Media Extraction & Page Rendering Engine."""

from __future__ import annotations

import io
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from backend.engines.forensics_engine import compute_ela, compute_srm_residuals
from backend.utils import bgr_to_data_url, gray_to_heatmap_bgr, overlay_heatmap_bgr

_NS = {
    "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
    "cp": "http://schemas.openxmlformats.org/package/2006/metadata/core-properties",
    "dc": "http://purl.org/dc/elements/1.1/",
    "dcterms": "http://purl.org/dc/terms/",
    "ep": "http://schemas.openxmlformats.org/officeDocument/2006/extended-properties",
    "rel": "http://schemas.openxmlformats.org/package/2006/relationships",
}

_MEDIA_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}

# Zip-bomb & XML resource safety caps for untrusted .docx uploads
_MAX_ZIP_ENTRIES = 1000
_MAX_MEMBER_UNCOMPRESSED_BYTES = 25 * 1024 * 1024
_MAX_TOTAL_UNCOMPRESSED_BYTES = 80 * 1024 * 1024
_MAX_XML_BYTES = 10 * 1024 * 1024
_MAX_EMBEDDED_MEDIA = 12


def is_docx_bytes(raw_bytes: bytes, filename: str = "") -> bool:
    """Detect whether uploaded bytes represent a .docx OOXML archive."""
    if filename.lower().endswith(".docx"):
        return True
    if raw_bytes[:4] == b"PK\x03\x04":
        try:
            with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
                return "word/document.xml" in zf.namelist()
        except Exception:
            return False
    return False


def _try_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = (
        ["C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/calibrib.ttf"]
        if bold
        else ["C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/calibri.ttf", "C:/Windows/Fonts/segoeui.ttf"]
    )
    candidates.append("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    for path in candidates:
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _text_of(root: Optional[ET.Element], xpath: str) -> str:
    if root is None:
        return ""
    el = root.find(xpath, _NS)
    return (el.text or "").strip() if el is not None and el.text else ""


def _render_docx_preview(
    paragraphs: List[str],
    tables: List[List[List[str]]],
    embedded_images: List[Tuple[str, np.ndarray]],
    title_hint: str = "DOCX Document",
) -> np.ndarray:
    """Render extracted DOCX paragraphs, tables, and embedded images onto a clean visual document sheet."""
    w, h = 1000, 1320
    canvas = Image.new("RGB", (w, h), (252, 252, 253))
    draw = ImageDraw.Draw(canvas)

    f_title = _try_font(24, bold=True)
    f_body = _try_font(16, bold=False)
    f_small = _try_font(13, bold=False)

    # Header bar
    draw.rectangle([36, 32, w - 36, 84], fill=(241, 245, 252), outline=(180, 194, 220), width=2)
    draw.text((52, 46), f"DOCX FORENSIC RENDER — {title_hint[:48]}", fill=(30, 50, 95), font=f_title)

    y = 104
    max_y = h - 50

    for p in paragraphs[:28]:
        if y >= max_y:
            break
        # Simple character wrap around 86 chars
        line = p.strip()
        while line and y < max_y:
            chunk = line[:86]
            if len(line) > 86:
                sp = chunk.rfind(" ")
                if sp > 30:
                    chunk = line[:sp]
            draw.text((48, y), chunk, fill=(28, 34, 46), font=f_body)
            line = line[len(chunk):].lstrip()
            y += 24
        y += 8

    for tbl in tables[:3]:
        if y >= max_y - 40:
            break
        for row in tbl[:8]:
            if y >= max_y:
                break
            row_txt = " | ".join(c[:26] for c in row[:5])
            draw.rectangle([48, y, w - 48, y + 24], outline=(205, 212, 226), width=1)
            draw.text((56, y + 4), row_txt[:95], fill=(42, 52, 70), font=f_small)
            y += 26
        y += 12

    if embedded_images and y < h - 180:
        for name, img_bgr in embedded_images[:2]:
            if y >= h - 140:
                break
            rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            pil_im = Image.fromarray(rgb)
            avail_w = w - 110
            avail_h = min(340, h - y - 46)
            if avail_h < 90:
                break
            pil_im.thumbnail((avail_w, avail_h), Image.Resampling.LANCZOS)
            canvas.paste(pil_im, (52, y))
            y += pil_im.height + 10
            draw.text((52, y), f"[Embedded media: {name}]", fill=(100, 112, 132), font=f_small)
            y += 22

    return cv2.cvtColor(np.asarray(canvas, dtype=np.uint8), cv2.COLOR_RGB2BGR)


def analyze_docx_package(raw_bytes: bytes, filename: str = "document.docx") -> Dict[str, Any]:
    """Extract and forensically audit a .docx OOXML file without external Office dependencies."""
    try:
        zf = zipfile.ZipFile(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise ValueError(f"Invalid .docx archive '{filename}': {exc}") from exc

    with zf:
        infos = zf.infolist()
        if len(infos) > _MAX_ZIP_ENTRIES:
            raise ValueError(f"DOCX archive '{filename}' has too many entries ({len(infos)} > {_MAX_ZIP_ENTRIES}).")
        total_uncompressed = 0
        for info in infos:
            if info.file_size > _MAX_MEMBER_UNCOMPRESSED_BYTES:
                raise ValueError(f"DOCX member '{info.filename}' exceeds the safe uncompressed size limit.")
            total_uncompressed += int(info.file_size)
            if total_uncompressed > _MAX_TOTAL_UNCOMPRESSED_BYTES:
                raise ValueError(f"DOCX archive '{filename}' exceeds the total uncompressed size limit.")
            if info.filename.startswith("/") or ".." in Path(info.filename).parts:
                raise ValueError(f"DOCX archive '{filename}' contains an unsafe member path.")

        names = set(info.filename for info in infos)
        if "word/document.xml" not in names:
            raise ValueError(f"Archive '{filename}' is not a valid Word .docx (missing word/document.xml).")

        def _read_member_limited(member: str, max_bytes: int) -> bytes:
            with zf.open(member, "r") as fh:
                data = fh.read(max_bytes + 1)
            if len(data) > max_bytes:
                raise ValueError(f"DOCX member '{member}' exceeded safe read limit.")
            return data

        def _read_xml(member: str) -> Optional[ET.Element]:
            if member not in names:
                return None
            try:
                raw_xml = _read_member_limited(member, _MAX_XML_BYTES)
                # Reject DTD/entity declarations (Billion Laughs / XXE defense-in-depth)
                head = raw_xml[:4096].upper()
                if b"<!DOCTYPE" in head or b"<!ENTITY" in head:
                    return None
                return ET.fromstring(raw_xml)
            except ValueError:
                raise
            except Exception:
                return None

        core_xml = _read_xml("docProps/core.xml")
        app_xml = _read_xml("docProps/app.xml")
        doc_xml = _read_xml("word/document.xml")
        rels_xml = _read_xml("word/_rels/document.xml.rels")

        core_meta = {
            "title": _text_of(core_xml, "dc:title"),
            "creator": _text_of(core_xml, "dc:creator"),
            "lastModifiedBy": _text_of(core_xml, "cp:lastModifiedBy"),
            "created": _text_of(core_xml, "dcterms:created"),
            "modified": _text_of(core_xml, "dcterms:modified"),
            "revision": _text_of(core_xml, "cp:revision"),
        }
        app_meta = {
            "application": _text_of(app_xml, "ep:Application"),
            "app_version": _text_of(app_xml, "ep:AppVersion"),
            "total_time_min": _text_of(app_xml, "ep:TotalTime"),
            "pages": _text_of(app_xml, "ep:Pages"),
            "words": _text_of(app_xml, "ep:Words"),
        }

        # Parse paragraphs, fonts, sizes, colors, and tracked changes
        paragraphs: List[str] = []
        fonts_used: Dict[str, int] = {}
        sizes_used: Dict[str, int] = {}
        colors_used: Dict[str, int] = {}
        tracked_insertions = 0
        tracked_deletions = 0

        if doc_xml is not None:
            tracked_insertions = len(doc_xml.findall(".//w:ins", _NS))
            tracked_deletions = len(doc_xml.findall(".//w:del", _NS))
            for p_el in doc_xml.findall(".//w:body/w:p", _NS):
                texts = [t.text for t in p_el.findall(".//w:t", _NS) if t.text]
                joined = "".join(texts).strip()
                if joined:
                    paragraphs.append(joined)
            for r_pr in doc_xml.findall(".//w:rPr", _NS):
                rf = r_pr.find("w:rFonts", _NS)
                if rf is not None:
                    f_name = rf.attrib.get(f"{{{_NS['w']}}}ascii") or rf.attrib.get(f"{{{_NS['w']}}}hAnsi")
                    if f_name:
                        fonts_used[f_name] = fonts_used.get(f_name, 0) + 1
                sz = r_pr.find("w:sz", _NS)
                if sz is not None:
                    v = sz.attrib.get(f"{{{_NS['w']}}}val")
                    if v:
                        pt = f"{int(v) / 2.0:g}pt" if v.isdigit() else v
                        sizes_used[pt] = sizes_used.get(pt, 0) + 1
                col = r_pr.find("w:color", _NS)
                if col is not None:
                    cv = col.attrib.get(f"{{{_NS['w']}}}val")
                    if cv and cv.lower() != "auto":
                        colors_used[cv] = colors_used.get(cv, 0) + 1

        # Parse tables
        tables: List[List[List[str]]] = []
        if doc_xml is not None:
            for tbl in doc_xml.findall(".//w:body/w:tbl", _NS):
                rows_data: List[List[str]] = []
                for tr in tbl.findall("w:tr", _NS):
                    cells: List[str] = []
                    for tc in tr.findall("w:tc", _NS):
                        cell_txt = " ".join(t.text for t in tc.findall(".//w:t", _NS) if t.text).strip()
                        cells.append(cell_txt)
                    if any(cells):
                        rows_data.append(cells)
                if rows_data:
                    tables.append(rows_data)

        # External links / relationships check (deduplicated)
        external_links: List[str] = []
        seen_links = set()
        if rels_xml is not None:
            for rel_el in rels_xml.findall("rel:Relationship", _NS):
                if rel_el.attrib.get("TargetMode") == "External":
                    tgt = rel_el.attrib.get("Target", "")
                    if tgt and tgt not in seen_links:
                        seen_links.add(tgt)
                        external_links.append(tgt)

        has_macros = any(n.lower().endswith("vbaproject.bin") for n in names)
        has_digital_sig = any(n.startswith("_xmlsignatures/") for n in names)
        has_comments = "word/comments.xml" in names

        # Extract embedded images from word/media/* (capped & decompression-bomb checked)
        embedded_media: List[Dict[str, Any]] = []
        embedded_arrays: List[Tuple[str, np.ndarray, bytes]] = []
        for member in sorted(n for n in names if n.startswith("word/media/"))[:_MAX_EMBEDDED_MEDIA]:
            ext = Path(member).suffix.lower()
            if ext not in _MEDIA_EXTS:
                continue
            m_bytes = _read_member_limited(member, _MAX_MEMBER_UNCOMPRESSED_BYTES)
            try:
                pil_m = Image.open(io.BytesIO(m_bytes))
                if pil_m.width * pil_m.height > 40_000_000:
                    continue
                rgb = np.asarray(pil_m.convert("RGB"), dtype=np.uint8)
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            except Exception:
                continue
            ela_bgr, ela_sc, ela_score = compute_ela(bgr, quality=92, scale=15.0)
            srm_comb, _ = compute_srm_residuals(bgr)
            embedded_arrays.append((Path(member).name, bgr, m_bytes))
            embedded_media.append(
                {
                    "name": Path(member).name,
                    "path": member,
                    "format": (pil_m.format or ext.lstrip(".")).upper(),
                    "width": int(bgr.shape[1]),
                    "height": int(bgr.shape[0]),
                    "byte_size": len(m_bytes),
                    "ela_score": ela_score,
                    "ela_p95": round(float(np.percentile(ela_sc, 95)), 4),
                    "srm_mean": round(float(srm_comb.mean()), 4),
                    "thumbnail_url": bgr_to_data_url(bgr, max_dim=420),
                    "ela_url": bgr_to_data_url(overlay_heatmap_bgr(bgr, ela_sc, alpha=0.45), max_dim=420),
                    "srm_url": bgr_to_data_url(gray_to_heatmap_bgr(srm_comb, cv2.COLORMAP_VIRIDIS), max_dim=420),
                }
            )

        # Forensic anomaly checks on OOXML metadata & structure
        findings: List[Dict[str, str]] = []
        risk_points = 0.0

        if not core_meta["creator"] and not app_meta["application"]:
            findings.append({"severity": "warn", "text": "Missing core/app metadata (stripped docProps)."})
            risk_points += 20.0
        if core_meta["creator"] and core_meta["lastModifiedBy"] and core_meta["creator"] != core_meta["lastModifiedBy"]:
            findings.append(
                {
                    "severity": "warn",
                    "text": f"Last modified by '{core_meta['lastModifiedBy']}', differing from creator '{core_meta['creator']}'.",
                }
            )
            risk_points += 18.0
        if core_meta["created"] and core_meta["modified"] and core_meta["modified"] < core_meta["created"]:
            findings.append({"severity": "bad", "text": "Modified timestamp precedes Created timestamp (possible clock/metadata manipulation)."})
            risk_points += 35.0
        if tracked_insertions or tracked_deletions:
            findings.append(
                {
                    "severity": "warn",
                    "text": f"Residual XML tracked changes found ({tracked_insertions} insertions, {tracked_deletions} deletions).",
                }
            )
            risk_points += 15.0
        if len(fonts_used) >= 4:
            findings.append(
                {
                    "severity": "warn",
                    "text": f"High font diversity ({len(fonts_used)} distinct ASCII fonts) — potential pasted/edited text runs.",
                }
            )
            risk_points += 15.0
        if has_macros:
            findings.append({"severity": "bad", "text": "Embedded VBA macro binary (vbaProject.bin) detected."})
            risk_points += 30.0
        if external_links:
            findings.append({"severity": "info", "text": f"{len(external_links)} external relationship target(s) present."})
        if embedded_media:
            max_ela = max(m["ela_score"] for m in embedded_media)
            if max_ela > 0.08:
                findings.append({"severity": "bad", "text": f"Embedded image exhibits high ELA anomaly ({max_ela:.4f})."})
                risk_points += 30.0

        # Choose primary visual target for pixel pipelines:
        # largest embedded image preserves authentic JPEG compression history; otherwise render document sheet
        rendered_bgr = _render_docx_preview(
            paragraphs=paragraphs,
            tables=tables,
            embedded_images=[(name, bgr) for name, bgr, _ in embedded_arrays],
            title_hint=core_meta["title"] or filename,
        )

        if embedded_arrays:
            # Prefer largest embedded raster image by pixel count
            best_name, best_bgr, best_bytes = max(embedded_arrays, key=lambda x: x[1].shape[0] * x[1].shape[1])
            primary_source = f"embedded:{best_name}"
            primary_bgr = best_bgr
            primary_bytes = best_bytes
        else:
            primary_source = "rendered_sheet"
            primary_bgr = rendered_bgr
            ok, buf = cv2.imencode(".png", rendered_bgr)
            primary_bytes = buf.tobytes() if ok else b""

        docx_report = {
            "filename": filename,
            "byte_size": len(raw_bytes),
            "zip_entries": len(names),
            "core_meta": core_meta,
            "app_meta": app_meta,
            "structure": {
                "paragraph_count": len(paragraphs),
                "table_count": len(tables),
                "embedded_image_count": len(embedded_media),
                "tracked_insertions": tracked_insertions,
                "tracked_deletions": tracked_deletions,
                "has_macros": has_macros,
                "has_digital_signature": has_digital_sig,
                "has_comments": has_comments,
                "external_links": external_links[:10],
                "fonts_used": fonts_used,
                "sizes_used": sizes_used,
                "colors_used": colors_used,
            },
            "text_preview": "\n".join(paragraphs[:14]),
            "embedded_media": embedded_media,
            "findings": findings,
            "ooxml_risk_score": round(min(100.0, risk_points), 1),
            "primary_visual_source": primary_source,
            "rendered_sheet_url": bgr_to_data_url(rendered_bgr, max_dim=1000),
        }

        return {
            "docx_report": docx_report,
            "primary_bgr": primary_bgr,
            "primary_bytes": primary_bytes,
            "rendered_bgr": rendered_bgr,
        }


def build_sample_docx(target_path: Path, embed_image_path: Optional[Path] = None) -> Path:
    """Create a realistic sample .docx file with OOXML metadata, table, tracked change, and embedded image."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    has_img = embed_image_path is not None and embed_image_path.exists()
    img_ext = embed_image_path.suffix.lower().lstrip(".") if has_img else "png"
    media_name = f"image1.{img_ext}"

    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        f'<Default Extension="{img_ext}" ContentType="image/{ "jpeg" if img_ext in {"jpg","jpeg"} else img_ext }"/>'
        '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        '<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>'
        '<Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>'
        '</Types>'
    )
    root_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
        '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>'
        '<Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties" Target="docProps/app.xml"/>'
        '</Relationships>'
    )
    doc_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        + (f'<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/{media_name}"/>' if has_img else "")
        + '</Relationships>'
    )
    core_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
        'xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" '
        'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">'
        '<dc:title>Vendor Payment Verification Form</dc:title>'
        '<dc:creator>Finance Desk</dc:creator>'
        '<cp:lastModifiedBy>External Reviewer</cp:lastModifiedBy>'
        '<cp:revision>4</cp:revision>'
        '<dcterms:created xsi:type="dcterms:W3CDTF">2026-10-02T09:15:00Z</dcterms:created>'
        '<dcterms:modified xsi:type="dcterms:W3CDTF">2026-11-18T17:42:00Z</dcterms:modified>'
        '</cp:coreProperties>'
    )
    app_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties">'
        '<Application>Microsoft Office Word</Application>'
        '<AppVersion>16.0000</AppVersion>'
        '<TotalTime>18</TotalTime><Pages>1</Pages><Words>48</Words>'
        '</Properties>'
    )
    doc_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        '<w:body>'
        '<w:p><w:r><w:rPr><w:rFonts w:ascii="Calibri"/><w:sz w:val="32"/></w:rPr><w:t>ACME FINANCIAL VERIFICATION DOSSIER</w:t></w:r></w:p>'
        '<w:p><w:r><w:rPr><w:rFonts w:ascii="Calibri"/><w:sz w:val="22"/></w:rPr><w:t>Reference ID: DOC-2026-8841 | Status: Pending Forensic Audit</w:t></w:r></w:p>'
        '<w:p><w:r><w:rPr><w:rFonts w:ascii="Arial"/><w:sz w:val="22"/></w:rPr><w:t>Authorized Amount: </w:t></w:r>'
        '<w:del w:id="1" w:author="External Reviewer"><w:r><w:delText>$1,250.00</w:delText></w:r></w:del>'
        '<w:ins w:id="2" w:author="External Reviewer"><w:r><w:rPr><w:rFonts w:ascii="Times New Roman"/><w:sz w:val="24"/><w:color w:val="B91C1C"/></w:rPr><w:t>$9,850.00</w:t></w:r></w:ins>'
        '</w:p>'
        '<w:tbl>'
        '<w:tr><w:tc><w:p><w:r><w:t>Field</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>Value</w:t></w:r></w:p></w:tc></w:tr>'
        '<w:tr><w:tc><w:p><w:r><w:t>Payee</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>Northwind Holdings LLC</w:t></w:r></w:p></w:tc></w:tr>'
        '<w:tr><w:tc><w:p><w:r><w:t>Account Ref</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>CHQ-009281</w:t></w:r></w:p></w:tc></w:tr>'
        '</w:tbl>'
        '</w:body></w:document>'
    )

    with zipfile.ZipFile(target_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", root_rels)
        zf.writestr("word/_rels/document.xml.rels", doc_rels)
        zf.writestr("docProps/core.xml", core_xml)
        zf.writestr("docProps/app.xml", app_xml)
        zf.writestr("word/document.xml", doc_xml)
        if has_img:
            zf.write(embed_image_path, arcname=f"word/media/{media_name}")
    return target_path
