"""Generate and load authentic document images for synthesis.

Primary path: procedural form-like documents (always available offline).
Optional: load real images from data/raw/{cord,sroie,funsd,casia2,docs}.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from docverify.utils.logging import get_logger

logger = get_logger(__name__)

# Field templates for form-like documents
_FIELD_LABELS = [
    ("Full Name", ["Alex Rivera", "Jordan Lee", "Sam Patel", "Casey Nguyen", "Morgan Blake"]),
    ("Date of Birth", ["12 Mar 1990", "04 Jul 1985", "21 Jan 1998", "09 Nov 1977", "30 Aug 2001"]),
    ("ID Number", ["A1293847", "B8839201", "C4410293", "D9021184", "E6672031"]),
    ("Address", ["12 Oak St", "88 River Rd", "5 Hill Ave", "401 Lake Dr", "9 Pine Ct"]),
    ("Issue Date", ["01 Jan 2022", "15 Jun 2021", "20 Sep 2023", "03 Mar 2020", "11 Dec 2024"]),
    ("Expiry", ["01 Jan 2032", "15 Jun 2031", "20 Sep 2033", "03 Mar 2030", "11 Dec 2034"]),
    ("Nationality", ["US", "CA", "UK", "AU", "SG"]),
    ("Gender", ["M", "F", "X"]),
    ("Invoice No", ["INV-10021", "INV-20448", "INV-33901", "INV-44012", "INV-55109"]),
    ("Amount", ["$120.00", "$1,240.50", "$89.99", "$4,500.00", "$32.10"]),
    ("Vendor", ["Acme Corp", "Northwind", "Contoso", "Fabrikam", "Tailspin"]),
    ("Tax ID", ["TX-9981", "TX-4410", "TX-2201", "TX-7733", "TX-1109"]),
]


def _try_font(size: int) -> ImageFont.ImageFont:
    candidates = [
        "arial.ttf",
        "Arial.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/calibri.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _measure(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont) -> Tuple[int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
    return bbox[2] - bbox[0], bbox[3] - bbox[1]


def generate_authentic_document(
    doc_id: str,
    rng: random.Random,
    size: Tuple[int, int] = (1000, 1400),
) -> Tuple[np.ndarray, List[Dict[str, Any]], Dict[str, str]]:
    """Create a realistic form/ID/invoice-like RGB image + OCR boxes + field map.

    Returns
    -------
    image : uint8 RGB (H, W, 3)
    boxes : list of {label, value, x1,y1,x2,y2} in pixel coords
    fields : dict label -> value
    """
    w, h = size
    # Paper background with mild texture
    base = np.full((h, w, 3), rng.randint(235, 250), dtype=np.uint8)
    # Use numpy RNG seeded from python RNG for vectorized noise
    np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
    noise = np_rng.integers(-8, 9, size=(h, w, 3), dtype=np.int16)
    base = np.clip(base.astype(np.int16) + noise, 200, 255).astype(np.uint8)
    # Slight warm/cool cast
    cast = np.array([rng.randint(-5, 8), rng.randint(-5, 5), rng.randint(-8, 5)], dtype=np.int16)
    base = np.clip(base.astype(np.int16) + cast, 0, 255).astype(np.uint8)

    img = Image.fromarray(base, mode="RGB")
    draw = ImageDraw.Draw(img)
    title_font = _try_font(rng.randint(28, 36))
    label_font = _try_font(rng.randint(16, 20))
    value_font = _try_font(rng.randint(16, 22))
    small_font = _try_font(14)

    doc_kind = rng.choice(["identity_card", "invoice", "receipt", "application_form"])
    titles = {
        "identity_card": "IDENTITY DOCUMENT",
        "invoice": "TAX INVOICE",
        "receipt": "PAYMENT RECEIPT",
        "application_form": "APPLICATION FORM",
    }
    title = titles[doc_kind]
    ink = (rng.randint(10, 40),) * 3
    accent = (rng.randint(20, 80), rng.randint(40, 100), rng.randint(100, 160))

    # Header bar
    draw.rectangle([40, 40, w - 40, 110], outline=accent, width=3)
    draw.text((60, 55), title, fill=accent, font=title_font)
    draw.text((60, 120), f"DOC-ID: {doc_id}", fill=ink, font=small_font)

    # Decorative line
    draw.line([(40, 150), (w - 40, 150)], fill=accent, width=2)

    n_fields = rng.randint(6, 10)
    chosen = rng.sample(_FIELD_LABELS, k=min(n_fields, len(_FIELD_LABELS)))
    boxes: List[Dict[str, Any]] = []
    fields: Dict[str, str] = {}

    y = 180
    left_col = 60
    label_col_w = 220
    for label, values in chosen:
        value = rng.choice(values)
        fields[label] = value
        # Label
        draw.text((left_col, y), f"{label}:", fill=ink, font=label_font)
        # Value box
        vx = left_col + label_col_w
        vw, vh = _measure(draw, value, value_font)
        pad_x, pad_y = 8, 6
        box = [vx - pad_x, y - pad_y, vx + vw + pad_x, y + vh + pad_y]
        # Underline for value field
        draw.line([(vx, y + vh + 4), (min(vx + max(vw, 180), w - 60), y + vh + 4)], fill=(160, 160, 160), width=1)
        draw.text((vx, y), value, fill=ink, font=value_font)
        boxes.append(
            {
                "label": label,
                "value": value,
                "x1": int(box[0]),
                "y1": int(box[1]),
                "x2": int(box[2]),
                "y2": int(box[3]),
                "kind": "field_value",
            }
        )
        y += max(48, vh + 28)
        if y > h - 120:
            break

    # Footer
    draw.line([(40, h - 80), (w - 40, h - 80)], fill=(180, 180, 180), width=1)
    draw.text((60, h - 60), "This is a synthetic authentic document for research.", fill=(120, 120, 120), font=small_font)

    # Mild JPEG-like softness already applied later; add subtle paper grain via cv2 later
    rgb = np.array(img.convert("RGB"))
    return rgb, boxes, fields


def save_authentic_document(
    out_dir: Path,
    doc_id: str,
    rng: random.Random,
    size: Tuple[int, int] = (1000, 1400),
    jpeg_quality: Optional[int] = None,
) -> Path:
    """Write image + sidecar JSON metadata; return image path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    image, boxes, fields = generate_authentic_document(doc_id, rng, size=size)
    if jpeg_quality is None:
        jpeg_quality = rng.randint(75, 95)

    img_path = out_dir / f"{doc_id}.jpg"
    meta_path = out_dir / f"{doc_id}.json"
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(img_path), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])

    meta = {
        "doc_id": doc_id,
        "fields": fields,
        "boxes": boxes,
        "jpeg_quality": jpeg_quality,
        "source": "procedural",
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return img_path


def load_external_images(root: Path, max_images: Optional[int] = None) -> List[Dict[str, Any]]:
    """Load any RGB images under root as authentic docs (no OCR boxes)."""
    if not root.exists():
        return []
    exts = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
    paths = sorted(p for p in root.rglob("*") if p.suffix.lower() in exts)
    if max_images is not None:
        paths = paths[:max_images]
    records: List[Dict[str, Any]] = []
    for i, p in enumerate(paths):
        records.append(
            {
                "doc_id": f"ext_{root.name}_{i:05d}",
                "image_path": str(p),
                "boxes": [],
                "fields": {},
                "source": root.name,
            }
        )
    return records


def build_authentic_corpus(
    data_root: Path,
    n_procedural: int,
    seed: int = 42,
    size: Tuple[int, int] = (1000, 1400),
    external_dirs: Optional[Sequence[str]] = None,
    max_external: int = 500,
) -> List[Dict[str, Any]]:
    """Create procedural docs and optionally attach external images."""
    rng = random.Random(seed)
    auth_dir = data_root / "raw" / "authentic_procedural"
    auth_dir.mkdir(parents=True, exist_ok=True)

    records: List[Dict[str, Any]] = []
    for i in range(n_procedural):
        doc_id = f"proc_{i:05d}"
        img_path = auth_dir / f"{doc_id}.jpg"
        meta_path = auth_dir / f"{doc_id}.json"
        if not img_path.exists() or not meta_path.exists():
            save_authentic_document(auth_dir, doc_id, rng, size=size)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        records.append(
            {
                "doc_id": doc_id,
                "image_path": str(img_path),
                "boxes": meta.get("boxes", []),
                "fields": meta.get("fields", {}),
                "source": "procedural",
            }
        )

    external_dirs = list(external_dirs or ["cord", "sroie", "funsd", "docs", "casia2/Au"])
    remaining = max_external
    for name in external_dirs:
        if remaining <= 0:
            break
        recs = load_external_images(data_root / "raw" / name, max_images=remaining)
        records.extend(recs)
        remaining -= len(recs)
        if recs:
            logger.info("Loaded %d external authentic images from %s", len(recs), name)

    logger.info("Authentic corpus size: %d documents", len(records))
    return records
