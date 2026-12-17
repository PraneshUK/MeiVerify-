"""Torch Datasets with deterministic source-document splits."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from docverify.utils.logging import get_logger

logger = get_logger(__name__)


def load_manifest(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def assert_no_doc_overlap(split_doc_ids: Dict[str, Sequence[str]]) -> None:
    """Raise if any source document ID appears in more than one split."""
    splits = list(split_doc_ids.keys())
    for i, a in enumerate(splits):
        for b in splits[i + 1 :]:
            overlap = set(split_doc_ids[a]) & set(split_doc_ids[b])
            if overlap:
                raise AssertionError(
                    f"Document ID overlap between '{a}' and '{b}': {sorted(list(overlap))[:10]}"
                )


class TamperDataset:
    """Image + binary mask + image-level label.

    Works with or without torch installed at import time for light scripts;
    returns torch tensors when torch is available and ``as_tensor=True``.
    """

    def __init__(
        self,
        data_root: Path | str,
        split: str = "train",
        transform: Optional[Callable] = None,
        as_tensor: bool = True,
        relabel_empty_crops: bool = False,
    ) -> None:
        self.data_root = Path(data_root)
        self.split = split
        self.transform = transform
        self.as_tensor = as_tensor
        # Only for training: empty-mask crops from tampered pages become label 0.
        # Never enable on val/test — that corrupts document-level metrics.
        self.relabel_empty_crops = relabel_empty_crops
        manifest = self.data_root / "processed" / split / "manifest.jsonl"
        if not manifest.exists():
            raise FileNotFoundError(
                f"Manifest not found: {manifest}. Run scripts/prepare_data.py first."
            )
        self.records = load_manifest(manifest)
        logger.info(
            "TamperDataset split=%s n=%d relabel_empty_crops=%s",
            split,
            len(self.records),
            relabel_empty_crops,
        )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.records[idx]
        img_path = self.data_root / rec["image_path"]
        mask_path = self.data_root / rec["mask_path"]
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(img_path)
        image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            mask = np.zeros(image.shape[:2], dtype=np.uint8)
        mask = (mask > 127).astype(np.uint8)
        label = int(rec["label"])

        if self.transform is not None:
            transformed = self.transform(image=image, mask=mask)
            image = transformed["image"]
            mask = transformed["mask"]

        # After crop (train only): if no positive mask remains, this crop is
        # authentic content — avoids teaching "tampered" on clean patches.
        if (
            self.relabel_empty_crops
            and isinstance(mask, np.ndarray)
            and label == 1
            and mask.max() == 0
        ):
            label = 0

        sample: Dict[str, Any] = {
            "image": image,
            "mask": mask,
            "label": label,
            "sample_id": rec["sample_id"],
            "source_doc_id": rec["source_doc_id"],
            "manip_type": rec.get("manip_type", "unknown"),
        }

        if self.as_tensor:
            import torch

            if isinstance(image, np.ndarray):
                # HWC uint8 -> CHW float32 [0,1]
                t = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
                sample["image"] = t
            if isinstance(mask, np.ndarray):
                sample["mask"] = torch.from_numpy(mask.astype(np.float32))
            sample["label"] = torch.tensor(label, dtype=torch.float32)

        return sample


def get_split_doc_ids(data_root: Path | str) -> Dict[str, List[str]]:
    path = Path(data_root) / "processed" / "split_doc_ids.json"
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))
