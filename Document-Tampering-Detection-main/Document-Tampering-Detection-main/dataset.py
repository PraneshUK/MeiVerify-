"""
Dataset - reads the Tianchi-style annotation format and produces
(forensic_stack, mask) pairs for training Stage B.

Annotation CSV has two columns:
    Path, Polygon
    9/9082ec....jpg, [[[143,359],[432,359],[437,423],[141,427]]]

The Polygon column is a JSON/py-literal list of polygons (each polygon is a
list of [x, y] points). Genuine (untampered) images may have an empty list
`[]`, which yields an all-zero mask.

If you have no ground-truth masks: diff real tampered/authentic pairs with
make_real_dataset.py (the primary path - its OCR-confirmed labels trained the
current model), or generate synthetic tampered pairs with synth_tamper() at
the bottom - copy-move / splice / removal on genuine documents, mask known
exactly by construction (the fallback when no real pairs exist).
"""

import ast
import hashlib
import os
import numpy as np
import pandas as pd
import cv2
import torch
from torch.utils.data import Dataset

from forensics import build_forensic_stack, forensic_signature, reencode_jpeg


def parse_polygons(cell):
    """Parse a Polygon cell into a list of polygons.

    The cell is a JSON/py-literal list of polygons (each a list of [x, y]
    points). Returns [] for a NaN cell (pandas reads an empty field as NaN), an
    empty list, or anything that fails to parse. Shared by the dataset loader
    and evaluate.py so both handle malformed/blank annotations identically.
    """
    if isinstance(cell, float) and np.isnan(cell):
        return []
    try:
        val = ast.literal_eval(str(cell))
        return val if val else []
    except (ValueError, SyntaxError):
        return []


def polygons_to_mask(polygons, height, width):
    """Rasterize a list of polygons into a {0,1} float32 mask."""
    mask = np.zeros((height, width), dtype=np.uint8)
    for poly in polygons:
        pts = np.asarray(poly, dtype=np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(mask, [pts], color=1)
    return mask.astype(np.float32)


def group_split(df, groups, val_frac=0.15, seed=42):
    """Split rows into train/val by group id, keeping every row that shares a
    group on the same side of the split.

    Splitting rows independently (e.g. plain random shuffle) lets a source
    document and everything derived from it (its synthetic tampered twin, or
    its real tampered pair) land on opposite sides - the model then sees that
    exact background/layout during training and is "held out" on it in name
    only, inflating val metrics. Grouping by source document id closes that.
    """
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    n_val_groups = max(1, int(round(len(uniq) * val_frac)))
    val_groups = set(uniq[:n_val_groups].tolist())
    is_val = np.array([g in val_groups for g in groups])
    return df[~is_val].reset_index(drop=True), df[is_val].reset_index(drop=True)


def _pad_to_at_least(arr, size, border_value):
    h, w = arr.shape[:2]
    pad_h, pad_w = max(0, size - h), max(0, size - w)
    if pad_h == 0 and pad_w == 0:
        return arr
    if border_value is None:
        return cv2.copyMakeBorder(arr, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
    return cv2.copyMakeBorder(arr, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT,
                              value=border_value)


def sample_tile(stack, mask, size, rng=None):
    """Crop a size x size window at native resolution (pad if the page is
    smaller than size). If the mask has tampered pixels, the crop is centered
    near them (with jitter) so the tile actually contains the edit; otherwise
    the crop location is random.

    This replaces resizing the whole page down to a fixed square, which
    squashes character strokes (and distorts aspect ratio on non-square
    pages) well past the point ELA/SRM differences survive.
    """
    rng = rng or np.random.default_rng()
    stack = _pad_to_at_least(stack, size, border_value=0.0)
    mask = _pad_to_at_least(mask, size, border_value=0)
    h, w = mask.shape[:2]

    ys, xs = np.where(mask > 0)
    if len(xs) > 0:
        jitter = size // 3
        cx = int(rng.integers(xs.min(), xs.max() + 1)) + int(rng.integers(-jitter, jitter + 1))
        cy = int(rng.integers(ys.min(), ys.max() + 1)) + int(rng.integers(-jitter, jitter + 1))
        x0 = int(np.clip(cx - size // 2, 0, w - size))
        y0 = int(np.clip(cy - size // 2, 0, h - size))
    else:
        x0 = int(rng.integers(0, w - size + 1))
        y0 = int(rng.integers(0, h - size + 1))

    return stack[y0:y0 + size, x0:x0 + size], mask[y0:y0 + size, x0:x0 + size]


class TamperSegDataset(Dataset):
    def __init__(self, csv_path, image_root, size=512, include_rgb=True,
                 geometric_aug=True, cache_dir=None, csv_weights=None,
                 check_paths=True, srm_norm="per_image", reencode_jitter=None):
        """csv_path may be a single path or a comma-separated list (e.g. to
        combine synthetic and real-diff CSVs from the same image_root).

        csv_weights: optional per-CSV mixing weights (comma string or list,
        same length/order as csv_path). Each CSV gets a share of sampling
        proportional to its weight *regardless of its row count* - per-row
        weight is csv_weight / rows_in_that_csv, exposed as self.row_weights
        for a WeightedRandomSampler. Without this, plain concatenation lets a
        large newly added dataset swamp a small curated one (e.g. the 150-pair
        real set) in every batch. None keeps the old uniform-over-rows
        behavior (row_weights is None).

        cache_dir: if set, the forensic stack for each image is built once and
        cached there as .npy, then reused every subsequent epoch. Building the
        stack (an ELA JPEG round-trip + three SRM convolutions over the full
        page) is the dominant per-sample cost and is identical across epochs,
        so caching turns an N-epoch run's Stage-A work from N passes into one.
        See _load_stack for the flip-equivariance that makes this valid. Cache
        filenames embed a hash of the image_root and the forensic settings
        (forensics.forensic_signature), so caches from different datasets or
        settings can't collide or be served stale.

        srm_norm: passed to build_forensic_stack ("per_image" or "fixed").
        Keep "per_image" with existing checkpoints; prefer "fixed" for newly
        trained models (see forensics.noise_residual). Inference must use the
        same value - train.py stores it in the checkpoint for that reason.

        reencode_jitter: optional (lo, hi) tuple. When set, each sample is
        re-encoded at a quality drawn uniformly from [lo, hi] instead of the
        fixed REENCODE_QUALITY, so the model cannot overfit one compression
        history. Randomized per sample, so it is incompatible with cache_dir
        (the cached stack would freeze one draw); constructing with both
        raises. Use for the training set only - keep validation
        deterministic."""
        paths = csv_path.split(",") if isinstance(csv_path, str) else list(csv_path)
        frames = [pd.read_csv(p) for p in paths]
        self.df = pd.concat(frames, ignore_index=True)

        self.row_weights = None
        if csv_weights is not None:
            if isinstance(csv_weights, str):
                csv_weights = [float(w) for w in csv_weights.split(",")]
            if len(csv_weights) != len(paths):
                raise ValueError(
                    f"csv_weights has {len(csv_weights)} entries for {len(paths)} CSVs")
            self.row_weights = np.concatenate([
                np.full(len(f), w / max(len(f), 1), dtype=np.float64)
                for f, w in zip(frames, csv_weights)])

        self.image_root = image_root
        # Fail fast: a missing image otherwise raises deep in __getitem__,
        # crashing a multi-hour run mid-epoch (or an epoch or more in). Verify
        # every listed path up front so a bad --image_root/CSV surfaces at
        # startup instead. (check_paths=False skips this for unit tests that
        # only exercise the row-weight math with placeholder paths.)
        if check_paths:
            missing = [p for p in self.df["Path"].astype(str)
                       if not os.path.exists(os.path.join(image_root, p))]
            if missing:
                preview = ", ".join(missing[:5])
                raise FileNotFoundError(
                    f"{len(missing)} of {len(self.df)} images listed in the "
                    f"CSV(s) are missing under image_root={image_root!r} (e.g. "
                    f"{preview}). Check --image_root and the CSV Path column.")
        self.size = size
        self.include_rgb = include_rgb
        self.geometric_aug = geometric_aug
        if reencode_jitter is not None:
            lo, hi = (int(v) for v in reencode_jitter)
            if not (1 <= lo <= hi <= 100):
                raise ValueError(f"reencode_jitter must be 1 <= lo <= hi <= 100, "
                                 f"got ({lo}, {hi})")
            if cache_dir:
                raise ValueError("reencode_jitter randomizes the forensic stack "
                                 "per sample; cache_dir would freeze one draw. "
                                 "Use one or the other.")
            reencode_jitter = (lo, hi)
        self.reencode_jitter = reencode_jitter
        self.srm_norm = srm_norm
        self.cache_dir = cache_dir
        self._cache_sig = hashlib.sha1(
            (os.path.abspath(image_root) + "|" +
             forensic_signature(include_rgb, srm_norm=srm_norm))
            .encode()).hexdigest()[:10]
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)
        self._worker_rng = None  # lazily created per DataLoader worker

    def __len__(self):
        return len(self.df)

    def _rng(self, idx):
        """RNG for augmentation and tile placement.

        Training (geometric_aug=True): one generator per DataLoader worker,
        seeded from torch.initial_seed(). The global np.random state is not
        safe here - fork-based workers all inherit the same state and would
        produce identical "random" crops/flips in every worker.

        Validation (geometric_aug=False): seeded by sample index, so every
        epoch scores the exact same tiles. Otherwise val F1 moves epoch to
        epoch just from random crop placement, and best-checkpoint selection
        is partly noise.
        """
        if not self.geometric_aug:
            return np.random.default_rng(idx)
        if self._worker_rng is None:
            self._worker_rng = np.random.default_rng(torch.initial_seed() % (2 ** 32))
        return self._worker_rng

    def _load_stack(self, rel_path, img, rng=None):
        """Return the (H, W, C) forensic stack for an image at native size.

        Built on the un-augmented page - ELA/SRM need the real
        compression/noise signal, not a downscaled or flipped proxy - and
        memoized to cache_dir when set. Geometric flips are applied to this
        result in __getitem__ rather than to the source page: the SRM kernels
        are all symmetric under h/v flip and ELA is a per-pixel residual, so
        flipping the stack equals building the stack from a flipped page (up to
        an 8x8 JPEG-block alignment effect at odd dimensions, negligible here).
        That equivalence is what lets the expensive build happen once and be
        reused across epochs.

        With reencode_jitter, the pre-stack re-encode quality is drawn from
        [lo, hi] per call (cache_dir is rejected in __init__ for this case).
        """
        if not self.cache_dir:
            if self.reencode_jitter is not None:
                lo, hi = self.reencode_jitter
                rng = rng or np.random.default_rng()
                quality = int(rng.integers(lo, hi + 1))
                img = reencode_jpeg(img, quality=quality)
            else:
                img = reencode_jpeg(img)
            return build_forensic_stack(img, include_rgb=self.include_rgb,
                                        srm_norm=self.srm_norm)
        tag = "rgb" if self.include_rgb else "forensic"
        key = rel_path.replace(os.sep, "_").replace("/", "_")
        # _cache_sig covers image_root + forensic settings; the readable tag is
        # kept purely for humans browsing the cache dir.
        cache_path = os.path.join(self.cache_dir, f"{key}.{tag}.{self._cache_sig}.npy")
        if os.path.exists(cache_path):
            return np.load(cache_path).astype(np.float32)
        stack = build_forensic_stack(reencode_jpeg(img),
                                     include_rgb=self.include_rgb,
                                     srm_norm=self.srm_norm).astype(np.float16)
        # write via a per-process temp + atomic replace so concurrent
        # DataLoader workers can't observe a half-written .npy. float16 halves
        # the on-disk footprint; values live in [0, 1] where it's ample. Cast
        # to f16 *before* returning too, so the cache-miss epoch sees the exact
        # same input as every cache-hit epoch after it.
        tmp = f"{cache_path}.{os.getpid()}.tmp"
        with open(tmp, "wb") as f:  # explicit handle: np.save won't append .npy
            np.save(f, stack)
        os.replace(tmp, cache_path)
        return stack.astype(np.float32)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        rel_path = str(row["Path"])
        path = os.path.join(self.image_root, rel_path)
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(path)
        h, w = img.shape[:2]

        polys = parse_polygons(row.get("Polygon", "[]"))
        mask = polygons_to_mask(polys, h, w)
        rng = self._rng(idx)
        stack = self._load_stack(rel_path, img, rng=rng)

        # --- geometric augmentation ONLY ---------------------------------
        # Applied to the built forensic stack (see _load_stack for why that's
        # equivalent to flipping the page). Do NOT re-JPEG, blur, mixup,
        # mosaic, or heavily color-jitter: those destroy or fabricate the
        # forensic traces we depend on.
        if self.geometric_aug:
            flip_h = rng.random() < 0.5
            flip_v = rng.random() < 0.5
            if flip_h:
                stack = stack[:, ::-1]; mask = mask[:, ::-1]
            if flip_v:
                stack = stack[::-1]; mask = mask[::-1]
            if flip_h or flip_v:  # drop the negative-stride views before cv2
                stack = np.ascontiguousarray(stack)
                mask = np.ascontiguousarray(mask)

        # Crop a native-resolution tile instead of resizing the whole page down
        # to a fixed square - see sample_tile() for why.
        stack, mask = sample_tile(stack, mask, self.size, rng=rng)

        x = torch.from_numpy(stack).permute(2, 0, 1).contiguous().float()
        y = torch.from_numpy(mask).unsqueeze(0).float()
        return x, y


# ---------------------------------------------------------------------------
# Synthetic tampering (use when you lack ground-truth masks)
# ---------------------------------------------------------------------------
def synth_tamper(image_bgr, mode="copymove", rng=None):
    """Return (tampered_image, mask) by editing a genuine document.

    modes: 'copymove' (duplicate a patch elsewhere on the same page),
           'removal'   (inpaint a patch away),
           'retype'    (erase a patch and render new glyphs over it - the
                        classic "edited digits" document fraud).
    The mask marks the edited pixels exactly. Extend with 'splice' by pasting
    from a different document, and 'aigc' by rendering new glyphs.
    """
    rng = rng or np.random.default_rng()
    img = image_bgr.copy()
    h, w = img.shape[:2]
    mask = np.zeros((h, w), np.float32)

    if mode == "retype":
        # text-line-sized patch, independent of page size (unlike the coarse
        # copymove/removal patches below - a retyped field is one line tall)
        ph = int(rng.integers(18, min(46, max(19, h // 10)) + 1))
        pw = int(rng.integers(50, min(260, max(60, w // 3)) + 1))
    else:
        ph, pw = rng.integers(12, max(13, h // 8)), rng.integers(24, max(25, w // 6))
    sy, sx = rng.integers(0, h - ph), rng.integers(0, w - pw)

    if mode == "copymove":
        dy, dx = rng.integers(0, h - ph), rng.integers(0, w - pw)
        img[dy:dy + ph, dx:dx + pw] = img[sy:sy + ph, sx:sx + pw]
        mask[dy:dy + ph, dx:dx + pw] = 1.0
    elif mode == "removal":
        patch_mask = np.zeros((h, w), np.uint8)
        patch_mask[sy:sy + ph, sx:sx + pw] = 1
        img = cv2.inpaint(img, patch_mask, 3, cv2.INPAINT_TELEA)
        mask[sy:sy + ph, sx:sx + pw] = 1.0
    elif mode == "retype":
        patch = img[sy:sy + ph, sx:sx + pw]
        bg_color = np.median(patch.reshape(-1, 3), axis=0)
        img[sy:sy + ph, sx:sx + pw] = bg_color

        digits = "0123456789"
        text = "".join(digits[i] for i in rng.integers(0, len(digits), size=int(rng.integers(4, 9))))
        text_color = tuple(int(c) for c in rng.integers(10, 60, size=3))

        font_scale = max(0.35, (ph * 0.55) / 22.0)
        thickness = max(1, int(round(font_scale * 1.8)))
        (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        if tw > pw - 4:
            font_scale *= (pw - 4) / max(tw, 1)
            thickness = max(1, int(round(font_scale * 1.8)))

        cv2.putText(img, text, (sx + 2, sy + ph - max(2, int(ph * 0.22))),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_color,
                    thickness, cv2.LINE_AA)
        mask[sy:sy + ph, sx:sx + pw] = 1.0
    return img, mask


if __name__ == "__main__":
    # Self-test of the synthetic generator (no files needed).
    fake_doc = np.random.randint(0, 255, (256, 512, 3), dtype=np.uint8)
    t, m = synth_tamper(fake_doc, "copymove")
    print("copymove mask coverage:", float(m.mean()))
    t, m = synth_tamper(fake_doc, "removal")
    print("removal  mask coverage:", float(m.mean()))
    t, m = synth_tamper(fake_doc, "retype")
    print("retype   mask coverage:", float(m.mean()))

    # sample_tile: tile must contain the tampered pixels and be exactly
    # size x size even when the source is smaller than size (padding path)
    # or the mask sits near an edge (clamped crop path).
    stack = np.random.rand(256, 512, 7).astype(np.float32)
    mask = np.zeros((256, 512), np.float32)
    mask[10:20, 500:510] = 1.0  # near the right edge
    s_tile, m_tile = sample_tile(stack, mask, size=384)
    assert s_tile.shape[:2] == (384, 384) and m_tile.shape == (384, 384)
    assert m_tile.sum() > 0, "tile must contain the tampered region"

    small_stack = np.random.rand(64, 64, 7).astype(np.float32)
    small_mask = np.zeros((64, 64), np.float32)
    s_tile2, m_tile2 = sample_tile(small_stack, small_mask, size=128)
    assert s_tile2.shape[:2] == (128, 128) and m_tile2.shape == (128, 128)

    # csv_weights: each CSV must get a per-row weight of csv_weight / its row
    # count, so a big CSV can't swamp a small one just by having more rows.
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        big = os.path.join(td, "big.csv")
        small = os.path.join(td, "small.csv")
        pd.DataFrame({"Path": [f"b{i}.jpg" for i in range(100)],
                      "Polygon": ["[]"] * 100}).to_csv(big, index=False)
        pd.DataFrame({"Path": [f"s{i}.jpg" for i in range(10)],
                      "Polygon": ["[]"] * 10}).to_csv(small, index=False)
        # check_paths=False: these CSV rows are placeholder names with no
        # backing image files - the test only exercises the row-weight math.
        ds = TamperSegDataset(f"{big},{small}", td, csv_weights="1.0,1.0",
                              check_paths=False)
        assert len(ds.row_weights) == 110
        big_share = ds.row_weights[:100].sum()
        small_share = ds.row_weights[100:].sum()
        assert abs(big_share - small_share) < 1e-9, \
            "equal csv_weights must give each CSV an equal total share"
        ds_uniform = TamperSegDataset(f"{big},{small}", td, check_paths=False)
        assert ds_uniform.row_weights is None

        # check_paths=True (default): a CSV pointing at a nonexistent image must
        # fail loudly at construction, not mid-epoch.
        try:
            TamperSegDataset(big, td)
            raise AssertionError("expected FileNotFoundError for missing images")
        except FileNotFoundError:
            pass
    print("csv_weights per-source shares OK")

    # group_split: rows sharing a group id must never straddle the split.
    paths = [f"img_{i}.jpg" for i in range(20)]
    groups = [f"doc_{i // 2}" for i in range(20)]  # pairs share a group
    df = pd.DataFrame({"Path": paths, "Group": groups})
    train_df, val_df = group_split(df, groups, val_frac=0.3, seed=0)
    train_groups = set(train_df["Group"])
    val_groups = set(val_df["Group"])
    assert not (train_groups & val_groups), "a group leaked across the split"
    print("OK")
