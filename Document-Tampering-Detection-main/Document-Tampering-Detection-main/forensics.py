"""
Stage A - Forensic feature streams.

Tampering leaves traces that are invisible to the eye but present in the image
statistics. Because the documents are JPEGs, two cheap and effective streams are:

  * ELA  (Error Level Analysis)  - exposes regions with a different JPEG
          compression history (splices, pasted text).
  * SRM  (noise residual)        - high-pass / steganalysis filters expose local
          noise inconsistencies from pasted or synthesized content.

These are stacked with RGB and fed to the segmentation network (Stage B).

Nothing here needs training; you can run it on any JPEG today.
"""

import io
import numpy as np
from PIL import Image
import cv2


# Default forensic-build parameters, defined once so every place that must agree
# on them - the build functions, their callers, and forensic_signature() (which
# hashes them into the on-disk cache key) - reads the same value. If these lived
# only as per-function default literals, changing one (say reencode_jpeg's
# quality) would silently serve stale caches, because forensic_signature's own
# default wouldn't change with it.
REENCODE_QUALITY = 92
ELA_QUALITY = 90
SRM_NORM = "per_image"


# ---------------------------------------------------------------------------
# JPEG quality normalization
# ---------------------------------------------------------------------------
def reencode_jpeg(image_bgr: np.ndarray, quality: int = REENCODE_QUALITY) -> np.ndarray:
    """Re-encode at a fixed JPEG quality to strip the original save quality.

    Authentic and tampered source images in this project were not saved at
    the same JPEG quality (confirmed via quantization tables: every authentic
    image differs from every tampered image of the same doctype by a
    constant amount, even on pixels with identical, unedited content) - a
    page-wide shortcut ELA/SRM would latch onto instead of the local edit.
    Re-encoding every image to one shared quality before building the
    forensic stack removes that confound. Mirrors the same fix already used
    for label generation in make_real_dataset.py's diff_candidates().
    """
    ok, buf = cv2.imencode(".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("cv2.imencode failed to JPEG-encode the image")
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


# ---------------------------------------------------------------------------
# Error Level Analysis
# ---------------------------------------------------------------------------
def error_level_analysis(image_bgr: np.ndarray, quality: int = 90,
                         scale: float = 15.0) -> np.ndarray:
    """Return a single-channel float32 ELA map in [0, 1].

    We re-encode the image as JPEG at a known quality, decode it, and take the
    absolute difference from the input. Regions edited after the original
    compression compress differently and therefore show a larger residual.
    """
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)

    buf = io.BytesIO()
    pil.save(buf, "JPEG", quality=quality)
    buf.seek(0)
    recompressed = np.asarray(Image.open(buf).convert("RGB"))

    diff = np.abs(rgb.astype(np.float32) - recompressed.astype(np.float32))
    ela = diff.max(axis=2) * (scale / 255.0)
    return np.clip(ela, 0.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# SRM-style noise residual
# ---------------------------------------------------------------------------
# Three classic steganalysis high-pass kernels (Fridrich & Kodovsky, SRM).
_SRM_KERNELS = [
    np.array([[0, 0, 0, 0, 0],
              [0, -1, 2, -1, 0],
              [0, 2, -4, 2, 0],
              [0, -1, 2, -1, 0],
              [0, 0, 0, 0, 0]], np.float32) / 4.0,
    np.array([[-1, 2, -2, 2, -1],
              [2, -6, 8, -6, 2],
              [-2, 8, -12, 8, -2],
              [2, -6, 8, -6, 2],
              [-1, 2, -2, 2, -1]], np.float32) / 12.0,
    np.array([[0, 0, 0, 0, 0],
              [0, 0, 0, 0, 0],
              [0, 1, -2, 1, 0],
              [0, 0, 0, 0, 0],
              [0, 0, 0, 0, 0]], np.float32) / 2.0,
]


def noise_residual(image_bgr: np.ndarray, norm: str = "per_image",
                   fixed_scale: float = 32.0) -> np.ndarray:
    """Return a 3-channel float32 noise-residual map, normalized to [0, 1].

    Each channel is the response of one SRM high-pass kernel on the grayscale
    image. Pasted / retyped / generated content typically has a different
    residual signature than its surroundings.

    norm:
      * "per_image" (default) - divide each channel by its own max. This is
        what every shipped checkpoint (tamper_seg*.pth) was trained on, but it
        makes the feature scale image-dependent: the same physical residual
        gets a different value depending on the single strongest response
        elsewhere on the page - the same kind of page-level confound
        reencode_jpeg() exists to remove.
      * "fixed" - divide by `fixed_scale` and clip, so identical residuals map
        to identical values across images and tiles. Prefer this for newly
        trained models, but do NOT switch it under an existing checkpoint:
        it shifts the input distribution the weights were fit to. 32.0 is a
        starting point - validate against your data before training.
    """
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    chans = []
    for k in _SRM_KERNELS:
        r = np.abs(cv2.filter2D(gray, ddepth=cv2.CV_32F, kernel=k))
        if norm == "fixed":
            r = np.clip(r / fixed_scale, 0.0, 1.0)
        else:
            m = r.max() if r.max() > 1e-6 else 1.0
            r = r / m
        chans.append(r)
    return np.stack(chans, axis=2).astype(np.float32)


# ---------------------------------------------------------------------------
# Copy-move self-similarity
# ---------------------------------------------------------------------------
def copy_move_similarity(image_bgr: np.ndarray, min_distance: float = 40.0,
                         offset_bin: float = 8.0, min_cluster: int = 6,
                         blur_sigma: float = 15.0, n_features: int = 1500) -> np.ndarray:
    """Single-channel float32 copy-move suspicion map in [0, 1].

    ELA and SRM are blind to copy-move by construction: a duplicated patch is
    literally the same pixels as its source, so it carries the same
    compression history and noise fingerprint - there is nothing for those
    two streams to see (confirmed empirically: synthetic copy-move samples
    got near-zero predicted pixels from the ELA/SRM-only model).

    This looks for self-similarity instead (classic Fridrich-style
    block-matching, done here with ORB keypoints for speed): match keypoints
    against every other keypoint in the same image, keep only pairs
    separated by more than `min_distance` (nearby texture repetition isn't
    suspicious - e.g. adjacent characters of the same font), then bucket
    matches by their (dx, dy) displacement. A genuine copy-move moves one
    whole patch by a single consistent offset, so its inlier pairs pile up in
    one displacement bucket.

    NOT currently wired into build_forensic_stack - left as a standalone
    function pending a better false-positive filter. Tuned against this
    project's val copy-move samples (Data/train/synth/*_copymove_*.jpg) it
    only reaches ~5/9 true positives even after loosening min_cluster to 3-4,
    and at that threshold it also fires on clean, untampered documents:
    max offset-bucket size on 8 authentic (zero-tamper) samples ranged
    23-78, well above the min_cluster needed to catch the real (small)
    forgeries in this dataset.

    Three follow-up fixes were tried and all failed to separate the two
    distributions (30-sample max-bucket-size comparison, copymove vs.
    authentic):
      1. Raw bucket count: copymove mean 16.8 vs. authentic mean 18.9
         (max 63) - no separation, authentic is if anything higher.
      2. Suppressing keypoints on Hough-detected straight lines (to drop
         ruled borders): copymove mean dropped to 13.2, authentic only to
         17.6 (max 64) - made it worse, not better.
      3. Requiring high local pixel-patch correlation (NCC >= 0.9) at each
         matched pair, to demand near-pixel-identical duplication rather
         than just descriptor similarity: copymove mean 7.1 (max 13) vs.
         authentic mean 9.5 (max 25) - still overlapping.
      4. Restricting candidate keypoints to inside OCR-detected text boxes
         (attribution.detect_text), on the theory that real forgeries
         duplicate text, not decoration: authentic mean 10.9 (max 25),
         essentially unchanged from (3).
    Root cause: these synthetic templates contain design elements (borders,
    repeated field labels, decorative rules) that are *genuinely
    pixel-identical* repeats by construction - not just visually similar -
    so no amount of "is this really the same pixels" filtering distinguishes
    them from an actual copy-move edit; the distinguishing signal would have
    to be semantic (this repeat is part of the template design vs. this
    repeat duplicates content that should only appear once), which none of
    the above features encode. A per-template calibration pass (flag only
    displacement vectors that do NOT recur across a corpus of known-authentic
    documents of the same layout) is the most promising untried direction,
    but is template-corpus-dependent rather than a general-purpose feature -
    scope it only if per-template calibration data is available. In the
    meantime, attribution.py's style_score (font-size/stroke-width outlier
    check) is the better-validated complementary signal for copy-move: it
    doesn't depend on pixel self-similarity at all, and a patch genuinely
    moved from elsewhere on the page will often carry the wrong font metrics
    for its new context.
    """
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    heat = np.zeros((h, w), np.float32)

    orb = cv2.ORB_create(nfeatures=n_features)
    kps, descs = orb.detectAndCompute(gray, None)
    if descs is None or len(kps) < 2 * min_cluster:
        return heat

    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    matches = bf.knnMatch(descs, descs, k=2)  # k=2: skip the trivial self-match

    pts = np.array([kp.pt for kp in kps], dtype=np.float32)
    buckets = {}
    for m_list in matches:
        for m in m_list:
            if m.queryIdx == m.trainIdx:
                continue
            p1, p2 = pts[m.queryIdx], pts[m.trainIdx]
            if np.hypot(*(p1 - p2)) < min_distance:
                continue
            dx, dy = p2 - p1
            key = (round(dx / offset_bin), round(dy / offset_bin))
            buckets.setdefault(key, []).append((p1, p2))
            break  # nearest valid neighbor only, per keypoint

    for pairs in buckets.values():
        if len(pairs) < min_cluster:
            continue
        for p1, p2 in pairs:
            cv2.circle(heat, (int(p1[0]), int(p1[1])), 6, 1.0, -1)
            cv2.circle(heat, (int(p2[0]), int(p2[1])), 6, 1.0, -1)

    if heat.max() > 0:
        heat = cv2.GaussianBlur(heat, (0, 0), blur_sigma)
        heat /= heat.max()
    return heat.astype(np.float32)


# ---------------------------------------------------------------------------
# Assemble the full input tensor
# ---------------------------------------------------------------------------
def build_forensic_stack(image_bgr: np.ndarray,
                         include_rgb: bool = True,
                         ela_quality: int = ELA_QUALITY,
                         srm_norm: str = SRM_NORM) -> np.ndarray:
    """Stack RGB + ELA + noise-residual into an (H, W, C) float32 array in [0,1].

    Channel layout (default): [R, G, B, ELA, SRM0, SRM1, SRM2]  -> 7 channels.
    Set include_rgb=False to feed forensic streams only. srm_norm is passed
    through to noise_residual() - keep the default with existing checkpoints
    (see its docstring).

    copy_move_similarity() is deliberately not included here - see its
    docstring for why it isn't reliable enough yet on this document set.
    """
    ela = error_level_analysis(image_bgr, quality=ela_quality)[..., None]
    srm = noise_residual(image_bgr, norm=srm_norm)

    if include_rgb:
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        return np.concatenate([rgb, ela, srm], axis=2)
    return np.concatenate([ela, srm], axis=2)


def stack_num_channels(include_rgb: bool = True) -> int:
    """Number of channels build_forensic_stack produces (for model in_channels)."""
    return 7 if include_rgb else 4


def forensic_signature(include_rgb: bool = True,
                       reencode_quality: int = REENCODE_QUALITY,
                       ela_quality: int = ELA_QUALITY,
                       srm_norm: str = SRM_NORM) -> str:
    """Short hash of every setting a cached forensic stack depends on.

    dataset.py embeds this (plus the image root) in cache filenames, so a
    cache built under one forensic configuration or dataset root can never be
    silently served under another - previously the key was the relative image
    path alone, which collided across roots ("train/img_001.jpg" in two
    datasets) and went stale if these parameters changed. The defaults are the
    module-level REENCODE_QUALITY/ELA_QUALITY/SRM_NORM constants the build path
    actually uses, so the hash tracks them automatically if they change.
    """
    import hashlib
    sig = f"rgb={include_rgb}|req={reencode_quality}|elaq={ela_quality}|srm={srm_norm}"
    return hashlib.sha1(sig.encode()).hexdigest()[:10]


if __name__ == "__main__":
    # Tiny self-test on a synthetic image (no external file needed).
    img = np.random.randint(0, 255, (128, 256, 3), dtype=np.uint8)
    stack = build_forensic_stack(img)
    print("forensic stack shape:", stack.shape,
          "range:", float(stack.min()), float(stack.max()))
    assert stack.shape[2] == stack_num_channels()
    print("OK")
