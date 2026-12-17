"""
Build (candidate) Stage-B masks from real tampered/authentic pairs.

Data/train/authentic/<doctype>_auth_<i>.jpg and
Data/train/tampered/<doctype>_tamp_<i>.jpg are pixel-aligned renders of the
same document instance (same dimensions) - diffing an aligned pair recovers
an approximate ground-truth mask directly from real tampering, no synthesis
needed, which is exactly what closes the synthetic/real domain gap
synth_tamper() (see make_synth_dataset.py) can't.

IMPORTANT - this is a candidate generator, not an auto-labeler. Naive abs-diff
is noisy (recompression differences ring along every glyph edge; some pages
show a near-full-page mismatch from independent texture noise), and even
after cleaning that up, spot-checking showed the *largest remaining
component still isn't always the tampered field*:
  - marksheet_0 and marksheet_2 (different students, different marks) both
    produce the identical top candidate box - a fixed template-rendering
    artifact, not an edit (a real edit varies by document instance).
  - payslip_0's top candidate sits in the header/address area, not at the
    actual "Net Payable" field further down the page.
Trusting the top candidate blindly would mislabel a meaningful fraction of
pairs - worse than no real masks at all, since wrong supervision actively
teaches the wrong thing. So by default this script only writes review
artifacts (an overlay image with every surviving candidate box, ranked, plus
a JSON of the same).

Two ways to then write trainable train_real.csv / val_real.csv (both
group-split so a pair never straddles train/val):
  * --accept_ocr_diff (recommended): keep only candidates whose OCR'd text
    actually changed vs. the authentic page, so rendering artifacts like a
    constant "Human Resources" line are dropped and the whole edited field
    (not half a name) is captured. See ocr_diff_boxes(). Needs EasyOCR.
  * --accept_top1: take the single top-ranked diff candidate per pair. Faster,
    no OCR, but mislabels the doc types above - spot-check overlays first.

Pairs are found two ways:
  * filename convention (default): authentic/<doctype>_auth_<i>.jpg matched
    to tampered/<doctype>_tamp_<i>.jpg under --root.
  * --pairs_csv manifest: a CSV with columns `tampered, authentic`
    (+ optional `doctype`, `group`), paths relative to --root or absolute -
    so new data works as-is, without renaming files to the convention.

Alignment: by default a pair must be pixel-aligned (same dimensions). When
shapes differ - or --align is passed - the authentic page is registered onto
the tampered one first (ORB keypoints + RANSAC homography, register_pair()),
which makes near-aligned scans/renders usable instead of silently skipped.
Registration only has to be good to a few pixels: the diff-candidate filters
and the OCR-diff confirmation both tolerate small residual misalignment (the
OCR gate compares text content, not pixels), and label boxes come from the
tampered page's own OCR, never from the warped authentic.

Usage:
    python make_real_dataset.py --root Data/train
    # look at Data/train/real_review/*_overlay.jpg (green = OCR-confirmed edit,
    # magenta = unconfirmed top-1 fallback worth a manual check), then:
    python make_real_dataset.py --root Data/train --accept_ocr_diff
    # or with a manifest of arbitrarily named/located pairs:
    python make_real_dataset.py --root Data/newset --pairs_csv pairs.csv \
        --align --accept_ocr_diff
"""

import argparse
import glob
import json
import os
import re
from difflib import SequenceMatcher

import cv2
import numpy as np
import pandas as pd

from attribution import detect_text_easyocr
from dataset import group_split
from forensics import reencode_jpeg


def diff_candidates(auth_img, tamp_img, quality=92, hot_thresh=30, close_k=7,
                    min_area_frac=0.0002, max_area_frac=0.10, max_bbox_frac=0.85,
                    min_height=12, max_aspect=30.0, min_mean_diff=20.0):
    """Return candidate tamper boxes [(x, y, w, h, score), ...], best first.

    Getting a usable candidate list took two rounds of filtering, both
    justified by diffing real pairs during development:

    1. Re-encode both images at the same JPEG quality before diffing (removes
       the global recompression bias that otherwise makes every glyph edge on
       the page ring slightly differently), then drop components whose
       bounding box spans almost the whole page (global artifact, not a field
       edit) or whose area falls outside [min_area_frac, max_area_frac].
       This alone still isn't enough: even after it, the single largest
       surviving component was the actual tampered field on some doc types
       but a fixed template-rendering artifact on others (two different
       marksheet instances produced the *identical* top box; a payslip's top
       box sat in the header, not the real "Net Payable" field near the
       bottom) - ranking by raw pixel count can't tell a genuine content
       swap from antialiasing/rendering jitter that happens to cover a
       similar-sized area.

    2. What does separate them is diff *magnitude*, not area: a real content
       replacement (different glyphs entirely) measured ~35-250 mean
       abs-diff intensity inside its box on real samples, while rendering
       jitter on unchanged text measured ~10-11 in the same boxes. Ranking by
       mean diff (and dropping components below min_mean_diff, plus
       excluding thin hairline-shaped boxes via min_height/max_aspect) is
       what actually pushed the real tampered field back into the candidate
       list instead of being outranked by noise.

    This still isn't reliable enough to trust as automatic ground truth (see
    module docstring) - it's a shortlist for a human to confirm from the
    overlay image, not a final answer.
    """
    a = reencode_jpeg(auth_img, quality)
    t = reencode_jpeg(tamp_img, quality)
    diff = cv2.absdiff(a, t).sum(axis=2)
    H, W = diff.shape
    hot = (diff > hot_thresh).astype(np.uint8)
    hot = cv2.morphologyEx(hot, cv2.MORPH_CLOSE, np.ones((close_k, close_k), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(hot)

    candidates = []
    for x, y, bw, bh, area in stats[1:]:
        if bw > max_bbox_frac * W and bh > max_bbox_frac * H:
            continue
        frac = area / (H * W)
        if frac < min_area_frac or frac > max_area_frac:
            continue
        if bh < min_height or (bw / max(bh, 1)) > max_aspect:
            continue
        region = diff[y:y + bh, x:x + bw]
        mean_diff = float(region.mean())
        if mean_diff < min_mean_diff:
            continue
        candidates.append((int(x), int(y), int(bw), int(bh), round(mean_diff, 1)))
    candidates.sort(key=lambda c: c[4], reverse=True)
    return candidates


def _find_authentic_pair(tamp_path, auth_dir):
    stem = os.path.basename(tamp_path)
    auth_name = re.sub(r"_tamp_", "_auth_", stem)
    auth_path = os.path.join(auth_dir, auth_name)
    return auth_path if os.path.exists(auth_path) else None


def register_pair(auth_img, tamp_img, min_matches=25, ransac_thresh=3.0):
    """Warp the authentic page onto the tampered page's pixel grid.

    ORB keypoints matched across the pair + RANSAC homography. Relaxes the
    hard "pixel-aligned, same dimensions" requirement to "same document,
    roughly the same view": rescaled renders and straight-on rescans become
    diffable. Returns the warped authentic image, or None when registration
    isn't trustworthy (too few keypoints/inliers) - a None must SKIP the
    pair, because diffing a badly warped page would label the whole page as
    tampered.

    Border pixels the warp pulls from outside the authentic frame are
    replicated; a thin rim of junk there is dropped by diff_candidates'
    near-full-page and area filters.
    """
    g_auth = cv2.cvtColor(auth_img, cv2.COLOR_BGR2GRAY)
    g_tamp = cv2.cvtColor(tamp_img, cv2.COLOR_BGR2GRAY)
    orb = cv2.ORB_create(nfeatures=4000)
    k1, d1 = orb.detectAndCompute(g_auth, None)
    k2, d2 = orb.detectAndCompute(g_tamp, None)
    if d1 is None or d2 is None or len(k1) < min_matches or len(k2) < min_matches:
        return None
    matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(d1, d2)
    if len(matches) < min_matches:
        return None
    matches = sorted(matches, key=lambda m: m.distance)
    src = np.float32([k1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst = np.float32([k2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
    H, inliers = cv2.findHomography(src, dst, cv2.RANSAC, ransac_thresh)
    if H is None or inliers is None or int(inliers.sum()) < min_matches:
        return None
    h, w = tamp_img.shape[:2]
    return cv2.warpPerspective(auth_img, H, (w, h),
                               flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)


def iter_pairs(args):
    """Yield (tamp_path, auth_path, group_id, doctype_or_None) for every pair.

    Two sources: the authentic/-tampered/ filename convention (default), or a
    --pairs_csv manifest with columns `tampered, authentic` and optional
    `doctype` / `group`. Manifest paths may be absolute or relative to --root.
    """
    if args.pairs_csv:
        mf = pd.read_csv(args.pairs_csv)
        mf.columns = [c.strip().lower() for c in mf.columns]
        for col in ("tampered", "authentic"):
            if col not in mf.columns:
                raise SystemExit(f"--pairs_csv needs a '{col}' column "
                                 f"(found: {list(mf.columns)})")

        def resolve(p):
            p = str(p)
            return p if os.path.isabs(p) else os.path.join(args.root, p)

        for _, row in mf.iterrows():
            tamp_path = resolve(row["tampered"])
            auth_path = resolve(row["authentic"])
            stem = os.path.splitext(os.path.basename(tamp_path))[0]
            group = str(row["group"]) if "group" in mf.columns and \
                not pd.isna(row.get("group")) else stem
            doctype = str(row["doctype"]) if "doctype" in mf.columns and \
                not pd.isna(row.get("doctype")) else None
            yield tamp_path, auth_path, group, doctype
        return

    auth_dir = os.path.join(args.root, "authentic")
    tamp_dir = os.path.join(args.root, "tampered")
    tamp_paths = sorted(glob.glob(os.path.join(tamp_dir, "*.jpg")))
    if not tamp_paths:
        raise SystemExit(f"no tampered images found under {tamp_dir} "
                         f"(and no --pairs_csv given)")
    for tamp_path in tamp_paths:
        auth_path = _find_authentic_pair(tamp_path, auth_dir)
        if auth_path is None:
            continue
        stem = os.path.splitext(os.path.basename(tamp_path))[0]
        group = re.sub(r"(_auth_|_tamp_)", "_pair_", stem)
        yield tamp_path, auth_path, group, None


def _norm_text(s):
    """Casefold and drop everything but alphanumerics, so OCR noise on spacing
    or punctuation of *unchanged* text doesn't register as a content change."""
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def _is_content_change(a_norm, t_norm, ratio_thresh=0.6):
    """True when the tampered-box text is a real content edit vs. the authentic
    text - not merely the same words the OCR grouped differently between the two
    saves, and not minor OCR noise on unchanged text.

    The two aligned images were saved at different JPEG qualities, so the OCR
    splits lines into boxes differently on each: an unchanged line reads as one
    wide authentic box ("are pleased to offer you the position") but three
    tampered boxes ("are pleased" / "to offer you" / "the position"). Naive
    string inequality flags all three as edits. Two cheap tests kill that
    without dropping real edits (validated on offer_letter/degree/payslip/
    marksheet pairs): the differing text is not a *content* change if one side
    is a substring of the other (same words, different grouping) or the two are
    highly similar character-for-character (OCR noise like Enaineer/Engineer).
    """
    if not t_norm:
        return False
    if not a_norm:
        return True                       # text present in tamp, absent in auth
    if t_norm in a_norm or a_norm in t_norm:
        return False                      # same content, different OCR grouping
    return SequenceMatcher(None, a_norm, t_norm).ratio() < ratio_thresh


def _intersect_area(a, b):
    """Overlap area of two (x, y, w, h[, ...]) boxes (extra fields ignored)."""
    ax, ay, aw, ah = a[:4]
    bx, by, bw, bh = b[:4]
    x0, y0 = max(ax, bx), max(ay, by)
    x1, y1 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    return max(0, x1 - x0) * max(0, y1 - y0)


def _merge_boxes(boxes, x_gap=18, y_gap=8):
    """Union boxes that touch (within a small gap) into one bounding box, so a
    field OCR'd as several sub-words becomes a single mask rectangle."""
    n = len(boxes)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    grown = [(x - x_gap, y - y_gap, w + 2 * x_gap, h + 2 * y_gap)
             for (x, y, w, h) in boxes]
    for i in range(n):
        for j in range(i + 1, n):
            if _intersect_area(grown[i], grown[j]) > 0:
                parent[find(i)] = find(j)

    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(boxes[i])
    merged = []
    for g in groups.values():
        x0 = min(b[0] for b in g); y0 = min(b[1] for b in g)
        x1 = max(b[0] + b[2] for b in g); y1 = max(b[1] + b[3] for b in g)
        merged.append((x0, y0, x1 - x0, y1 - y0))
    return merged


def ocr_diff_boxes(auth_img, tamp_img, cands, gpu=None):
    """Confirmed content-edit boxes from an aligned pair, via OCR-diff.

    A diff candidate only says pixels changed *somewhere*; it can't separate a
    real content edit (a retyped name / mark / salary) from sub-pixel rendering
    jitter on unchanged template text - which is why --accept_top1's top box
    sometimes landed on a constant string like "Human Resources" rather than
    the real edit (see module docstring). Because the pair is pixel-aligned,
    OCR settles it directly, with two gates a box must pass:

      1. it overlaps a diff candidate (pixels really changed under this text),
      2. its recognized text differs from the *same region* of the authentic
         page (the content changed, not just the rendering).

    Kept boxes are merged per field. Using the OCR line box - not the raw diff
    blob - as the mask also fixes partial coverage (a diff blob once spanned
    only "Kaul" of the retyped name "Liam Kaul").

    Note the two-image requirement is inherent to *label generation*: it needs a
    pixel-aligned authentic/tampered pair. The Stage-B model it supervises runs
    on single, unpaired images at inference - the pairs are only scaffolding.
    """
    t_boxes, t_texts = detect_text_easyocr(tamp_img, gpu=gpu)
    a_boxes, a_texts = detect_text_easyocr(auth_img, gpu=gpu)
    kept = []
    for tb, tt in zip(t_boxes, t_texts):
        if not any(_intersect_area(tb, c) > 0 for c in cands):
            continue  # gate 1: no pixel change under this text box
        t_area = max(1, tb[2] * tb[3])
        a_here = " ".join(at for ab, at in zip(a_boxes, a_texts)
                          if _intersect_area(tb, ab) >= 0.15 * t_area)
        if _is_content_change(_norm_text(a_here), _norm_text(tt)):  # gate 2
            kept.append(tb)
    return _merge_boxes(kept)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="Data/train",
                    help="folder containing authentic/ and tampered/ (or the "
                         "base that --pairs_csv paths are relative to)")
    ap.add_argument("--pairs_csv", default=None,
                    help="manifest CSV with columns tampered,authentic"
                         "[,doctype][,group] instead of the filename "
                         "convention - new data needs no renaming")
    ap.add_argument("--align", action="store_true",
                    help="register the authentic page onto the tampered one "
                         "(ORB+RANSAC homography) before diffing; automatic "
                         "when the pair's dimensions differ")
    ap.add_argument("--val_frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--accept_top1", action="store_true",
                    help="write train_real.csv / val_real.csv using the top "
                         "candidate per pair as ground truth - only do this "
                         "after spot-checking real_review/*_overlay.jpg")
    ap.add_argument("--accept_ocr_diff", action="store_true",
                    help="write train_real.csv / val_real.csv from OCR-diff "
                         "confirmed edit boxes (keeps only candidates whose "
                         "text actually changed vs. the authentic page, "
                         "dropping rendering artifacts like a constant 'Human "
                         "Resources'); more reliable than --accept_top1, needs "
                         "EasyOCR. Confirmed boxes are drawn green on overlays.")
    args = ap.parse_args()

    review_dir = os.path.join(args.root, "real_review")
    os.makedirs(review_dir, exist_ok=True)

    rows, groups, all_candidates = [], [], {}
    dropped_stems, fallback_stems = [], []
    n_no_candidates = n_pairs_seen = n_align_failed = 0
    for tamp_path, auth_path, group, doctype in iter_pairs(args):
        n_pairs_seen += 1
        auth_img = cv2.imread(auth_path, cv2.IMREAD_COLOR)
        tamp_img = cv2.imread(tamp_path, cv2.IMREAD_COLOR)
        if auth_img is None or tamp_img is None:
            continue
        if args.align or auth_img.shape != tamp_img.shape:
            auth_img = register_pair(auth_img, tamp_img)
            if auth_img is None:
                stem = os.path.basename(tamp_path)
                print(f"SKIP {stem}: registration failed (too few reliable "
                      f"keypoint matches) - can't trust a diff on this pair")
                n_align_failed += 1
                continue

        cands = diff_candidates(auth_img, tamp_img)
        stem = os.path.splitext(os.path.basename(tamp_path))[0]
        all_candidates[stem] = cands
        if not cands:
            n_no_candidates += 1

        # Which boxes become the tampered-page mask depends on the mode:
        # OCR-diff confirmed edits (best), else the single top diff candidate.
        used_fallback = False
        if args.accept_ocr_diff:
            tamp_boxes = ocr_diff_boxes(auth_img, tamp_img, cands)
            if not tamp_boxes and cands:
                tamp_boxes = [cands[0][:4]]  # fallback: keep the top candidate
                used_fallback = True
        else:
            tamp_boxes = [cands[0][:4]] if cands else []

        overlay = tamp_img.copy()
        for i, (x, y, w, h, score) in enumerate(cands):
            color = (0, 0, 255) if i == 0 else (0, 180, 180)
            cv2.rectangle(overlay, (x, y), (x + w, y + h), color, 2 if i == 0 else 1)
            cv2.putText(overlay, f"{i}:{score:.0f}", (x, max(0, y - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
        if args.accept_ocr_diff:
            # Draw the accepted mask on top: green when OCR-confirmed, magenta
            # when it fell back to the (untrusted, see docstring) top diff
            # candidate - so a reviewer can tell confirmed labels from
            # unconfirmed ones at a glance.
            accepted_color = (255, 0, 255) if used_fallback else (0, 200, 0)
            for (x, y, w, h) in tamp_boxes:
                cv2.rectangle(overlay, (x, y), (x + w, y + h), accepted_color, 3)
        cv2.imwrite(os.path.join(review_dir, f"{stem}_overlay.jpg"), overlay)

        if used_fallback:
            fallback_stems.append(stem)

        # A tampered page we could not localize must NOT be written as a clean
        # (Polygon []) row: that would teach the model a real edit is genuine -
        # exactly the "wrong supervision is worse than none" failure this
        # module's docstring warns about. Drop the whole pair and report it.
        if not tamp_boxes:
            dropped_stems.append(stem)
            continue

        rel_auth = os.path.relpath(auth_path, args.root).replace(os.sep, "/")
        rel_tamp = os.path.relpath(tamp_path, args.root).replace(os.sep, "/")
        auth_row = {"Path": rel_auth, "Polygon": "[]"}
        polygon = [[[x, y], [x + w, y], [x + w, y + h], [x, y + h]]
                   for (x, y, w, h) in tamp_boxes]
        tamp_row = {"Path": rel_tamp, "Polygon": json.dumps(polygon)}
        if doctype:
            auth_row["Doctype"] = doctype
            tamp_row["Doctype"] = doctype
        rows.append(auth_row); groups.append(group)
        rows.append(tamp_row); groups.append(group)

    with open(os.path.join(args.root, "real_candidates.json"), "w") as f:
        json.dump(all_candidates, f, indent=2)

    print(f"{n_pairs_seen} pairs seen, {len(all_candidates)} diffed"
          + (f" ({n_align_failed} skipped: registration failed)" if n_align_failed else "")
          + f", {n_no_candidates} with zero surviving diff candidates.")
    print(f"wrote review overlays -> {review_dir}/")
    print(f"wrote all candidates  -> {os.path.join(args.root, 'real_candidates.json')}")

    if dropped_stems:
        print(f"\nDROPPED {len(dropped_stems)} pair(s) with no localizable tamper "
              f"(excluded from the CSVs rather than written as clean rows):")
        for stem in dropped_stems:
            print(f"  - {stem}")
    if fallback_stems:
        print(f"\nWARNING: {len(fallback_stems)} pair(s) used the UNCONFIRMED "
              f"top-1 diff candidate (OCR confirmed nothing); the top candidate "
              f"is not always the real edit (see module docstring). Spot-check "
              f"these overlays (accepted box drawn magenta):")
        for stem in fallback_stems:
            print(f"  - {stem}")

    if not (args.accept_top1 or args.accept_ocr_diff):
        print("\nNot writing train/val CSVs. Spot-check the overlays first - the "
              "top (red) candidate is not always the tampered field (seen on "
              "offer_letter/degree). Re-run with --accept_ocr_diff (OCR-confirmed "
              "edits, recommended) or --accept_top1 once you've checked them.")
        return

    df = pd.DataFrame(rows)
    train_df, val_df = group_split(df, groups, val_frac=args.val_frac, seed=args.seed)
    train_csv = os.path.join(args.root, "train_real.csv")
    val_csv = os.path.join(args.root, "val_real.csv")
    train_df.to_csv(train_csv, index=False)
    val_df.to_csv(val_csv, index=False)
    print(f"wrote {len(train_df)} train rows -> {train_csv}")
    print(f"wrote {len(val_df)} val rows -> {val_csv}")


def _selftest():
    """Test the label-generation helpers without files or OCR."""
    # _is_content_change (inputs are already _norm_text'd):
    assert _is_content_change("", "johndoe")                 # present in tamp only
    assert not _is_content_change("johndoe", "")             # absent in tamp
    assert not _is_content_change("arepleasedtooffer", "tooffer")  # substring regroup
    assert not _is_content_change("engineer", "enaineer")    # OCR noise, high ratio
    assert _is_content_change("liamsmith", "johndoe")        # real content swap
    assert _norm_text("Net Payable: 100!") == "netpayable100"
    print("_is_content_change / _norm_text OK")

    # _merge_boxes: near boxes union into one; far boxes stay separate.
    merged = _merge_boxes([(10, 10, 20, 10), (35, 10, 20, 10)])
    assert len(merged) == 1, merged
    apart = _merge_boxes([(10, 10, 20, 10), (300, 10, 20, 10)])
    assert len(apart) == 2, apart
    print("_merge_boxes OK")

    # diff_candidates: an aligned pair differing only in one solid block must
    # produce a candidate covering that block, ranked by diff magnitude.
    auth = np.full((200, 400, 3), 240, np.uint8)
    tamp = auth.copy()
    tamp[80:120, 200:300] = 20            # frac ~0.05, height 40, high mean diff
    cands = diff_candidates(auth, tamp)
    assert cands, "expected a diff candidate for the edited block"
    x, y, w, h, score = cands[0]
    assert x <= 210 and x + w >= 290 and y <= 90 and y + h >= 110, cands[0]
    assert score >= 100, score
    # an identical pair yields nothing
    assert diff_candidates(auth, auth.copy()) == []
    print("diff_candidates OK")
    print("OK")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        main()
    else:
        _selftest()
