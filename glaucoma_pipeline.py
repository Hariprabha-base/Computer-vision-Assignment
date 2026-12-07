#!/usr/bin/env python3
"""
Glaucoma detection in noisy retinal fundus images
21AI639 - Computer Vision and Image Processing - Assignment 1

Pipeline (one image):
  1. Locate the optic-disc region of interest (ROI) and crop it
  2. Inject synthetic noise (Gaussian + salt-and-pepper) to simulate poor acquisition
  3. Noise reduction: Gaussian (linear), Median / Bilateral (non-linear),
     Hybrid edge-adaptive filter (custom design)
  4. Vessel suppression (black-hat + inpainting) and illumination normalisation
  5. Segmentation with K-Means, Mean Shift and Graph-based (Felzenszwalb)
     - stage 1: optic disc (red channel), stage 2: optic cup inside the disc (green channel)
  6. Region-based refinement: seeded region growing + connected-component analysis
  7. Evaluation: IoU, Dice, pixel accuracy, boundary F1, cup-to-disc ratio (CDR)

Dataset layout expected (e.g. REFUGE / RIM-ONE DL / DRISHTI-GS converted):
    <data_dir>/images/<name>.png|jpg
    <data_dir>/masks/<name>.png          (--mask_format refuge : 0 = cup, 128 = disc, 255 = background)
    or  <data_dir>/masks/<name>_disc.png and <name>_cup.png   (--mask_format separate)

Quick test without any dataset:   python glaucoma_pipeline.py --demo
Real run:                         python glaucoma_pipeline.py --data_dir path/to/dataset --max_images 30

NOTE: This is a screening-support / coursework pipeline, not a medical diagnosis tool.
"""
import argparse
import os
from collections import deque

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage import filters, segmentation
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
from sklearn.cluster import KMeans, MeanShift, estimate_bandwidth

METHODS = ["kmeans", "meanshift", "graph"]
FILTERS = ["noisy", "gaussian", "median", "bilateral", "hybrid"]


# ----------------------------------------------------------------------------
# 0. Synthetic demo data (only for smoke-testing the code - NOT for the report)
# ----------------------------------------------------------------------------
def make_synthetic_fundus(img_path, mask_path, size=640, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    c = size / 2
    r = np.hypot(xx - c, yy - c) / (size * 0.48)
    fundus = (r < 1).astype(np.float32)
    illum = 1.0 - 0.35 * r ** 2

    base = np.zeros((size, size, 3), np.float32)
    base[:] = (185, 95, 45)
    tex = cv2.GaussianBlur(rng.normal(0, 1, (size, size)).astype(np.float32), (0, 0), 20)
    base += (tex / tex.std() * 6)[..., None]

    side = rng.choice([-1, 1])
    cx = int(c + side * rng.uniform(0.18, 0.26) * size)
    cy = int(c + rng.uniform(-0.08, 0.08) * size)
    a = int(rng.uniform(0.060, 0.075) * size)
    b = int(a * rng.uniform(1.0, 1.15))
    rc = rng.uniform(0.3, 0.8)

    disc = np.zeros((size, size), np.uint8)
    cup = np.zeros((size, size), np.uint8)
    cv2.ellipse(disc, (cx, cy), (a, b), 0, 0, 360, 1, -1)
    cv2.ellipse(cup, (int(cx - side * 0.08 * a), cy), (max(2, int(a * rc)), max(2, int(b * rc))), 0, 0, 360, 1, -1)
    cup &= disc

    def alpha(m):
        return cv2.GaussianBlur(m.astype(np.float32), (0, 0), 2)[..., None]

    img = base * (1 - alpha(disc)) + np.array([235, 175, 95], np.float32) * alpha(disc)
    img = img * (1 - alpha(cup)) + np.array([250, 225, 170], np.float32) * alpha(cup)

    ves = np.zeros((size, size), np.uint8)
    for ang in rng.uniform(0, 2 * np.pi, 7):
        p = np.array([cx, cy], np.float32)
        pts = [p.copy()]
        for _ in range(40):
            ang += rng.normal(0, 0.12)
            p = p + 8 * np.array([np.cos(ang), np.sin(ang)], np.float32)
            pts.append(p.copy())
        th = int(rng.integers(3, 6))
        for i in range(len(pts) - 1):
            cv2.line(ves, tuple(int(v) for v in pts[i]), tuple(int(v) for v in pts[i + 1]),
                     1, max(1, th - i // 14))
    img = img * (1 - 0.85 * alpha(ves)) + np.array([110, 25, 15], np.float32) * 0.85 * alpha(ves)

    img = np.clip(img * illum[..., None] * fundus[..., None] + 3, 0, 255).astype(np.uint8)
    cv2.imwrite(img_path, img[..., ::-1])
    mask = np.full((size, size), 255, np.uint8)
    mask[disc > 0] = 128
    mask[cup > 0] = 0
    cv2.imwrite(mask_path, mask)


def make_demo_dataset(root, n=6):
    os.makedirs(os.path.join(root, "images"), exist_ok=True)
    os.makedirs(os.path.join(root, "masks"), exist_ok=True)
    for i in range(n):
        make_synthetic_fundus(os.path.join(root, "images", f"demo_{i:02d}.png"),
                              os.path.join(root, "masks", f"demo_{i:02d}.png"), seed=i)



def estimate_noise_sigma(img):
    """Immerkaer (1996) fast noise-sigma estimate, averaged over colour channels (no extra dependency)."""
    N = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    vals = []
    for c in range(img.shape[2] if img.ndim == 3 else 1):
        ch = (img[..., c] if img.ndim == 3 else img).astype(np.float32)
        h, w = ch.shape
        r = cv2.filter2D(ch, -1, N)[1:-1, 1:-1]
        vals.append(np.sqrt(np.pi / 2) * np.abs(r).sum() / (6.0 * (w - 2) * (h - 2)))
    return float(np.mean(vals))

# ----------------------------------------------------------------------------
# 1. Data loading, ROI extraction, dataset analysis
# ----------------------------------------------------------------------------
def load_gt(stem, mask_dir, fmt):
    def find(s):
        for ext in (".png", ".bmp", ".jpg", ".tif", ".tiff", ".jpeg"):
            p = os.path.join(mask_dir, s + ext)
            if os.path.exists(p):
                return p
        return None

    if fmt == "refuge":
        p = find(stem)
        if p is None:
            return None
        m = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        return m < 192, m < 64          # disc (rim + cup), cup
    pd_, pc = find(stem + "_disc"), find(stem + "_cup")
    if pd_ is None or pc is None:
        return None
    return (cv2.imread(pd_, 0) > 127), (cv2.imread(pc, 0) > 127)


def find_roi(img, frac):
    """Return (x0, y0, x1, y1) of a square window centred on the brightest blurred blob (optic disc)."""
    h, w = img.shape[:2]
    if frac >= 1:
        return 0, 0, w, h
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    fov = (gray > 20).astype(np.uint8)
    k = max(3, int(0.06 * min(h, w)))
    fov = cv2.erode(fov, np.ones((k, k), np.uint8))          # ignore the bright rim of the field of view
    br = (img[..., 2].astype(np.float32) + img[..., 1].astype(np.float32)) / 2
    br = cv2.GaussianBlur(br, (0, 0), min(h, w) / 30)
    br[fov == 0] = 0
    y, x = np.unravel_index(np.argmax(br), br.shape)
    s = int(frac * min(h, w))
    x0 = int(np.clip(x - s // 2, 0, w - s))
    y0 = int(np.clip(y - s // 2, 0, h - s))
    return x0, y0, x0 + s, y0 + s


def crop_resize(arr, box, size, interp):
    x0, y0, x1, y1 = box
    return cv2.resize(arr[y0:y1, x0:x1], (size, size), interpolation=interp)


def dataset_analysis(items, out, size):
    """Dataset table + sample grid + noise estimate (answers 'noise characteristics')."""
    rows = []
    for name, img, _, _, box in items:
        sig = estimate_noise_sigma(img)
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        rows.append(dict(image=name, width=img.shape[1], height=img.shape[0],
                         est_noise_sigma=float(sig), mean_intensity=float(g.mean()),
                         rms_contrast=float(g.std())))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "dataset_info.csv"), index=False)

    n = min(6, len(items))
    fig, ax = plt.subplots(2, n, figsize=(2.6 * n, 5.4), squeeze=False)
    for i in range(n):
        name, img, _, _, box = items[i]
        ax[0, i].imshow(img[..., ::-1]); ax[0, i].set_title(name[:14], fontsize=8)
        ax[0, i].add_patch(plt.Rectangle((box[0], box[1]), box[2] - box[0], box[3] - box[1],
                                         fill=False, ec="yellow", lw=1.5))
        ax[1, i].imshow(crop_resize(img, box, size, cv2.INTER_AREA)[..., ::-1])
        ax[1, i].set_title("ROI", fontsize=8)
    for a_ in ax.ravel():
        a_.axis("off")
    plt.suptitle("Sample fundus images and detected optic-disc ROI")
    plt.tight_layout(); plt.savefig(os.path.join(out, "dataset_samples.png"), dpi=130); plt.close()
    print("\n[Dataset] images:", len(df), "| mean est. noise sigma: %.2f" % df.est_noise_sigma.mean())


# ----------------------------------------------------------------------------
# 2. Noise simulation and filtering
# ----------------------------------------------------------------------------
def add_noise(img, sigma, sp, seed):
    rng = np.random.default_rng(seed)
    out = img.astype(np.float32)
    if sigma > 0:
        out += rng.normal(0, sigma, img.shape)
    if sp > 0:
        m = rng.random(img.shape[:2])
        out[m < sp / 2] = 0
        out[m > 1 - sp / 2] = 255
    return np.clip(out, 0, 255).astype(np.uint8)


def f_gaussian(img, a):          # linear
    return cv2.GaussianBlur(img, (0, 0), a.gauss_sigma)


def f_median(img, a):            # non-linear (rank filter)
    return cv2.medianBlur(img, a.median_k)


def f_bilateral(img, a):         # non-linear (edge preserving)
    return cv2.bilateralFilter(img, 9, a.bil_color, a.bil_space)


def f_hybrid(img, a):
    """Custom edge-adaptive filter: median (kills impulse noise) -> blend of bilateral (near edges)
    and Gaussian (flat regions) using a local-standard-deviation edge map as the blending weight."""
    med = cv2.medianBlur(img, 3)
    bil = cv2.bilateralFilter(med, 9, a.bil_color, a.bil_space).astype(np.float32)
    gau = cv2.GaussianBlur(med, (0, 0), a.gauss_sigma * 1.3).astype(np.float32)
    g = cv2.cvtColor(med, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mu = cv2.GaussianBlur(g, (0, 0), 2)
    std = np.sqrt(np.maximum(cv2.GaussianBlur(g * g, (0, 0), 2) - mu * mu, 0))
    w = np.clip(std / a.hyb_tau, 0, 1)[..., None]
    return np.clip(w * bil + (1 - w) * gau, 0, 255).astype(np.uint8)


FILTER_FUNCS = {"gaussian": f_gaussian, "median": f_median, "bilateral": f_bilateral, "hybrid": f_hybrid}


# ----------------------------------------------------------------------------
# 3. Pre-processing for segmentation
# ----------------------------------------------------------------------------
def odd(n):
    return int(n) | 1


def suppress_vessels(img, a):
    """(1) Black-hat transform finds thin dark structures = blood vessels, which are inpainted away
    (they cut through the cup and disc rim); (2) illumination normalisation removes the slow
    brightness gradient of the fundus; (3) light Gaussian smoothing."""
    S = img.shape[0]
    k = odd(max(3, a.vessel_frac * S))
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ves = (cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, se) > a.vessel_thr).astype(np.uint8)
    ves = cv2.dilate(ves, np.ones((3, 3), np.uint8))
    x = cv2.inpaint(img, ves, 5, cv2.INPAINT_TELEA).astype(np.float32)
    if a.illum_frac > 0:
        bg = cv2.GaussianBlur(x, (0, 0), a.illum_frac * S)
        x = np.clip(0.6 * 255 * x / np.maximum(bg, 1), 0, 255)
    x = cv2.GaussianBlur(x, (0, 0), 1.5)
    return x[..., ::-1] / 255.0                           # RGB, 0..1


def stretch(ch, roi):
    lo, hi = np.percentile(ch[roi], 1), np.percentile(ch[roi], 99)
    return np.clip((ch - lo) / max(hi - lo, 1e-6), 0, 1)


# ----------------------------------------------------------------------------
# 4. Segmentation: K-Means / Mean Shift / Graph-based (Felzenszwalb)
# ----------------------------------------------------------------------------
def bright_class(lab, rank, roi):
    """Replace every segment by its mean 'rank' intensity, then split segments into
    bright / dark with Otsu. Works for any number of segments (k-means, mean shift, graph)."""
    ids, inv = np.unique(lab[roi], return_inverse=True)
    if len(ids) < 2:
        return np.zeros_like(roi)
    sums = np.bincount(inv, weights=rank[roi])
    means = sums / np.bincount(inv)
    mean_img = np.zeros(rank.shape, np.float32)
    mean_img[roi] = means[inv]
    uniq = np.unique(means)
    t = (uniq[0] + uniq[1]) / 2 if len(uniq) == 2 else filters.threshold_otsu(mean_img[roi])
    return roi & (mean_img > t)


def segment(method, feat, rank, roi, a):
    H, W = roi.shape
    lab = np.full(roi.shape, -1, np.int32)
    if method == "kmeans":
        km = KMeans(a.k, n_init=5, random_state=a.seed).fit(feat[roi])
        lab[roi] = km.labels_
    elif method == "meanshift":
        ys, xs = np.nonzero(roi)
        X = np.column_stack([feat[roi], a.ms_spatial * ys / H, a.ms_spatial * xs / W])  # joint spatial-range domain
        rng = np.random.default_rng(a.seed)
        idx = rng.choice(len(X), min(len(X), a.ms_samples), replace=False)
        bw = max(estimate_bandwidth(X[idx], quantile=a.ms_quantile, n_samples=min(500, len(idx)),
                                    random_state=a.seed), 1e-3)
        ms = MeanShift(bandwidth=bw, bin_seeding=True, max_iter=100).fit(X[idx])
        lab[roi] = ms.predict(X)
    elif method == "graph":
        img = feat.copy()
        img[~roi] = feat[roi].mean(0)
        seg = segmentation.felzenszwalb(img, scale=a.fz_scale, sigma=a.fz_sigma,
                                        min_size=a.fz_min_size, channel_axis=-1)
        lab = np.where(roi, seg, -1)
    return bright_class(lab, rank, roi)


# ----------------------------------------------------------------------------
# 5. Region-based processing: region growing + connected components
# ----------------------------------------------------------------------------
def region_grow(gray, seeds, allowed, tol):
    """Seeded region growing (8-connectivity). A neighbour joins if its intensity is within
    `tol` of the running mean of the region and it lies inside `allowed`."""
    h, w = gray.shape
    grown = seeds.copy()
    q = deque(zip(*np.nonzero(seeds)))
    total, n = float(gray[seeds].sum()), int(seeds.sum())
    nb = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    while q:
        y, x = q.popleft()
        mean = total / n
        for dy, dx in nb:
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w and allowed[ny, nx] and not grown[ny, nx] \
                    and abs(gray[ny, nx] - mean) <= tol:
                grown[ny, nx] = True
                total += gray[ny, nx]
                n += 1
                q.append((ny, nx))
    return grown


def clean_mask(mask, a, prefer="centre"):
    """Morphological opening/closing + connected-component analysis:
    drop components smaller than min_area_frac of the ROI, keep ONE object
    (prefer='centre': component whose centroid is closest to the ROI centre = optic disc;
     prefer='largest': biggest component = cup), then fill holes."""
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    m = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, se)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, se)
    lab, n = ndi.label(m, structure=np.ones((3, 3)))
    if n == 0:
        return np.zeros(mask.shape, bool)
    ids = list(range(1, n + 1))
    areas = dict(zip(ids, ndi.sum(m, lab, ids)))
    keep = [i for i in ids if areas[i] >= a.min_area_frac * m.size] or [max(ids, key=areas.get)]
    if prefer == "centre":
        cy, cx = (np.array(m.shape) - 1) / 2
        cms = dict(zip(ids, ndi.center_of_mass(m, lab, ids)))
        chosen = min(keep, key=lambda i: np.hypot(cms[i][0] - cy, cms[i][1] - cx) - 0.002 * areas[i])
    else:
        chosen = max(keep, key=lambda i: areas[i])
    return ndi.binary_fill_holes(lab == chosen)


def fit_ellipse(mask):
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return mask
    c = max(cnts, key=cv2.contourArea)
    if len(c) < 5:
        return mask
    out = np.zeros(mask.shape, np.uint8)
    cv2.ellipse(out, cv2.fitEllipse(c), 1, -1)
    return out.astype(bool)


def refine(mask, gray, limit, a, prefer="centre"):
    """CCA clean-up -> region growing from the eroded core inside a dilated band -> CCA again."""
    m = clean_mask(mask, a, prefer)
    if m.sum() < 20:
        return m
    band = max(2, int(a.rg_band * m.shape[0]))
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * band + 1, 2 * band + 1))
    core = cv2.erode(m.astype(np.uint8), se).astype(bool)
    if core.sum() < 10:
        d = ndi.distance_transform_edt(m)
        core = d >= 0.5 * d.max()
    allowed = cv2.dilate(m.astype(np.uint8), se).astype(bool)
    if limit is not None:
        allowed &= limit
        core &= limit
    tol = max(a.rg_tol_min, a.rg_tol_k * float(gray[core].std()))
    out = clean_mask(region_grow(gray, core, allowed, tol), a, prefer)
    if a.ellipse:
        out = fit_ellipse(out)
        if limit is not None:
            out &= limit
    return out


# ----------------------------------------------------------------------------
# 6. Metrics
# ----------------------------------------------------------------------------
def boundary(m):
    m = m.astype(bool)
    return m & ~ndi.binary_erosion(m)


def seg_metrics(pred, gt, tol=2):
    pred, gt = pred.astype(bool), gt.astype(bool)
    inter, union = (pred & gt).sum(), (pred | gt).sum()
    iou = inter / union if union else 1.0
    dice = 2 * inter / (pred.sum() + gt.sum()) if (pred.sum() + gt.sum()) else 1.0
    acc = float((pred == gt).mean())
    bp, bg = boundary(pred), boundary(gt)
    if bp.sum() == 0 or bg.sum() == 0:
        bf1 = 0.0
    else:
        prec = (ndi.distance_transform_edt(~bg)[bp] <= tol).mean()
        rec = (ndi.distance_transform_edt(~bp)[bg] <= tol).mean()
        bf1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return dict(IoU=iou, Dice=dice, PixelAcc=acc, BoundaryF1=bf1)


def v_extent(m):
    rows = np.where(m.any(1))[0]
    return 0 if len(rows) == 0 else rows.max() - rows.min() + 1


def vcdr(cup, disc):
    d = v_extent(disc)
    return v_extent(cup) / d if d else np.nan


# ----------------------------------------------------------------------------
# 7. Visualisation helpers
# ----------------------------------------------------------------------------
def overlay(ax, img_rgb, disc, cup, gt_disc, gt_cup, title):
    ax.imshow(img_rgb)
    for m, col, lw in ((gt_disc, "white", 1.0), (gt_cup, "white", 1.0), (disc, "lime", 1.6), (cup, "cyan", 1.6)):
        if m is not None and m.any():
            ax.contour(m.astype(float), levels=[0.5], colors=col, linewidths=lw)
    ax.set_title(title, fontsize=8); ax.axis("off")


def error_map(pred, gt):
    e = np.zeros(pred.shape + (3,), np.float32)
    e[pred & gt] = (0.7, 0.7, 0.7)       # true positive
    e[pred & ~gt] = (1, 0, 0)            # false positive
    e[~pred & gt] = (0, 0.4, 1)          # false negative
    return e


def save_filter_figure(name, clean, noisy, outs, scores, path):
    fig, ax = plt.subplots(2, 3, figsize=(11, 7.4))
    panels = [("Clean (reference)", clean), ("Noisy input", noisy)] + [(k.capitalize(), outs[k]) for k in FILTER_FUNCS]
    for a_, (t, im) in zip(ax.ravel(), panels):
        a_.imshow(im[..., ::-1]); a_.axis("off")
        key = t.lower()
        s = scores.get(key if key != "noisy input" else "noisy")
        a_.set_title(t + (f"\nPSNR {s[0]:.2f} dB | SSIM {s[1]:.3f}" if s else ""), fontsize=9)
    plt.suptitle(f"Noise reduction comparison - {name}")
    plt.tight_layout(); plt.savefig(path, dpi=130); plt.close()


# ----------------------------------------------------------------------------
# 8. Per-image pipeline
# ----------------------------------------------------------------------------
def run_image(idx, name, img, gt_disc, gt_cup, box, a, out):
    S = a.size
    clean = crop_resize(img, box, S, cv2.INTER_AREA)
    gt_disc = crop_resize(gt_disc.astype(np.uint8), box, S, cv2.INTER_NEAREST).astype(bool)
    gt_cup = crop_resize(gt_cup.astype(np.uint8), box, S, cv2.INTER_NEAREST).astype(bool)
    noisy = add_noise(clean, a.noise_sigma, a.noise_sp, a.seed + idx)

    # ---- noise reduction --------------------------------------------------
    outs = {k: f(noisy, a) for k, f in FILTER_FUNCS.items()}
    scores = {"noisy": (psnr(clean, noisy, data_range=255), ssim(clean, noisy, channel_axis=-1, data_range=255))}
    filt_rows = [dict(image=name, filter="noisy", PSNR=scores["noisy"][0], SSIM=scores["noisy"][1],
                      est_sigma=estimate_noise_sigma(noisy))]
    for k, o in outs.items():
        scores[k] = (psnr(clean, o, data_range=255), ssim(clean, o, channel_axis=-1, data_range=255))
        filt_rows.append(dict(image=name, filter=k, PSNR=scores[k][0], SSIM=scores[k][1],
                              est_sigma=estimate_noise_sigma(o)))
    if a.filter == "auto":
        chosen = "hybrid" if (a.noise_sigma == 0 and a.noise_sp == 0) else max(outs, key=lambda k: scores[k][1])
    else:
        chosen = a.filter
    if idx < a.viz:
        save_filter_figure(name, clean, noisy, outs, scores, os.path.join(out, f"filters_{name}.png"))

    # ---- segmentation -----------------------------------------------------
    prep = suppress_vessels(outs[chosen], a)               # RGB 0..1
    full = np.ones((S, S), bool)
    rows, preds = [], {}
    for m in METHODS:
        disc_raw = segment(m, prep, prep[..., 0], full, a)                      # stage 1: disc (red)
        cup_raw = np.zeros_like(full)
        gch = np.zeros((S, S), np.float32)
        if disc_raw.sum() > 50:
            stretched = np.dstack([stretch(prep[..., c], disc_raw) for c in range(3)])
            gch = stretched[..., 1]                                             # stage 2: cup (green, inside disc)
            cup_raw = segment(m, stretched, gch, disc_raw, a) & disc_raw
        disc_ref = refine(disc_raw, prep[..., 0], None, a)
        cup_ref = refine(cup_raw, gch, disc_ref, a, prefer="largest")
        preds[m] = dict(raw=(disc_raw, cup_raw), ref=(disc_ref, cup_ref))
        for stage, (d, c) in preds[m].items():
            for obj, p, g in (("disc", d, gt_disc), ("cup", c, gt_cup)):
                rows.append(dict(image=name, method=m, stage=stage, object=obj, **seg_metrics(p, g)))
            rows.append(dict(image=name, method=m, stage=stage, object="vCDR",
                             IoU=np.nan, Dice=np.nan, PixelAcc=np.nan, BoundaryF1=np.nan,
                             vCDR_pred=vcdr(c, d), vCDR_gt=vcdr(gt_cup, gt_disc)))

    if idx < a.viz:
        fig, ax = plt.subplots(3, 3, figsize=(10, 10))
        rgb = outs[chosen][..., ::-1]          # show the filtered colour image under the contours
        for r, m in enumerate(METHODS):
            overlay(ax[r, 0], clean[..., ::-1], None, None, gt_disc, gt_cup, "input + ground truth (white)" if r == 0 else "")
            overlay(ax[r, 1], rgb, *preds[m]["raw"], gt_disc, gt_cup, f"{m} - raw segmentation")
            overlay(ax[r, 2], rgb, *preds[m]["ref"], gt_disc, gt_cup, f"{m} - after region growing + CCA")
        plt.suptitle(f"{name}: disc = green, cup = cyan, ground truth = white")
        plt.tight_layout(); plt.savefig(os.path.join(out, f"segmentation_{name}.png"), dpi=120); plt.close()
    return rows, filt_rows, dict(clean=clean, noisy=noisy, filt=outs[chosen], preds=preds,
                                 gt=(gt_disc, gt_cup), chosen=chosen)


# ----------------------------------------------------------------------------
# 9. Main
# ----------------------------------------------------------------------------
def get_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_dir", default=None)
    p.add_argument("--mask_format", choices=["refuge", "separate"], default="refuge")
    p.add_argument("--out", default="results")
    p.add_argument("--demo", action="store_true", help="generate a tiny synthetic dataset and run on it")
    p.add_argument("--max_images", type=int, default=20)
    p.add_argument("--viz", type=int, default=3, help="number of images for which figures are saved")
    p.add_argument("--size", type=int, default=256, help="ROI is resized to size x size")
    p.add_argument("--roi_frac", type=float, default=0.30, help="ROI side / image side (1 = no cropping)")
    p.add_argument("--seed", type=int, default=42)
    # noise + filters
    p.add_argument("--noise_sigma", type=float, default=15, help="std of added Gaussian noise (0-255 scale)")
    p.add_argument("--noise_sp", type=float, default=0.02, help="fraction of salt-and-pepper pixels")
    p.add_argument("--filter", default="auto", choices=["auto"] + list(FILTER_FUNCS))
    p.add_argument("--gauss_sigma", type=float, default=1.2)
    p.add_argument("--median_k", type=int, default=5)
    p.add_argument("--bil_color", type=float, default=40)
    p.add_argument("--bil_space", type=float, default=5)
    p.add_argument("--hyb_tau", type=float, default=12)
    # segmentation
    p.add_argument("--vessel_frac", type=float, default=0.10, help="black-hat kernel / ROI size (> vessel width)")
    p.add_argument("--vessel_thr", type=float, default=12, help="black-hat response treated as vessel")
    p.add_argument("--illum_frac", type=float, default=0.3, help="illumination-normalisation sigma / ROI size (0 = off)")
    p.add_argument("--k", type=int, default=3, help="K-Means clusters")
    p.add_argument("--ms_quantile", type=float, default=0.2)
    p.add_argument("--ms_spatial", type=float, default=0.3, help="weight of (x,y) in mean-shift feature space")
    p.add_argument("--ms_samples", type=int, default=3000)
    p.add_argument("--fz_scale", type=float, default=150)
    p.add_argument("--fz_sigma", type=float, default=0.8)
    p.add_argument("--fz_min_size", type=int, default=60)
    # region processing
    p.add_argument("--rg_band", type=float, default=0.02, help="region-growing search band / ROI size")
    p.add_argument("--rg_tol_k", type=float, default=2.5)
    p.add_argument("--rg_tol_min", type=float, default=0.04)
    p.add_argument("--min_area_frac", type=float, default=0.005)
    p.add_argument("--ellipse", action="store_true", help="fit an ellipse to the refined disc/cup")
    p.add_argument("--cdr_thresh", type=float, default=0.6, help="vertical CDR above this = glaucoma suspect")
    return p.parse_args()


def main():
    a = get_args()
    os.makedirs(a.out, exist_ok=True)
    if a.demo:
        a.data_dir = os.path.join(a.out, "demo_data")
        make_demo_dataset(a.data_dir)
        a.mask_format = "refuge"
        print("[Demo] synthetic data written to", a.data_dir, "(for testing the code only)")
    if not a.data_dir:
        raise SystemExit("Give --data_dir <folder with images/ and masks/> or use --demo")

    img_dir, mask_dir = os.path.join(a.data_dir, "images"), os.path.join(a.data_dir, "masks")
    files = sorted(f for f in os.listdir(img_dir) if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")))
    items = []
    for f in files:
        stem = os.path.splitext(f)[0]
        gt = load_gt(stem, mask_dir, a.mask_format)
        img = cv2.imread(os.path.join(img_dir, f))
        if gt is None or img is None:
            continue
        gt_disc, gt_cup = gt
        if gt_disc.shape != img.shape[:2]:
            gt_disc = cv2.resize(gt_disc.astype(np.uint8), img.shape[1::-1], interpolation=cv2.INTER_NEAREST).astype(bool)
            gt_cup = cv2.resize(gt_cup.astype(np.uint8), img.shape[1::-1], interpolation=cv2.INTER_NEAREST).astype(bool)
        items.append((stem, img, gt_disc, gt_cup, find_roi(img, a.roi_frac)))
        if len(items) >= a.max_images:
            break
    if not items:
        raise SystemExit("No image/mask pairs found - check folder names and --mask_format")

    dataset_analysis(items, a.out, a.size)

    all_rows, all_filt, last = [], [], None
    for i, (name, img, gd, gc, box) in enumerate(items):
        print(f"[{i + 1}/{len(items)}] {name}")
        rows, frows, last_i = run_image(i, name, img, gd, gc, box, a, a.out)
        all_rows += rows
        all_filt += frows
        if i == 0:
            last = last_i

    df = pd.DataFrame(all_rows)
    df.to_csv(os.path.join(a.out, "metrics_per_image.csv"), index=False)
    fdf = pd.DataFrame(all_filt)
    fsum = fdf.groupby("filter")[["PSNR", "SSIM", "est_sigma"]].mean().reindex(FILTERS)
    fsum.to_csv(os.path.join(a.out, "filter_summary.csv"))
    print("\n=== Noise reduction (mean over images) ===\n", fsum.round(3))

    seg = df[df.object.isin(["disc", "cup"])]
    summ = seg.groupby(["method", "stage", "object"])[["IoU", "Dice", "PixelAcc", "BoundaryF1"]].mean()
    summ.to_csv(os.path.join(a.out, "segmentation_summary.csv"))
    print("\n=== Segmentation (mean over images) ===\n", summ.round(3))

    cdr = df[df.object == "vCDR"].copy()
    cdr["abs_err"] = (cdr.vCDR_pred - cdr.vCDR_gt).abs()
    cdr_sum = cdr.groupby(["method", "stage"])["abs_err"].mean()
    cdr_sum.to_csv(os.path.join(a.out, "cdr_error_summary.csv"))
    print("\n=== Mean absolute vertical-CDR error ===\n", cdr_sum.round(3))

    # best method = highest mean boundary F1 (disc+cup) after refinement
    ref = seg[seg.stage == "ref"].groupby("method")["BoundaryF1"].mean()
    best = ref.idxmax()
    print(f"\n>>> Best method by boundary accuracy (refined, mean boundary F1): {best} ({ref[best]:.3f})")

    # ---- summary plots ----------------------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    fsum[["PSNR"]].plot.bar(ax=ax[0], legend=False, color="tab:blue"); ax[0].set_title("PSNR (dB) vs clean image")
    fsum[["SSIM"]].plot.bar(ax=ax[1], legend=False, color="tab:green"); ax[1].set_title("SSIM vs clean image")
    plt.tight_layout(); plt.savefig(os.path.join(a.out, "filter_comparison.png"), dpi=130); plt.close()

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for a_, obj in zip(ax, ("disc", "cup")):
        t = seg[seg.object == obj].groupby(["method", "stage"])["Dice"].mean().unstack()
        t.plot.bar(ax=a_); a_.set_title(f"Dice - optic {obj}"); a_.set_ylim(0, 1); a_.set_xlabel("")
    plt.tight_layout(); plt.savefig(os.path.join(a.out, "method_comparison.png"), dpi=130); plt.close()

    # ---- final figure for the best method (first image) -------------------
    d, c = last["preds"][best]["ref"]
    gd, gc = last["gt"]
    fig, ax = plt.subplots(1, 5, figsize=(17, 3.8))
    ax[0].imshow(last["noisy"][..., ::-1]); ax[0].set_title("Noisy input")
    ax[1].imshow(last["filt"][..., ::-1]); ax[1].set_title(f"Filtered ({last['chosen']})")
    overlay(ax[2], last["filt"][..., ::-1], d, c, gd, gc, f"Final ({best}) vs GT (white)")
    ax[3].imshow(error_map(d, gd)); ax[3].set_title("Disc error: red=FP, blue=FN")
    ax[4].imshow(error_map(c, gc)); ax[4].set_title("Cup error: red=FP, blue=FN")
    for x in ax:
        x.axis("off")
    v = vcdr(c, d)
    plt.suptitle(f"Best method: {best} | predicted vCDR = {v:.2f} -> "
                 f"{'GLAUCOMA SUSPECT' if v >= a.cdr_thresh else 'likely normal'} (threshold {a.cdr_thresh})")
    plt.tight_layout(); plt.savefig(os.path.join(a.out, "final_best_method.png"), dpi=130); plt.close()
    print("\nAll outputs saved in:", os.path.abspath(a.out))


if __name__ == "__main__":
    main()
