"""Exemplar-based inpainting for large missing areas.

Implements the method of Criminisi, Pérez and Toyama, "Region Filling and
Object Removal by Exemplar-Based Image Inpainting" (IEEE TIP, 2004).
Diffusion inpainting (Telea, Navier-Stokes) blurs inward from the hole
boundary and smears large holes. The exemplar method instead copies whole
patches of real texture from the intact photo, filling first where the
boundary is confident and where strong edges (isophotes) meet the hole, so
lines and texture continue across the gap.

Simplifications for speed: the data term is the gradient magnitude of the
known image at the fill front, patch matching is a masked SSD in CIELAB over
a local search window (cv2.matchTemplate), and several well-separated
patches are filled per iteration. Large images are filled at a reduced
working resolution.
"""
import cv2
import numpy as np


def _valid_sources(known, half):
    kernel = np.ones((2 * half + 1, 2 * half + 1), np.uint8)
    return cv2.erode(known.astype(np.uint8), kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0


def exemplar_fill(bgr, mask, patch=9, search=60, per_iteration=8, max_iterations=6000):
    """Fill ``mask`` (nonzero = missing) in ``bgr`` by patch copying."""
    half = patch // 2
    hole = mask > 0
    if not hole.any():
        return bgr.copy()
    pad = half + 1
    image = cv2.copyMakeBorder(cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32),
                               pad, pad, pad, pad, cv2.BORDER_REFLECT)
    hole = cv2.copyMakeBorder(hole.astype(np.uint8), pad, pad, pad, pad,
                              cv2.BORDER_CONSTANT, value=0) > 0
    known = ~hole
    confidence = known.astype(np.float32)
    h, w = hole.shape
    sources = _valid_sources(known, half)
    area = float(patch * patch)
    for _ in range(max_iterations):
        if not hole.any():
            break
        front = hole & (cv2.dilate(known.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
        ys, xs = np.nonzero(front)
        if ys.size == 0:
            break
        conf = cv2.boxFilter(confidence, -1, (patch, patch), normalize=False)[ys, xs] / area
        lum = image[:, :, 0] * known
        gx = cv2.Sobel(lum, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(lum, cv2.CV_32F, 0, 1, ksize=3)
        edge = cv2.dilate(np.hypot(gx, gy) * known, np.ones((patch, patch), np.uint8))[ys, xs]
        priority = conf * (edge / (edge.max() + 1e-6) + 0.1)
        order = np.argsort(-priority)
        chosen = []
        for idx in order:
            y, x = ys[idx], xs[idx]
            if all(abs(y - cy) > patch or abs(x - cx) > patch for cy, cx in chosen):
                chosen.append((y, x))
                if len(chosen) >= per_iteration:
                    break
        for y, x in chosen:
            y = int(np.clip(y, half, h - half - 1))
            x = int(np.clip(x, half, w - half - 1))
            ty, tx = slice(y - half, y + half + 1), slice(x - half, x + half + 1)
            target = image[ty, tx]
            target_known = known[ty, tx]
            radius = search
            while True:
                y0, y1 = max(0, y - radius), min(h, y + radius + 1)
                x0, x1 = max(0, x - radius), min(w, x + radius + 1)
                region_sources = sources[y0 + half:y1 - half, x0 + half:x1 - half]
                if region_sources.any() or radius >= max(h, w):
                    break
                radius *= 2
            if not region_sources.any():
                continue
            weights = np.repeat(target_known[..., None], 3, axis=2).astype(np.float32)
            ssd = cv2.matchTemplate(image[y0:y1, x0:x1], target, cv2.TM_SQDIFF, mask=weights)
            ssd[~region_sources] = np.inf
            by, bx = np.unravel_index(int(np.argmin(ssd)), ssd.shape)
            sy, sx = y0 + by, x0 + bx
            source = image[sy:sy + patch, sx:sx + patch]
            fill = ~target_known
            target[fill] = source[fill]
            new_conf = float(confidence[ty, tx][target_known].mean()) if target_known.any() else 0.0
            confidence[ty, tx][fill] = new_conf
            known[ty, tx] = True
            hole[ty, tx] = False
    out = image[pad:-pad, pad:-pad]
    return cv2.cvtColor(np.clip(np.rint(out), 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def fill_large_and_small(bgr, mask, working_size=1000, thick=7):
    """Exemplar fill for wide damage at reduced resolution, diffusion for thin cracks.

    Returns the filled image at full resolution.
    """
    mask = (mask > 0).astype(np.uint8) * 255
    ellipse = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (thick, thick))
    wide = cv2.dilate(cv2.morphologyEx(mask, cv2.MORPH_OPEN, ellipse), ellipse) & mask
    h, w = mask.shape
    scale = min(1.0, working_size / max(h, w))
    small = cv2.resize(bgr, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    small_mask = cv2.resize(mask, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_AREA) > 0
    filled_small = exemplar_fill(small, small_mask)
    up = cv2.resize(filled_small, (w, h), interpolation=cv2.INTER_CUBIC)
    out = bgr.copy()
    region = wide > 0
    out[region] = up[region]
    # feather the seam between copied texture and the original
    soft = cv2.GaussianBlur(region.astype(np.float32), (0, 0), 1.5)[..., None]
    out = (soft * out + (1 - soft) * bgr).astype(np.float32)
    out[region] = up[region]
    out = np.clip(out, 0, 255).astype(np.uint8)
    # soften patch seams inside copied regions, then restore a little grain
    smoothed = cv2.bilateralFilter(out, 7, 18, 5)
    grain = (cv2.GaussianBlur(np.random.default_rng(0).normal(0, 2.0, (h, w)).astype(np.float32),
                              (0, 0), 0.6) * 1.5)[..., None]
    out[region] = np.clip(smoothed.astype(np.float32) + grain, 0, 255).astype(np.uint8)[region]
    thin = mask & ~wide
    if thin.any():
        out = cv2.inpaint(out, thin, 4, cv2.INPAINT_NS)
    return out


def full_repair_mask(bgr):
    """Everything that should be filled for a presentable, complete photo.

    Combines missing paper (tears and losses) with a margin for torn
    fibres, fold cracks, the bright crack network at two widths, and wide
    bands of peeled emulsion. Returns (mask, parts) with uint8 masks.
    """
    from ..grading import loss_mask
    from .cracks import CrackParams, detect_cracks, snap_mask

    def ellipse(d):
        d = max(3, int(d) | 1)
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d))

    short = min(bgr.shape[:2])
    s = short / 943.0               # tuned on a 943-px-tall scan
    lum = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[:, :, 0]
    losses = loss_mask(bgr).astype(np.uint8) * 255
    local = cv2.medianBlur(lum, int(61 * s) | 1).astype(int)
    torn = ((lum > 150) & (lum.astype(int) - local > 12) &
            (cv2.dilate(losses, ellipse(max(25, 45 * s))) > 0)).astype(np.uint8) * 255
    # a fixed minimum margin so torn edges never survive as copy sources
    holes = cv2.dilate(losses | torn, ellipse(max(9, 18 * s)))
    cracks = detect_cracks(bgr, CrackParams(paper_gate=False))
    everywhere = np.full(lum.shape, 255, np.uint8)
    seams = snap_mask(bgr, everywhere, k=1.8, polarity="bright", thick=31 * s,
                      background_size=int(61 * s) | 1, grow=3)
    network = snap_mask(bgr, everywhere, k=2.0, polarity="bright", thick=19 * s,
                        background_size=int(41 * s) | 1, grow=3)
    broad = cv2.medianBlur(lum, int(0.11 * short) | 1).astype(int)
    peel = ((lum.astype(int) - broad > 14) & (lum > 110)).astype(np.uint8) * 255
    peel = cv2.morphologyEx(peel, cv2.MORPH_OPEN, ellipse(3))
    peel = cv2.morphologyEx(peel, cv2.MORPH_CLOSE, ellipse(7))
    # peeled seams are narrow strips; anything wider (a face lit against a
    # dark coat) is picture content, not damage
    solid = cv2.morphologyEx(peel, cv2.MORPH_OPEN, ellipse(0.03 * short))
    peel[cv2.dilate(solid, ellipse(9)) > 0] = 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(peel, 8)
    extent = np.hypot(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
    fill = stats[:, cv2.CC_STAT_AREA] / np.maximum(
        stats[:, cv2.CC_STAT_WIDTH] * stats[:, cv2.CC_STAT_HEIGHT], 1)
    keep = (extent >= 0.15 * short) & (fill < 0.35)
    keep[0] = False
    peel = cv2.dilate((keep[labels] * 255).astype(np.uint8), ellipse(7 * s))
    parts = {"missing": holes, "cracks": cracks | network, "seams": seams | peel}
    return holes | cracks | seams | network | peel, parts


def full_repair(bgr, extra_mask=None, lama_model_path=None):
    """Fill every crack, tear, and missing piece; returns (image, mask, info)."""
    mask, parts = full_repair_mask(bgr)
    if extra_mask is not None:
        mask = mask | ((extra_mask > 0).astype(np.uint8) * 255)
    info = {name: float(np.mean(m > 0)) for name, m in parts.items()}
    info["total"] = float(np.mean(mask > 0))
    if lama_model_path:
        from .lama import LamaInpainter
        out = LamaInpainter(lama_model_path).inpaint(bgr, mask)
        info["method"] = "LaMa"
    else:
        out = fill_large_and_small(bgr, mask)
        info["method"] = "exemplar"
    return out, mask, info
