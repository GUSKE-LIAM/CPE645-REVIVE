"""Fold-aware crack detection for real damaged photographs.

Physical folds and creases crack the emulsion along long, nearly straight
paths, exposing the bright paper base.  Hair strands, lace, and facial
features also produce thin bright ridges, but they are short, curved, or
surrounded by similar texture.  This module combines three cues:

1. **Local ridge evidence** – a multi-scale Hessian ridge measure (in the
   spirit of Frangi et al.) weighted by how much brighter the ridge is than
   a large-median background estimate.
2. **Fold-line prior** – long straight segments found with a probabilistic
   Hough transform are extended along their direction and accepted only if
   they keep enough support *and* are brighter on the line than beside it.
   Inside an accepted fold corridor, weaker ridge evidence is trusted, so a
   crack seen in the background can be followed across a face or garment.
3. **Context guards** – faces (Haar cascade) only receive fold-corridor
   pixels, and isolated detections are only accepted on flat backgrounds.

All thresholds are explicit parameters; they were tuned on real portrait
scans and should be reported as heuristics.
"""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

_CASCADE = None
_CASCADE_FILE = Path(__file__).resolve().parent.parent / "assets" / "haarcascade_frontalface_default.xml"


@dataclass
class CrackParams:
    polarity: str = "bright"        # "bright" (paper showing through), "dark", or "both"
    strong: float = 0.55            # ridge score for confident seed pixels
    weak: float = 0.18              # ridge score for hysteresis growth
    corridor: float = 0.05          # ridge score accepted inside fold corridors
    fold_min_length: float = 0.25   # fraction of the short image side
    fold_min_support: float = 0.6   # fraction of supported samples along a fold
    fold_min_lift: float = 18.0     # mean brightness lift along a fold (grey levels)
    fold_min_hits: float = 0.33     # fraction of strong ridge samples along a fold
    flat_std: float = 8.0           # background std below which a region counts as flat
    protect_faces: bool = True
    dilate: int = 9                 # final mask dilation (px, odd)
    paper_gate: bool = True         # cracks expose paper: near-neutral and clearly lifted
    paper_max_chroma: float = 30.0
    paper_min_lift: float = 20.0
    fold_max_asymmetry: float = 0.4  # |left - right| / lift; edges differ across, cracks don't


def _cascade_class():
    """Find the Haar cascade class; OpenCV 5.1 moved it out of the main package."""
    for owner in (cv2, getattr(cv2, "xobjdetect", None)):
        cls = getattr(owner, "CascadeClassifier", None) if owner is not None else None
        if cls is not None:
            return cls
    return None


def _face_cascade():
    global _CASCADE
    if _CASCADE is None:
        _CASCADE = False
        cls = _cascade_class()
        if cls is None:
            return None  # face protection unavailable; detection still works
        candidates = [_CASCADE_FILE]
        data_dir = getattr(getattr(cv2, "data", None), "haarcascades", None)
        if data_dir:
            candidates.append(Path(data_dir) / "haarcascade_frontalface_default.xml")
        for path in candidates:
            if path.exists():
                try:
                    cascade = cls(str(path))
                except cv2.error:
                    continue
                if not cascade.empty():
                    _CASCADE = cascade
                    break
    return _CASCADE or None


def face_protection_available():
    return _face_cascade() is not None


def detect_faces(gray):
    """Return face boxes (x, y, w, h); empty when no detector is available."""
    cascade = _face_cascade()
    if cascade is None:
        return []
    short = min(gray.shape)
    faces = cascade.detectMultiScale(gray, 1.1, 5, minSize=(int(0.08 * short),) * 2)
    return [tuple(int(v) for v in f) for f in faces]


def face_mask(shape, faces):
    """Boolean mask covering faces plus forehead margin."""
    mask = np.zeros(shape[:2], bool)
    for x, y, w, h in faces:
        mask[max(0, y - h // 4): y + h + h // 8, x: x + w] = True
    return mask


def ridge_response(gray, scales=(1.0, 1.8, 2.8), polarity="bright"):
    """Multi-scale Hessian line measure in [0, 1]."""
    g = gray.astype(np.float32) / 255.0
    best = np.zeros_like(g)
    for s in scales:
        sm = cv2.GaussianBlur(g, (0, 0), s)
        dxx = cv2.Sobel(sm, cv2.CV_32F, 2, 0, ksize=3) * s * s
        dyy = cv2.Sobel(sm, cv2.CV_32F, 0, 2, ksize=3) * s * s
        dxy = cv2.Sobel(sm, cv2.CV_32F, 1, 1, ksize=3) * s * s
        root = np.sqrt((dxx - dyy) ** 2 + 4.0 * dxy ** 2)
        e1 = 0.5 * (dxx + dyy + root)
        e2 = 0.5 * (dxx + dyy - root)
        swap = np.abs(e1) > np.abs(e2)
        small = np.where(swap, e2, e1)
        large = np.where(swap, e1, e2)
        if polarity == "bright":
            valid = large < 0
        elif polarity == "dark":
            valid = large > 0
        else:
            valid = np.ones_like(large, bool)
        blobness = (small / (np.abs(large) + 1e-6)) ** 2
        structure = small * small + large * large
        v = np.exp(-blobness / 0.5) * (1.0 - np.exp(-structure / (2 * 0.08 ** 2)))
        v[~valid] = 0.0
        best = np.maximum(best, v)
    return best


def crack_score(gray, polarity="bright"):
    """Ridge evidence weighted by contrast against a large-median background."""
    gray = gray.astype(np.uint8)
    ridge = ridge_response(gray, polarity=polarity)
    background = cv2.medianBlur(gray, 21).astype(np.float32)
    diff = gray.astype(np.float32) - background
    if polarity == "bright":
        lift = np.maximum(diff, 0)
    elif polarity == "dark":
        lift = np.maximum(-diff, 0)
    else:
        lift = np.abs(diff)
    score = ridge * np.clip(lift / 25.0, 0.0, 1.0)
    margin = max(4, int(0.006 * min(gray.shape)))
    score[:margin] = 0; score[-margin:] = 0
    score[:, :margin] = 0; score[:, -margin:] = 0
    return score, lift, background


def _line_samples(shape, x1, y1, x2, y2):
    h, w = shape
    d = np.array([x2 - x1, y2 - y1], np.float32)
    length = float(np.hypot(*d))
    d /= max(length, 1e-6)
    diag = int(np.hypot(h, w))
    ts = np.arange(-diag, diag + 1, dtype=np.float32)
    px, py = x1 + ts * d[0], y1 + ts * d[1]
    inside = (px >= 0) & (px < w) & (py >= 0) & (py < h)
    return ts, px, py, inside, np.array([-d[1], d[0]]), length


def _extend_fold(score, x1, y1, x2, y2, on_t, max_gap, min_len, min_frac,
                 tol=4, off=(9, 15), ratio=2.0):
    """Follow a Hough segment along its line; return the supported span or None."""
    h, w = score.shape
    ts, px, py, inside, normal, length = _line_samples(score.shape, x1, y1, x2, y2)

    def sample(offset):
        xs = np.clip(np.rint(px + offset * normal[0]).astype(int), 0, w - 1)
        ys = np.clip(np.rint(py + offset * normal[1]).astype(int), 0, h - 1)
        return score[ys, xs]

    on = np.max([sample(o) for o in range(-tol, tol + 1)], axis=0)
    beside = np.mean([sample(s * o) for o in range(off[0], off[1] + 1) for s in (-1, 1)], axis=0)
    support = inside & (on > on_t) & (on > ratio * beside + 0.02)

    i0 = int(np.searchsorted(ts, 0))
    i1 = int(np.searchsorted(ts, length))
    if support[i0:i1 + 1].mean() < 0.5:
        return None
    lo = i0
    gap = 0
    for i in range(i0, -1, -1):
        if not inside[i]:
            break
        gap = 0 if support[i] else gap + 1
        if gap > max_gap:
            break
        if support[i]:
            lo = i
    hi = i1
    gap = 0
    for i in range(i1, len(ts)):
        if not inside[i]:
            break
        gap = 0 if support[i] else gap + 1
        if gap > max_gap:
            break
        if support[i]:
            hi = i
    if hi - lo < min_len or support[lo:hi + 1].mean() < min_frac:
        return None
    return int(px[lo]), int(py[lo]), int(px[hi]), int(py[hi])


def side_asymmetry(gray, segment, offset=8):
    """Median |left - right| / lift across a line segment.

    A crack lies on top of the picture, so the image continues unchanged
    on both sides; an object edge has different brightness on each side.
    """
    a, b, c, d = segment
    n = max(int(np.hypot(c - a, d - b)), 2)
    t = np.linspace(0.0, 1.0, n)
    xs, ys = a + t * (c - a), b + t * (d - b)
    length = max(float(np.hypot(c - a, d - b)), 1e-6)
    nx, ny = -(d - b) / length, (c - a) / length
    h, w = gray.shape
    smooth = cv2.GaussianBlur(gray, (0, 0), 2).astype(np.float32)

    def sample(image, o):
        x = np.clip(np.rint(xs + o * nx).astype(int), 0, w - 1)
        y = np.clip(np.rint(ys + o * ny).astype(int), 0, h - 1)
        return image[y, x].astype(np.float32)

    left, right = sample(smooth, -offset), sample(smooth, offset)
    centre = np.max([sample(gray, o) for o in range(-3, 4)], axis=0)
    lift = np.median(centre - (left + right) / 2.0)
    return float(np.median(np.abs(left - right)) / max(lift, 1.0))


def detect_cracks(bgr, params=None, return_debug=False):
    """Return a uint8 mask (255 = crack) for fold cracks and isolated scratches."""
    p = params or CrackParams()
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    h, w = gray.shape
    short = min(h, w)
    score, lift, background = crack_score(gray, p.polarity)
    if p.paper_gate:
        # A crack exposes the paper base: it is no more colourful than its
        # surroundings (rejects e.g. orange fabric folds) and clearly brighter.
        gate = lift >= p.paper_min_lift
        if bgr.ndim == 3:
            lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
            chroma = np.hypot(lab[:, :, 1] - 128, lab[:, :, 2] - 128)
            local = cv2.medianBlur(np.clip(chroma, 0, 255).astype(np.uint8), 21).astype(np.float32)
            gate &= (chroma < p.paper_max_chroma) & (chroma <= local + 6)
        score = score * gate
    strong = score > p.strong
    weak = score > p.weak

    faces = detect_faces(gray) if p.protect_faces else []
    on_face = face_mask(gray.shape, faces)

    # 1) fold-line prior
    seeds = (strong & ~on_face).astype(np.uint8) * 255
    lines = cv2.HoughLinesP(seeds, 1, np.pi / 360, threshold=max(10, int(0.04 * short)),
                            minLineLength=int(0.08 * short), maxLineGap=int(0.03 * short))
    corridor = np.zeros((h, w), np.uint8)
    folds = []
    if lines is not None:
        for x1, y1, x2, y2 in lines.reshape(-1, 4):
            seg = _extend_fold(score, x1, y1, x2, y2, p.corridor, int(0.06 * short),
                               int(p.fold_min_length * short), p.fold_min_support)
            if seg is None:
                continue
            a, b, c, d = seg
            n = max(int(np.hypot(c - a, d - b)), 2)
            t = np.linspace(0.0, 1.0, n)
            xs = np.rint(a + t * (c - a)).astype(int)
            ys = np.rint(b + t * (d - b)).astype(int)
            if (lift[ys, xs].mean() >= p.fold_min_lift and
                    (score[ys, xs] > 0.3).mean() >= p.fold_min_hits and
                    side_asymmetry(gray, seg) < p.fold_max_asymmetry):
                folds.append(seg)
                cv2.line(corridor, (a, b), (c, d), 255, 9)
    in_corridor = (corridor > 0) & (score > p.corridor)

    # 2) confident, elongated components away from busy texture
    win = int(0.06 * short) | 1
    density = cv2.blur(weak.astype(np.float32), (win, win))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(weak.astype(np.uint8), 8)
    seeded = np.zeros(count, bool)
    seeded[np.unique(labels[strong])] = True
    extent = np.hypot(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
    busy = np.zeros(count)
    np.maximum.at(busy, labels.ravel(), density.ravel())
    keep = seeded & (extent >= 0.06 * short) & (busy < 0.12)
    keep[0] = False
    confident = keep[labels] & ~on_face

    # 3) weaker evidence on flat backgrounds
    win = int(0.042 * short) | 1
    mu = cv2.blur(background, (win, win))
    bg_std = np.sqrt(np.maximum(cv2.blur(background * background, (win, win)) - mu * mu, 0))
    flat = (score > 0.12) & (bg_std < p.flat_std) & ~on_face
    count, labels, stats, _ = cv2.connectedComponentsWithStats(flat.astype(np.uint8), 8)
    extent = np.hypot(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
    fill = stats[:, cv2.CC_STAT_AREA] / np.maximum(
        stats[:, cv2.CC_STAT_WIDTH] * stats[:, cv2.CC_STAT_HEIGHT], 1)
    keep = (extent >= 0.035 * short) & (fill < 0.4)
    keep[0] = False
    on_flat = keep[labels]

    mask = (in_corridor | confident | on_flat).astype(np.uint8) * 255
    ellipse = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, ellipse)
    if p.dilate and p.dilate > 1:
        k = int(p.dilate) | 1
        mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    if return_debug:
        return mask, {"score": score, "folds": folds, "faces": faces, "corridor": corridor}
    return mask


def snap_mask(bgr, coarse, k=3.0, floor=10.0, ridge_min=0.25, thick=7, grow=2, min_extent=8,
              polarity="both", background_size=15):
    """Brush-to-crack snapping: keep only crack-like pixels inside a coarse mask.

    A loosely painted region usually covers far more than the cracks
    themselves, and filling all of it smears faces and texture. Inside the
    coarse mask a pixel is kept when it departs from a local median
    background by more than ``k`` robust deviations of the surrounding
    texture *and* is line-shaped (Hessian ridge, either polarity). Parts thick
    enough to survive a morphological opening of diameter ``thick`` are
    real structures (a visor, a lapel), not cracks, and are removed. Specks
    are dropped and the result is grown by ``grow`` pixels to cover crack edges.
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    gray = gray.astype(np.uint8)
    inside = coarse > 0
    background = cv2.medianBlur(gray, int(background_size) | 1).astype(np.float32)
    signed = gray.astype(np.float32) - background
    response = (np.maximum(signed, 0) if polarity == "bright" else
                np.maximum(-signed, 0) if polarity == "dark" else np.abs(signed))
    texture = cv2.medianBlur(np.clip(np.abs(signed), 0, 255).astype(np.uint8), 31).astype(np.float32)
    threshold = np.maximum(floor, k * 1.4826 * texture)
    scales = (0.8, 1.3, 2.0) if background_size <= 15 else (1.0, 2.0, 3.5)
    ridge = ridge_response(gray, scales=scales, polarity=polarity)
    core = ((response > threshold) & (ridge > ridge_min) & inside).astype(np.uint8) * 255
    if thick:
        ellipse = lambda d: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d))
        solid = cv2.morphologyEx(core, cv2.MORPH_OPEN, ellipse(int(thick) | 1))
        core[cv2.dilate(solid, ellipse(5)) > 0] = 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(core, 8)
    extent = np.hypot(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
    keep = extent >= min_extent
    keep[0] = False
    core = (keep[labels] * 255).astype(np.uint8)
    if grow:
        core = cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1,) * 2))
    return np.where(inside, core, 0).astype(np.uint8)


def grow_crack_network(bgr, seeds, reach=9):
    """Add bright crack lines that connect to already-detected cracks.

    Cracks branch from cracks: a thin bright line touching a confirmed fold
    crack is very likely part of the same network, while an isolated bright
    line elsewhere may be picture content. Candidates come from crack-snapping
    over the whole image (bright polarity only, so eyes and lips are never
    candidates); a candidate component is kept only if it touches the seeds.
    """
    short = min(bgr.shape[:2])
    s = short / 943.0
    everywhere = np.full(bgr.shape[:2], 255, np.uint8)
    candidates = snap_mask(bgr, everywhere, k=2.0, polarity="bright",
                           thick=int(19 * s) | 1, background_size=int(41 * s) | 1, grow=2)
    near = cv2.dilate((seeds > 0).astype(np.uint8),
                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (reach, reach)))
    grown = (seeds > 0).astype(np.uint8)
    # repeat so branches of branches are picked up
    for _ in range(3):
        count, labels, _, _ = cv2.connectedComponentsWithStats(candidates, 8)
        touching = np.unique(labels[(near > 0) & (candidates > 0)])
        touching = touching[touching > 0]
        added = np.isin(labels, touching) & (grown == 0)
        if not added.any():
            break
        grown[added] = 1
        near = cv2.dilate(grown, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (reach, reach)))
    return grown * 255
