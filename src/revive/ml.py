"""Pretrained models used by REVIVE's full repair (all ONNX, CPU, no training).

* LaMa (Suvorov et al., WACV 2022) fills cracks, tears, and missing pieces.
  The ONNX export has a fixed 512x512 input, so the photo is filled in
  overlapping 512-pixel tiles at near-native resolution instead of being
  squashed to 512 pixels as a whole.
* YuNet (OpenCV Zoo) finds faces and five landmarks.
* CodeFormer (Zhou et al., NeurIPS 2022) restores each aligned face;
  GFPGAN v1.4 (Wang et al., CVPR 2021) is the fallback.
* U^2-Net human segmentation (Qin et al., Pattern Recognition 2020)
  separates people from the background.

REVIVE decides *where* these models may act (damage masks, detected faces);
everything else is kept from the original scan.
"""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent.parent.parent
MODELS_DIR = REPO / "models"
FILES = {
    "lama": "lama_fp32.onnx",
    "codeformer": "codeformer.onnx",
    "gfpgan": "gfpgan_1.4.onnx",
    "yunet": "face_detection_yunet_2023mar.onnx",
    "people": "u2net_human_seg.onnx",
}
# FFHQ five-point template for 512x512 aligned faces (as used by facexlib).
FACE_TEMPLATE = np.array([[192.98138, 239.94708], [318.90277, 240.19360],
                          [256.63416, 314.01935], [201.26117, 371.41043],
                          [313.08905, 371.15118]], np.float32)


def model_path(name):
    path = MODELS_DIR / FILES[name]
    return path if path.exists() else None


def available():
    """Which models are present (and onnxruntime importable)."""
    try:
        import onnxruntime  # noqa: F401
    except Exception:
        return {name: False for name in FILES}
    return {name: model_path(name) is not None for name in FILES}


def diagnose():
    """Why the AI models can or can't run: the Python in use, onnxruntime, and missing files."""
    import sys
    info = {"python": sys.executable, "models_dir": str(MODELS_DIR),
            "runtime": True, "runtime_error": None,
            "missing": [f for f in FILES.values() if not (MODELS_DIR / f).exists()],
            "partial": sorted(p.name for p in MODELS_DIR.glob("*.part")) if MODELS_DIR.exists() else []}
    try:
        import onnxruntime  # noqa: F401
    except Exception as exc:  # ImportError, or a broken wheel on this platform
        info["runtime"], info["runtime_error"] = False, f"{type(exc).__name__}: {exc}"
    info["ready"] = info["runtime"] and "lama_fp32.onnx" not in info["missing"]
    return info


@lru_cache(maxsize=None)
def _session(name):
    import onnxruntime as ort
    path = model_path(name)
    if path is None:
        raise FileNotFoundError(f"Model {FILES[name]} not found in {MODELS_DIR}. "
                                "Run: python -m src.revive.download_models")
    options = ort.SessionOptions()
    options.log_severity_level = 3
    options.enable_cpu_mem_arena = False   # give memory back between photos
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


# ------------------------------------------------------------------ LaMa
def _lama_512(rgb_tile, mask_tile):
    session = _session("lama")
    image = rgb_tile.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
    mask = (mask_tile > 0).astype(np.float32)[None, None]
    out = session.run(None, {"image": image, "mask": mask})[0][0].transpose(1, 2, 0)
    if float(out.max()) <= 1.5:
        out = out * 255.0
    return np.clip(out, 0, 255)


def lama_fill(bgr, mask, tile=512, overlap=96, max_side=1280, progress=None):
    """Inpaint ``mask`` with LaMa using overlapping 512-px tiles.

    ``progress(fraction)`` is called after each tile, if given.
    """
    hole = (mask > 0).astype(np.uint8)
    if not hole.any():
        return bgr.copy()
    h, w = hole.shape
    scale = min(1.0, max_side / max(h, w))
    work = cv2.resize(bgr, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA) \
        if scale < 1 else bgr
    work_hole = cv2.resize(hole, (work.shape[1], work.shape[0]), interpolation=cv2.INTER_NEAREST) \
        if scale < 1 else hole
    work_hole = cv2.dilate(work_hole, np.ones((3, 3), np.uint8))
    rgb = cv2.cvtColor(work, cv2.COLOR_BGR2RGB)
    H, W = work_hole.shape
    # pad so every tile is a full 512x512 window
    ph, pw = max(0, tile - H), max(0, tile - W)
    rgb_p = cv2.copyMakeBorder(rgb, 0, ph, 0, pw, cv2.BORDER_REFLECT_101)
    hole_p = cv2.copyMakeBorder(work_hole, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=0)
    Hp, Wp = hole_p.shape
    acc = np.zeros((Hp, Wp, 3), np.float32)
    weight = np.zeros((Hp, Wp), np.float32)
    ramp = np.minimum(np.arange(tile) + 1, np.arange(tile)[::-1] + 1).astype(np.float32)
    feather = np.minimum(np.minimum.outer(ramp, ramp) / (overlap / 2), 1.0)
    step = tile - overlap
    ys = list(range(0, max(Hp - tile, 0) + 1, step))
    xs = list(range(0, max(Wp - tile, 0) + 1, step))
    if ys[-1] != Hp - tile:
        ys.append(Hp - tile)
    if xs[-1] != Wp - tile:
        xs.append(Wp - tile)
    windows = [(y, x) for y in ys for x in xs if hole_p[y:y + tile, x:x + tile].any()]
    for i, (y, x) in enumerate(windows):
        out = _lama_512(rgb_p[y:y + tile, x:x + tile], hole_p[y:y + tile, x:x + tile])
        acc[y:y + tile, x:x + tile] += out * feather[..., None]
        weight[y:y + tile, x:x + tile] += feather
        if progress:
            progress((i + 1) / len(windows))
    filled = rgb_p.astype(np.float32)
    done = weight > 0
    filled[done] = acc[done] / weight[done][:, None]
    filled = cv2.cvtColor(np.clip(filled[:H, :W], 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    if scale < 1:
        filled = cv2.resize(filled, (w, h), interpolation=cv2.INTER_CUBIC)
    soft = cv2.GaussianBlur(cv2.dilate(hole, np.ones((3, 3), np.uint8)).astype(np.float32),
                            (0, 0), 1.0)[..., None]
    soft = np.maximum(soft, hole[..., None].astype(np.float32))
    return np.clip(soft * filled + (1 - soft) * bgr, 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ faces
def detect_faces(bgr, threshold=0.6):
    """Return faces as dicts with box, five landmarks, and score."""
    path = model_path("yunet")
    if path is None or not hasattr(cv2, "FaceDetectorYN"):
        return []
    h, w = bgr.shape[:2]
    detector = cv2.FaceDetectorYN.create(str(path), "", (w, h), threshold, 0.3, 50)
    _, faces = detector.detect(bgr)
    result = []
    for f in (faces if faces is not None else []):
        pts = f[4:14].reshape(5, 2).astype(np.float32)
        eyes = pts[:2][np.argsort(pts[:2, 0])]
        mouth = pts[3:5][np.argsort(pts[3:5, 0])]
        pts = np.vstack([eyes, pts[2:3], mouth])
        result.append({"box": [float(v) for v in f[:4]], "landmarks": pts, "score": float(f[14])})
    return result


def _restore_aligned(face_rgb, model, fidelity):
    x = (face_rgb.astype(np.float32) / 255.0 - 0.5) / 0.5
    x = x.transpose(2, 0, 1)[None]
    if model == "codeformer":
        out = _session("codeformer").run(None, {"input": x, "weight": np.array(fidelity, np.float64)})[0]
    else:
        out = _session("gfpgan").run(None, {"input": x})[0]
    out = (np.clip(out[0].transpose(1, 2, 0), -1, 1) + 1) / 2 * 255
    return out.astype(np.uint8)


def restore_faces(bgr, faces=None, fidelity=0.7, model=None):
    """Restore each detected face and blend it back; returns (image, faces)."""
    faces = detect_faces(bgr) if faces is None else faces
    if not faces:
        return bgr.copy(), []
    if model is None:
        model = "codeformer" if model_path("codeformer") else "gfpgan"
    if model_path(model) is None:
        return bgr.copy(), faces
    out = bgr.astype(np.float32)
    h, w = bgr.shape[:2]
    gray_scan = bgr[:, :, 0].astype(np.int16).tolist() == bgr[:, :, 1].astype(np.int16).tolist()
    for face in faces:
        M, _ = cv2.estimateAffinePartial2D(face["landmarks"], FACE_TEMPLATE, method=cv2.LMEDS)
        if M is None:
            continue
        aligned = cv2.warpAffine(bgr, M, (512, 512), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REFLECT_101)
        restored = cv2.cvtColor(_restore_aligned(cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB),
                                                 model, fidelity), cv2.COLOR_RGB2BGR)
        if gray_scan:
            g = cv2.cvtColor(restored, cv2.COLOR_BGR2GRAY)
            restored = cv2.merge([g, g, g])
        # match tone to the original face so the patch doesn't stand out
        src = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY).astype(np.float32)
        dst = cv2.cvtColor(restored, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gain = (src.std() + 1e-3) / (dst.std() + 1e-3)
        gain = float(np.clip(gain, 0.8, 1.25))
        restored = np.clip((restored.astype(np.float32) - dst.mean()) * gain + src.mean(), 0, 255)
        inverse = cv2.invertAffineTransform(M)
        back = cv2.warpAffine(restored, inverse, (w, h), flags=cv2.INTER_LINEAR)
        face_mask = np.zeros((512, 512), np.float32)
        cv2.ellipse(face_mask, (256, 280), (190, 235), 0, 0, 360, 1.0, -1)
        face_mask = cv2.GaussianBlur(face_mask, (0, 0), 18)
        alpha = cv2.warpAffine(face_mask, inverse, (w, h), flags=cv2.INTER_LINEAR)[..., None]
        out = alpha * back + (1 - alpha) * out
    return np.clip(out, 0, 255).astype(np.uint8), faces


# ------------------------------------------------------------------ people
def people_mask(bgr):
    """Probability map (0-1) of people, from U^2-Net human segmentation."""
    if model_path("people") is None:
        return None
    h, w = bgr.shape[:2]
    rgb = cv2.cvtColor(cv2.resize(bgr, (320, 320), interpolation=cv2.INTER_AREA),
                       cv2.COLOR_BGR2RGB).astype(np.float32)
    rgb /= max(float(rgb.max()), 1e-6)
    rgb = (rgb - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
    session = _session("people")
    pred = session.run(None, {session.get_inputs()[0].name: rgb.transpose(2, 0, 1)[None]})[0][0, 0]
    pred = (pred - pred.min()) / max(float(pred.max() - pred.min()), 1e-6)
    return cv2.resize(pred, (w, h), interpolation=cv2.INTER_LINEAR)


# ------------------------------------------------------------------ pipeline
def to_gray3(bgr):
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    return cv2.merge([g, g, g])


def ml_damage_mask(gray3, faces):
    """Generous damage mask for model-based filling, face-aware.

    Because LaMa fills plausibly, the mask errs on the side of covering more:
    REVIVE's fold-aware, peel, and loss detectors plus a lower-threshold
    bright-crack pass and the classic thin-scratch detector. Inside faces only
    real losses and peeled seams are filled; thin cracks there are left to the
    face model, which rebuilds features from a learned face prior instead of
    smearing them.
    """
    from .restoration import operators as ops
    from .restoration.cracks import snap_mask
    from .restoration.exemplar import full_repair_mask

    base, parts = full_repair_mask(gray3)
    gray = gray3[:, :, 0]
    s = min(gray.shape) / 943.0
    everywhere = np.full(gray.shape, 255, np.uint8)
    extra = snap_mask(gray3, everywhere, k=1.5, polarity="bright", thick=int(19 * s) | 1,
                      background_size=int(41 * s) | 1, grow=2)
    thin = ops.pixel_scratch_mask(gray)
    mask = base | extra | thin
    face_area = np.zeros(gray.shape, bool)
    for f in faces:
        x, y, w, h = [int(round(v)) for v in f["box"]]
        face_area[max(0, y):y + h, max(0, x):x + w] = True
    # inside faces: fill missing paper and thin confirmed cracks, but not wide
    # peeled-seam bands or the low-threshold extras, which soften features and
    # are better left to the face model
    keep_in_face = parts["missing"] | parts["cracks"]
    mask[face_area] = keep_in_face[face_area]
    return mask, face_area


def residual_damage(gray3, repaired, lift=18):
    """Bright leftovers (unfilled paper, light seams) inside the repaired area."""
    gray = gray3[:, :, 0]
    near = cv2.dilate((repaired > 0).astype(np.uint8),
                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))) > 0
    k = int(0.045 * min(gray.shape)) | 1
    background = cv2.medianBlur(gray, k).astype(np.int16)
    bright = (gray.astype(np.int16) - background > lift) & near
    bright = cv2.morphologyEx(bright.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(bright, 8)
    keep = stats[:, cv2.CC_STAT_AREA] >= 40
    keep[0] = False
    out = keep[labels].astype(np.uint8) * 255
    return cv2.dilate(out, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))


def bright_bands(gray3, faces, lift=55):
    """Very bright, long, narrow bands anywhere: leftover tear edges.

    Faces and the neck area below them are excluded, since skin against
    dark clothing is also bright.
    """
    gray = gray3[:, :, 0]
    short = min(gray.shape)
    background = cv2.medianBlur(gray, int(0.1 * short) | 1).astype(np.int16)
    bright = ((gray.astype(np.int16) - background) > lift).astype(np.uint8)
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    for f in faces:
        x, y, w, h = [int(round(v)) for v in f["box"]]
        bright[max(0, y - h // 4):y + int(1.9 * h), max(0, x - w // 4):x + w + w // 4] = 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(bright, 8)
    extent = np.hypot(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
    fill = stats[:, cv2.CC_STAT_AREA] / np.maximum(
        stats[:, cv2.CC_STAT_WIDTH] * stats[:, cv2.CC_STAT_HEIGHT], 1)
    keep = (extent >= 0.08 * short) & (fill < 0.5)
    keep[0] = False
    out = keep[labels].astype(np.uint8) * 255
    return cv2.dilate(out, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))


# ------------------------------------------------------------------ scene-aware masking
def _face_boxes_mask(shape, faces, grow=0.15):
    out = np.zeros(shape, bool)
    for f in faces:
        x, y, w, h = [int(round(v)) for v in f["box"]]
        gx, gy = int(w * grow), int(h * grow)
        out[max(0, y - gy):y + h + gy, max(0, x - gx):x + w + gx] = True
    return out


def bright_content(gray, faces=()):
    """Bright objects with inner texture: flowers, white shirts, collars, lace.

    These are part of the picture, not damage. They are found as bright
    areas that survive a morphological opening (thin cracks don't), are
    compact rather than strip-shaped (a wide tear is a strip), and have
    inner texture (bare paper from a loss is flat, so it still counts as
    damage). Faces are left to the face model.
    """
    short = min(gray.shape)
    k = int(0.06 * short) | 1
    background = cv2.blur(gray.astype(np.float32), (k, k))
    smooth = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 1.5)
    bright = (smooth - background > 18).astype(np.uint8)
    r = max(2, int(0.007 * short))
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    blobs = cv2.morphologyEx(bright, cv2.MORPH_OPEN, disk)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(blobs, 8)
    lap = np.abs(cv2.Laplacian(cv2.GaussianBlur(gray, (0, 0), 0.8), cv2.CV_32F))
    area = np.maximum(stats[:, cv2.CC_STAT_AREA], 1)
    # texture inside each blob, away from its edges (an edge alone is not texture)
    interior = cv2.erode(blobs, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 3, 2 * r + 3))) > 0
    inner_area = np.bincount(labels.ravel(), interior.ravel(), count)
    texture = np.where(inner_area > 0,
                       np.bincount(labels.ravel(), (lap * interior).ravel(), count) / np.maximum(inner_area, 1),
                       np.bincount(labels.ravel(), lap.ravel(), count) / area)
    elongation = np.hypot(stats[:, 2], stats[:, 3]) ** 2 / area
    keep = (area >= (0.02 * short) ** 2) & (texture >= 3.0) & (elongation < 9)
    keep[0] = False
    content = cv2.dilate(keep[labels].astype(np.uint8), disk) > 0
    return content & ~_face_boxes_mask(gray.shape, faces)


def scene_filter(mask, gray, people=None, level=3, faces=()):
    """Keep only what looks like damage for this scene. Returns (mask, info).

    - Bright textured objects (flowers, white shirts) are never filled.
    - A crack must be long and thin; medium-length marks must also be fairly
      straight (squiggly highlights in foliage are not cracks).
    - On people (U^2-Net), marks need stronger evidence: a large crack
      network, or a long, clearly bright line. Folds of fabric and pattern
      in clothing stay as they are.
    - Bright edges running along a person's outline are halos, not cracks.
    - Flat bands hugging the edge of the picture are print borders.
    - Level 3 also fills short marks on the background.
    """
    from .restoration.cracks import CrackParams, detect_cracks
    short = min(gray.shape)
    m = mask > 0
    content = bright_content(gray, faces)
    # where a crack crosses a flower or a white shirt, fill only the thin
    # line of the crack itself, not the object around it
    core = detect_cracks(cv2.merge([gray, gray, gray]), CrackParams(paper_gate=False, dilate=1)) > 0
    t = max(3, int(0.006 * short)) | 1
    core = cv2.dilate(core.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (t, t))) > 0
    removed_content = float(np.mean(m & content & ~core))
    m = (m & ~content) | (m & content & core)
    background = cv2.medianBlur(gray, int(0.03 * short) | 1).astype(np.float32)
    lift = np.abs(gray.astype(np.float32) - background)
    P = people if people is not None else np.zeros(gray.shape, np.float32)
    person = (P > 0.5).astype(np.uint8)
    bw = max(3, int(0.012 * short))
    band = (cv2.dilate(person, np.ones((bw, bw), np.uint8))
            - cv2.erode(person, np.ones((bw, bw), np.uint8))) > 0
    edge = np.zeros(gray.shape, bool)
    e = max(3, int(0.04 * short))
    edge[:e], edge[-e:], edge[:, :e], edge[:, -e:] = True, True, True, True
    count, labels, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8)
    area = stats[:, cv2.CC_STAT_AREA].astype(np.float64)

    def mean(values):
        return np.bincount(labels.ravel(), values.ravel().astype(np.float64), count) / np.maximum(area, 1)

    on_person, on_band, on_edge = mean(P > 0.4), mean(band), mean(edge)
    mean_lift = mean(lift)
    core_lift = mean(np.where(lift > 8, lift, 0)) / np.maximum(mean(lift > 8), 1e-6)
    dist = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 3)
    width = np.maximum(4 * mean(dist), 1)
    diag_px = np.hypot(stats[:, 2], stats[:, 3])
    diag = diag_px / short
    thin = diag_px ** 2 / np.maximum(area, 1)
    straight = diag_px / np.maximum(area / width, 1)
    long_crack = (diag >= 0.05) & (thin >= 9) & ((diag >= 0.15) | (straight >= 0.55))
    in_person = on_person >= 0.8
    halo = on_band >= 0.6
    border = (on_edge >= 0.7) & (mean_lift < 4)
    person_ok = long_crack & ((diag >= 0.35) | ((diag >= 0.06) & (core_lift >= 24)))
    keep = np.where(in_person, person_ok, long_crack) & ~halo & ~border
    if level >= 3:
        keep |= (on_person < 0.3) & (mean_lift >= 18) & ~halo & ~border
    keep[0] = False
    out = keep[labels].astype(np.uint8) * 255
    info = {"content_protected": removed_content,
            "dropped": float(np.mean(m & (out == 0))),
            "people": float(np.mean(P > 0.5))}
    return out, info


def restore_texture(original, restored, people, keep_out, strength=0.7, background=0.4):
    """Put fine texture back: fabric weave, prints, lace, and the photo's own grain.

    Grain reduction also flattens fabric and, on tintypes and old prints,
    the texture that is part of the photograph. Outside the repaired areas
    REVIVE puts back the original fine detail (the image minus a slight
    blur): most of it on people, some of it on the background. The new
    tones are kept.
    """
    if people is None:
        people = np.zeros(original.shape[:2], np.float32)
    o = original.astype(np.float32)
    r = restored.astype(np.float32)
    detail_o = o - cv2.GaussianBlur(o, (0, 0), 1.2)
    detail_r = r - cv2.GaussianBlur(r, (0, 0), 1.2)
    on_people = np.clip((people - 0.3) / 0.4, 0, 1)
    weight = background + (strength - background) * on_people
    weight[keep_out > 0] = 0
    weight = cv2.GaussianBlur(weight.astype(np.float32), (0, 0), 3)[..., None]
    return np.clip(r + weight * (detail_o - detail_r), 0, 255).astype(np.uint8)


# Repair strength per damage level (1 Aged .. 4 Severely damaged).
POLICY = {
    2: {"mask": "cracks", "fidelity": 0.8, "faces": "touched"},
    3: {"mask": "generous", "fidelity": 0.7, "faces": "all"},
    4: {"mask": "generous", "fidelity": 0.6, "faces": "all"},
}


def crack_only_mask(gray3):
    """Confirmed damage only: fold cracks and their branches, dark tears, losses."""
    from .grading import dark_tears, loss_mask
    from .restoration.cracks import CrackParams, detect_cracks, grow_crack_network
    mask = detect_cracks(gray3, CrackParams(paper_gate=False))
    if mask.any():
        mask = grow_crack_network(gray3, mask)
    tears = cv2.dilate(dark_tears(gray3).astype(np.uint8) * 255, np.ones((5, 5), np.uint8))
    losses = cv2.dilate(loss_mask(gray3).astype(np.uint8) * 255,
                        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    return mask | tears | losses


def ml_full_repair(bgr, extra_mask=None, fidelity=None, level=4, progress=None):
    """Model-based repair for black-and-white photos, scaled to the damage level.

    Levels 2 and 3 use scene-aware masks (``scene_filter``): people, clothing
    and bright objects such as flowers are told apart from cracks. Returns
    (image, mask, info). The output is strictly greyscale.
    """
    import time
    from .grading import dark_tears
    say = progress or (lambda fraction, label: None)
    policy = POLICY[min(max(int(level), 2), 4)]
    fidelity = policy["fidelity"] if fidelity is None else fidelity
    info = {"level": int(level), "policy": policy["mask"]}
    gray3 = to_gray3(bgr)
    t = time.time()
    say(0.12, "Finding faces and people")
    faces = detect_faces(gray3)
    people = people_mask(gray3)
    say(0.2, "Mapping cracks and tears")
    if extra_mask is not None:
        mask = (extra_mask > 0).astype(np.uint8) * 255
    elif policy["mask"] == "cracks":
        mask = crack_only_mask(gray3)
    else:
        mask, _ = ml_damage_mask(gray3, faces)
        mask = mask | cv2.dilate(dark_tears(gray3).astype(np.uint8) * 255, np.ones((5, 5), np.uint8))
    if extra_mask is None and level <= 3:
        mask, scene = scene_filter(mask, gray3[:, :, 0], people, level, faces)
        info["scene"] = scene
    say(0.3, "Filling damage with LaMa")
    filled = lama_fill(gray3, mask, progress=lambda f: say(0.3 + 0.35 * f, "Filling damage with LaMa")) \
        if mask.any() else gray3.copy()
    # verify, then refill: look for bright leftovers only where we repaired
    say(0.66, "Checking the repair")
    leftovers = residual_damage(to_gray3(filled), mask)
    if policy["mask"] == "generous":
        leftovers = leftovers | bright_bands(to_gray3(filled), faces)
    if level <= 3 and leftovers.any():
        leftovers = leftovers & ~(bright_content(to_gray3(filled)[:, :, 0], faces).astype(np.uint8) * 255)
    info["verify_refill"] = float(np.mean(leftovers > 0))
    if leftovers.any():
        filled = lama_fill(to_gray3(filled), leftovers)
        mask = mask | leftovers
    info["fill_seconds"] = round(time.time() - t, 1)
    t = time.time()
    say(0.72, "Rebuilding faces")
    face_list = detect_faces(to_gray3(filled))
    if policy["faces"] == "touched":
        # only faces a crack or tear actually crosses get the face model
        touched = []
        for f in face_list:
            x, y, w, h = [int(round(v)) for v in f["box"]]
            if (mask[max(0, y):y + h, max(0, x):x + w] > 0).mean() > 0.01:
                touched.append(f)
        face_list = touched
    restored, found = (restore_faces(to_gray3(filled), faces=face_list, fidelity=fidelity)
                       if face_list else (to_gray3(filled), []))
    info["face_seconds"] = round(time.time() - t, 1)
    out = to_gray3(restored)
    info.update(method="LaMa + CodeFormer" if model_path("codeformer") else "LaMa + GFPGAN",
                total=float(np.mean(mask > 0)), faces=len(found),
                face_boxes=[f["box"] for f in found])
    info["people_map"] = people
    return out, mask, info
