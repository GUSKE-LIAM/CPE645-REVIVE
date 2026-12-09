"""Condition grading: how badly damaged is a scanned photograph, and how?

Categories follow the conservation literature, restricted to what a scan
can show:

* **Light and chemical aging** – fading, yellowing (discolouration), and
  stains/spots including foxing. Light exposure typically shows up as fading,
  yellowing, darkening, or bleaching (Library of Congress, "Limiting Light
  Damage"); fading, yellowing, silver mirroring, and staining are the
  chemical damage NEDCC lists for black-and-white prints.
* **Physical damage** – cracks and crazing, folds and creases, tears and
  missing pieces (NEDCC "physical damage"; the "physical alterations" of
  Ardizzone et al., "A Dual Taxonomy for Defects in Digitized Historical
  Photos", ICDAR 2009).
* **Image quality** – blur and grain, the "unstructured" degradations of
  Wan et al., "Bringing Old Photos Back to Life", CVPR 2020.

Biological damage (mould, insects) and silver mirroring need the physical
print and raking light, so they are out of scope.

Each category gets a 0–1 score and a level (none, slight, moderate,
severe). The overall grade uses the four-level scale common in collection
condition surveys (good, fair, poor, and a fourth "unacceptable" level,
called "very poor" here). Every threshold is a transparent heuristic tuned
on a handful of real scans; report it as such.
"""
import cv2
import numpy as np

from .restoration.cracks import detect_cracks
from .restoration.deblur import estimate_blur_sigma
from .restoration.operators import estimate_noise_sigma

LEVELS = ("none", "slight", "moderate", "severe")
GRADES = ("good", "fair", "poor", "very poor")


def level_of(score):
    if score < 0.15:
        return 0
    if score < 0.4:
        return 1
    if score < 0.7:
        return 2
    return 3


def _clip(x):
    return float(np.clip(x, 0.0, 1.0))


def loss_mask(bgr):
    """Bare paper or scanner bed: very bright, flat, colourless regions of real size."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lum = lab[:, :, 0]
    chroma = np.hypot(lab[:, :, 1] - 128, lab[:, :, 2] - 128)
    mu = cv2.blur(lum, (9, 9))
    std = np.sqrt(np.maximum(cv2.blur(lum * lum, (9, 9)) - mu * mu, 0))
    bare = ((lum >= 236) & (std < 7) & (chroma < 12)).astype(np.uint8)
    bare = cv2.morphologyEx(bare, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(bare, 8)
    area = stats[:, cv2.CC_STAT_AREA]
    x, y = stats[:, cv2.CC_STAT_LEFT], stats[:, cv2.CC_STAT_TOP]
    w, h = stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]
    H, W = bare.shape
    # tears usually start at the edge, so smaller pieces count there
    on_edge = (x == 0) | (y == 0) | (x + w >= W) | (y + h >= H)
    keep = (area >= 0.0015 * bare.size) | (on_edge & (area >= 0.0002 * bare.size))
    keep[0] = False
    return keep[labels]


def dark_tears(bgr):
    """Tears that show the dark backing behind the print: long, thin, very dark gaps."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    short = min(gray.shape)
    background = cv2.medianBlur(gray, int(0.08 * short) | 1).astype(np.int16)
    dark = ((background - gray.astype(np.int16) > 40) & (gray < 80)).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(dark, 8)
    extent = np.hypot(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
    fill = stats[:, cv2.CC_STAT_AREA] / np.maximum(
        stats[:, cv2.CC_STAT_WIDTH] * stats[:, cv2.CC_STAT_HEIGHT], 1)
    keep = (extent >= 0.25 * short) & (fill < 0.2)
    keep[0] = False
    # a gap shows the backing, so it is far darker than the picture around it;
    # dark outlines of objects are milder (measured 53-79 vs 87-118 grey levels)
    ring_k = np.ones((11, 11), np.uint8)
    for index in np.nonzero(keep)[0]:
        comp = (labels == index).astype(np.uint8)
        ring = (cv2.dilate(comp, ring_k) > 0) & (comp == 0)
        if gray[ring].mean() - gray[comp > 0].mean() < 85:
            keep[index] = False
    return keep[labels]


def _spots(gray, lab, exclude):
    """Compact blotches that differ strongly from their surroundings."""
    background = cv2.medianBlur(gray, 51).astype(np.float32)
    deviation = np.abs(gray.astype(np.float32) - background)
    # foxing and stains sit on otherwise flat areas; eyes, buttons, and
    # lettering are surrounded by detail
    smooth = cv2.medianBlur(gray, 9).astype(np.float32)
    mu = cv2.blur(smooth, (31, 31))
    busy = np.sqrt(np.maximum(cv2.blur(smooth * smooth, (31, 31)) - mu * mu, 0))
    candidate = ((deviation > 40) & (busy < 14) & ~exclude).astype(np.uint8)
    # compact blobs survive an opening; thin cracks and edges do not
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_OPEN,
                                 cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(candidate, 8)
    area = stats[:, cv2.CC_STAT_AREA]
    w, h = stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]
    round_enough = np.minimum(w, h) / np.maximum(np.maximum(w, h), 1) > 0.4
    keep = (area >= 30) & (area <= 0.01 * gray.size) & round_enough
    keep[0] = False
    spots = keep[labels]
    reddish = 0
    for index in np.nonzero(keep)[0]:
        region = labels == index
        if lab[:, :, 1][region].mean() > 133 and lab[:, :, 2][region].mean() > 134:
            reddish += 1
    return spots, int(keep.sum()), reddish


def grade_damage(bgr):
    """Return a JSON-ready condition report for a BGR photograph."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lum = lab[:, :, 0]
    losses = loss_mask(bgr)
    content = ~losses if (~losses).mean() > 0.2 else np.ones_like(losses)
    categories = []

    def add(family, key, name, score, measure, fix):
        lvl = level_of(score)
        categories.append({"family": family, "key": key, "name": name,
                           "score": round(score, 3), "level": LEVELS[lvl],
                           "level_index": lvl, "measure": measure, "fix": fix})

    # ---- light and chemical aging
    p_lo, p_hi = np.percentile(lum[content], [1, 99.5])
    lift, span = p_lo - 8.0, p_hi - p_lo
    fading = max(_clip((lift - 20) / 60), _clip((170 - span) / 110))
    add("aging", "fading", "Fading", fading,
        f"Darkest tones sit at {p_lo:.0f} of 255; tonal range spans {span:.0f} levels.",
        "Fading repair restores lost contrast; Auto tone in Finishing deepens blacks.")

    chroma = np.hypot(lab[:, :, 1] - 128, lab[:, :, 2] - 128)
    colour_photo = float(np.percentile(chroma[content], 90)) > 25
    if colour_photo:
        # a colour photo is warm by content as often as by aging: use the
        # whole-image (grey-world) cast and a lenient scale
        warm = float(np.mean(lab[:, :, 2][content]) - 128)
        yellowing = _clip((warm - 12) / 25)
        where = "The photo overall is"
    else:
        # monochrome: the paper and highlights should be neutral
        bright = content & (lum >= np.percentile(lum[content], 85))
        warm = float(np.mean(lab[:, :, 2][bright]) - 128) if bright.any() else 0.0
        yellowing = _clip((warm - 6) / 18)
        where = "Highlights are"
    add("aging", "yellowing", "Yellowing and discolouration", yellowing,
        f"{where} shifted {warm:+.0f} towards yellow (0 is neutral). "
        "Sepia-toned prints are warm on purpose.",
        "Choose the Black and white filter to remove the cast, or Sepia to keep a warm tone.")

    spots, spot_count, reddish = _spots(gray, lab, losses)
    stains = _clip(spots.mean() / 0.02 + spot_count / 120)
    foxing = f", {reddish} reddish-brown (typical of foxing)" if reddish else ""
    add("aging", "stains", "Stains and spots", stains,
        f"{spot_count} spots{foxing} covering {spots.mean() * 100:.1f}% of the photo.",
        "Paint over spots in Edit repair mask with snapping off.")

    # ---- physical damage
    cracks, debug = detect_cracks(bgr, return_debug=True)
    # scans often include the card mount or a white border; its straight edges
    # are not folds, so the outer 6% is ignored for cracks and folds
    H, W = gray.shape
    my, mx = int(0.10 * H), int(0.10 * W)
    centre = np.zeros_like(content)
    centre[my:H - my, mx:W - mx] = True
    # only long, connected cracks count; texture (gingham, foliage) gives short ridges
    count, labels, stats, _ = cv2.connectedComponentsWithStats((cracks > 0).astype(np.uint8), 8)
    extent = np.hypot(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
    long_cracks = (extent >= 0.15 * min(H, W))[labels] & (labels > 0)
    crack_cover = float(long_cracks[content & centre].mean())
    debug["folds"] = [f for f in debug["folds"]
                      if mx <= (f[0] + f[2]) / 2 <= W - mx and my <= (f[1] + f[3]) / 2 <= H - my]
    fold_ratio = sum(float(np.hypot(c - a, d - b)) for a, b, c, d in debug["folds"]) / \
        float(np.hypot(H, W))
    # crack evidence is weighted by fold evidence: real cracks come with long fold lines
    add("physical", "cracks", "Cracks and crazing",
        _clip(crack_cover / 0.07 * (0.5 + 0.5 * min(1.0, fold_ratio / 1.5))),
        f"Cracks cover about {crack_cover * 100:.1f}% of the image area.",
        "Repaired automatically; mark missed cracks with the mask brush.")

    diag = float(np.hypot(*gray.shape))
    fold_len = sum(float(np.hypot(c - a, d - b)) for a, b, c, d in debug["folds"])
    add("physical", "folds", "Folds and creases", _clip(fold_len / (3.0 * diag)),
        f"{len(debug['folds'])} straight fold segments, {fold_len / diag:.1f}x the photo's diagonal in total.",
        "Fold cracks are traced and repaired automatically.")

    # a white print border is bare paper but not damage: count losses inside the centre
    loss_cover = float((losses & centre).mean())
    tears = dark_tears(bgr)
    tear_cover = float(tears.mean())
    tear_note = (f" Dark tears (gaps showing the backing) cover {tear_cover * 100:.1f}%."
                 if tear_cover > 0 else "")
    add("physical", "losses", "Tears and missing pieces",
        max(_clip(loss_cover / 0.03), _clip(tear_cover / 0.004)),
        f"Bare paper or missing areas cover {loss_cover * 100:.1f}% of the scan.{tear_note}",
        "Fill small losses with the mask brush (snapping off). Large losses over faces "
        "can't be recovered, because the detail is gone.")

    # ---- image quality
    sigma = estimate_blur_sigma(gray)
    add("quality", "blur", "Blur", _clip((sigma - 0.8) / 2.2),
        f"Estimated blur of {sigma:.2f} px (below 0.8 is sharp).",
        "Blur repair measures and reverses it with deconvolution.")
    noise = estimate_noise_sigma(gray)
    add("quality", "grain", "Grain and noise", _clip((noise - 2.5) / 10),
        f"Estimated grain of {noise:.1f} grey levels.",
        "Grain repair reduces it where it is strongest.")

    # ---- overall grade
    weighted = [c["level_index"] if c["family"] != "quality" else max(0, c["level_index"] - 1)
                for c in categories]
    moderate = sum(v >= 2 for v in weighted)
    severe = sum(v >= 3 for v in weighted)
    losses_severe = any(c["key"] == "losses" and c["level_index"] == 3 for c in categories)
    if severe >= 2 or losses_severe or (severe == 1 and moderate >= 3):
        grade = 3
    elif severe == 1 or moderate >= 2:
        grade = 2
    elif moderate == 1:
        grade = 1
    else:
        grade = 0
    level = damage_level({c["key"]: c["level_index"] for c in categories})
    worst = sorted(categories, key=lambda c: -c["score"])[:3]
    named = [c["name"].lower() for c in worst if c["level_index"] >= 1]
    summary = ("No significant damage found." if not named else
               "Main problems: " + ", ".join(named) + ".")
    families = {}
    for fam in ("aging", "physical", "quality"):
        members = [c for c in categories if c["family"] == fam]
        families[fam] = max(c["score"] for c in members)
    return {"grade": GRADES[grade], "grade_index": grade, "summary": summary, **level,
            "families": families, "categories": categories}


# Damage levels: what kind of damage a photo has, from aging to losses.
LEVELS_INFO = {
    1: ("Aged", "Fading, yellowing, grain or a few spots. The picture itself is intact.",
        "careful"),
    2: ("Worn", "Surface damage: scratches, fine cracks, a crease, stains or heavy aging. "
                "Nothing is missing.", "gentle"),
    3: ("Damaged", "Crack networks, folds through the subject, peeling emulsion or small "
                   "losses at the edges.", "full"),
    4: ("Severely damaged", "Tears or missing pieces, often through the subject. Parts of "
                            "the picture must be rebuilt.", "full"),
}


def damage_level(levels):
    """Map category levels (0 none .. 3 severe) to damage level 1-4."""
    physical = max(levels["cracks"], levels["folds"])
    aging = max(levels["fading"], levels["yellowing"], levels["stains"])
    if levels["losses"] >= 2:
        n = 4
    elif levels["losses"] == 1 or levels["cracks"] == 3 or (levels["folds"] == 3 and levels["cracks"] == 3):
        n = 3
    elif (physical >= 1 or levels["stains"] >= 2 or aging == 3
          or (aging >= 2 and max(levels.get("grain", 0), levels.get("blur", 0)) >= 2)):
        n = 2
    else:
        n = 1
    name, description, repair = LEVELS_INFO[n]
    return {"level": n, "level_name": name, "level_description": description,
            "recommended_repair": repair}
