"""Optional finishing: tone, clarity, and colour applied after restoration.

Restoration (``restoration/``) tries to recover the original photograph and
is what the metrics evaluate. Finishing is a separate, user-controlled step
that *enhances* the result, so it is never included in PSNR/SSIM numbers.
All operations work on the CIELAB luminance and chroma channels.
"""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class FinishParams:
    auto_tone: bool = True     # stretch the tonal range to deep blacks and clean whites
    clarity: float = 0.35      # 0..1 midtone local contrast plus fine detail
    colour: float = 0.0        # -1..1; tint strength for toned filters
    tone: str = "neutral"      # "neutral" (black and white), "sepia", "noir" (high contrast)


def _auto_tone(lum, low_pct=0.5, high_pct=99.5, max_gain=1.8):
    lo, hi = np.percentile(lum, [low_pct, high_pct])
    gain = min(max_gain, 245.0 / max(hi - lo, 1.0))
    if gain <= 1.02 and lo < 12:
        return lum
    return (lum - lo) * gain + 6.0


def _clarity(lum, amount):
    if amount <= 0:
        return lum
    h, w = lum.shape
    radius = max(4.0, 0.015 * min(h, w))
    broad = cv2.GaussianBlur(lum, (0, 0), radius)
    midtones = 1.0 - np.abs(broad - 128.0) / 128.0          # protect shadows and highlights
    local = (lum - broad) * (0.9 * amount) * np.clip(midtones, 0.25, 1.0)
    fine = (lum - cv2.GaussianBlur(lum, (0, 0), 1.0)) * (0.8 * amount)
    return lum + local + fine


def _colour(a, b, amount):
    if amount == 0:
        return a, b
    ca, cb = a - 128.0, b - 128.0
    chroma = np.sqrt(ca * ca + cb * cb)
    if amount > 0:
        # vibrance: muted colours gain more than already-strong ones
        weight = 1.0 + amount * 1.6 * (1.0 - np.clip(chroma / 60.0, 0, 1))
    else:
        weight = np.full_like(chroma, 1.0 + amount)
    return 128.0 + ca * weight, 128.0 + cb * weight


# Filters named after photographic print processes. Tints are CIELAB a*/b*
# offsets for shadows and highlights; ``lift`` raises the black point and
# ``contrast`` scales tones around mid-grey. Toned filters render in
# monochrome first, so they work the same on colour and black-and-white scans.
FILTERS = {
    "original":  None,
    "sepia":     {"shadow": (6, 14),   "highlight": (8, 26),   "lift": 0,  "contrast": 1.0},
    "selenium":  {"shadow": (8, -3),   "highlight": (4, 7),    "lift": 0,  "contrast": 1.05},
    "cyanotype": {"shadow": (-3, -28), "highlight": (-4, -14), "lift": 12, "contrast": 0.95},
    "platinum":  {"shadow": (3, 8),    "highlight": (2, 11),   "lift": 8,  "contrast": 0.92},
    "vintage":   {"shadow": (-2, -8),  "highlight": (6, 20),   "lift": 20, "contrast": 0.88},
    "noir":      {"shadow": (0, 0),    "highlight": (0, 0),    "lift": 0,  "contrast": 1.3},
    "neutral":   {"shadow": (0, 0),    "highlight": (0, 0),    "lift": 0,  "contrast": 1.0},
    "warm":      {"shadow": (2, 6),    "highlight": (3, 10),   "lift": 0,  "contrast": 1.0},
}
# The app is black-and-white only and offers three filters.
FILTER_LABELS = {"neutral": "Black and white", "sepia": "Sepia", "noir": "High contrast"}
GREY_CHROMA = 4.0  # median chroma below this means the photo has no real colour


def chroma_of(bgr):
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    return float(np.median(np.hypot(lab[:, :, 1] - 128, lab[:, :, 2] - 128)))


def _apply_filter(lum, spec, strength):
    lum = 128.0 + (lum - 128.0) * spec["contrast"]
    lum = spec["lift"] + lum * (1.0 - spec["lift"] / 255.0)
    t = np.clip(lum / 255.0, 0, 1)
    fade = np.sqrt(np.clip(np.sin(t * np.pi), 0, 1))  # no tint in pure black or white
    (sa, sb), (ha, hb) = spec["shadow"], spec["highlight"]
    a = 128.0 + (sa + (ha - sa) * t) * fade * strength
    b = 128.0 + (sb + (hb - sb) * t) * fade * strength
    return lum, a, b


def finish(bgr, params=None):
    """Return the finished image and a dict describing what was applied."""
    p = params or FinishParams()
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lum, a, b = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
    applied = {}
    if p.auto_tone:
        before = np.percentile(lum, [0.5, 99.5])
        lum = _auto_tone(lum)
        applied["auto_tone"] = {"black_point": float(before[0]), "white_point": float(before[1])}
    if p.clarity > 0:
        lum = _clarity(lum, float(np.clip(p.clarity, 0, 1)))
        applied["clarity"] = float(p.clarity)
    colour = float(np.clip(p.colour, -1, 1))
    spec = FILTERS.get(p.tone)
    if spec is not None:
        # the colour slider sets tint strength: -1 removes it, +1 doubles it
        lum, a, b = _apply_filter(lum, spec, 1.0 + colour)
        applied["filter"] = p.tone
        applied["tint_strength"] = 1.0 + colour
    elif colour:
        a, b = _colour(a, b, colour)
        applied["colour"] = colour
    lab = np.dstack([lum, a, b])
    out = cv2.cvtColor(np.clip(np.rint(lab), 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
    return out, applied


def filter_previews(bgr, params=None, width=220):
    """Small previews of every filter, for the filter picker."""
    p = params or FinishParams()
    h, w = bgr.shape[:2]
    small = cv2.resize(bgr, (width, max(1, round(h * width / w))), interpolation=cv2.INTER_AREA)
    previews = {}
    for name in FILTER_LABELS:
        out, _ = finish(small, FinishParams(p.auto_tone, p.clarity, 0.0, name))
        previews[name] = out
    return previews
