"""Classical restoration operators used by the Phase 4 decision engine."""
import cv2
import numpy as np


def estimate_noise_sigma(gray):
    gray = gray.astype(np.uint8)
    residual = gray.astype(np.float32) - cv2.medianBlur(gray, 3).astype(np.float32)
    return float(np.median(np.abs(residual - np.median(residual))) / 0.6745)


def denoise(bgr, sigma=None, method="nlmeans", keep=0.0):
    """Reduce grain. ``keep`` (0-1) mixes back that share of the original.

    Old prints and tintypes carry texture that non-local means flattens
    into a plastic, watercolour look; keeping some of the original grain
    avoids it.
    """
    if sigma is None:
        sigma = estimate_noise_sigma(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
    sigma = float(np.clip(sigma, 2.0, 40.0))
    if method == "nlmeans":
        h = 0.75 * sigma
        out = cv2.fastNlMeansDenoisingColored(bgr, None, h, h, 7, 21)
        if keep > 0:
            out = cv2.addWeighted(out, 1.0 - keep, bgr, keep, 0)
        return out
    if method == "bilateral":
        return cv2.bilateralFilter(bgr, 7, 2.5 * sigma, 3.0)
    raise ValueError(f"Unknown denoise method: {method}")


def unsharp_mask(bgr, sigma=1.4, amount=1.2, threshold=2.0):
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    lum = lab[:, :, 0].astype(np.float32)
    detail = lum - cv2.GaussianBlur(lum, (0, 0), sigma)
    detail[np.abs(detail) < threshold] = 0.0
    lab[:, :, 0] = np.clip(lum + amount * detail, 0, 255).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


# A 20-level lift was reachable by mild blur alone on clean images; synthetic
# fading (alpha=0.35) lifts the black point by ~69 levels, so 40 separates them.
FADING_MIN_LIFT = 40.0


def estimate_fading(lum, gray_level=220.0, black_ref=8.0,
                    low_pct=1.0, min_lift=FADING_MIN_LIFT):
    p_low = float(np.percentile(lum, low_pct))
    lift = p_low - black_ref
    if lift < min_lift:
        return 0.0
    return float(np.clip(lift / (gray_level - black_ref), 0.0, 0.9))


def contrast_restore(bgr, mode="model", gray_level=220.0, black_ref=8.0,
                     min_lift=FADING_MIN_LIFT, low_pct=1.0, high_pct=99.0,
                     clahe_clip=0.0):
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    lum = lab[:, :, 0].astype(np.float32)
    if mode == "model":
        alpha = estimate_fading(lum, gray_level, black_ref, low_pct, min_lift)
        if alpha <= 0 and not clahe_clip:
            return bgr.copy()
        out = (lum - alpha * gray_level) / (1.0 - alpha)
    elif mode == "stretch":
        low, high = np.percentile(lum, [low_pct, high_pct])
        gain = 255.0 / max(high - low, 1.0)
        if gain <= 1.0 and not clahe_clip:
            return bgr.copy()
        out = (lum - low) * max(gain, 1.0)
    else:
        raise ValueError(f"Unknown contrast mode: {mode}")
    out = np.clip(np.rint(out), 0, 255).astype(np.uint8)
    if clahe_clip and clahe_clip > 0:
        out = cv2.createCLAHE(float(clahe_clip), (8, 8)).apply(out)
    lab[:, :, 0] = out
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def line_structuring_element(length, angle_deg):
    length = int(length) | 1
    kernel = np.zeros((length, length), dtype=np.uint8)
    c = length // 2
    t = np.deg2rad(angle_deg)
    dx, dy = np.cos(t) * c, -np.sin(t) * c
    cv2.line(kernel, (int(round(c - dx)), int(round(c - dy))),
             (int(round(c + dx)), int(round(c + dy))), 1, 1)
    return kernel


def thin_structure_residual(gray, median_size=11, polarity="both",
                            texture_norm=20.0, window=31):
    gray = gray.astype(np.uint8)
    background = cv2.medianBlur(gray, int(median_size) | 1).astype(np.float32)
    residual = gray.astype(np.float32) - background
    if polarity == "bright":
        residual = np.maximum(residual, 0)
    elif polarity == "dark":
        residual = np.maximum(-residual, 0)
    else:
        residual = np.abs(residual)
    if texture_norm and texture_norm > 0:
        mu = cv2.blur(background, (window, window))
        var = cv2.blur(background * background, (window, window)) - mu * mu
        residual *= texture_norm / (texture_norm + np.sqrt(np.maximum(var, 0)))
    return residual


def pixel_scratch_mask(gray, region_weight=None, median_size=11,
                       weak_threshold=25, strong_threshold=50,
                       segment_length=15, directions=12, min_length=20,
                       polarity="both", texture_norm=20.0, dilate=2):
    response = thin_structure_residual(gray, median_size, polarity, texture_norm)
    weak = (response > weak_threshold).astype(np.uint8)
    linear = np.zeros_like(weak)
    for angle in np.arange(directions) * (180.0 / directions):
        linear |= cv2.morphologyEx(
            weak, cv2.MORPH_OPEN, line_structuring_element(segment_length, angle))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(linear, 8)
    has_strong = np.zeros(n, dtype=bool)
    ids = np.unique(labels[(response > strong_threshold) & (linear > 0)])
    has_strong[ids] = True
    long_enough = np.hypot(stats[:, cv2.CC_STAT_WIDTH],
                           stats[:, cv2.CC_STAT_HEIGHT]) >= min_length
    keep = has_strong & long_enough
    keep[0] = False
    mask = keep[labels].astype(np.uint8) * 255
    if region_weight is not None:
        mask[region_weight < 0.5] = 0
    if dilate:
        mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)),
                          iterations=int(dilate))
    return mask


def inpaint_scratches(bgr, mask, radius=3, method="ns"):
    if mask is None or not np.any(mask):
        return bgr.copy()
    flag = cv2.INPAINT_NS if method == "ns" else cv2.INPAINT_TELEA
    return cv2.inpaint(bgr, mask, float(radius), flag)


def broad_damage_mask(gray, region_weight=None, threshold=24,
                      min_component=8, max_component_fraction=0.12,
                      dilate=2, include_irregular=False):
    """Detect wider tears, peeling, and irregular high-contrast damage.

    This is deliberately an aggressive real-photo heuristic.  It combines
    multi-scale line masks with residuals from a large median background and
    keeps connected regions that are neither single-pixel noise nor an entire
    image-sized tonal field.  It is not used by default on synthetic data.
    """
    gray = gray.astype(np.uint8)
    result = np.zeros_like(gray, dtype=np.uint8)
    for median_size, segment_length, min_length, weak, strong in (
            (11, 9, 12, 18, 35), (21, 11, 14, 20, 38), (31, 13, 16, 22, 42)):
        result |= pixel_scratch_mask(
            gray, median_size=median_size, weak_threshold=weak,
            strong_threshold=strong, segment_length=segment_length,
            min_length=min_length, directions=18, dilate=2)

    # Reject compact blobs created by texture or facial features.  Real tears
    # and cracks are generally elongated even when they are wider than the
    # original thin-scratch detector allows.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(result, 8)
    keep = np.zeros(count, dtype=np.uint8)
    for index in range(1, count):
        width = max(1, int(stats[index, cv2.CC_STAT_WIDTH]))
        height = max(1, int(stats[index, cv2.CC_STAT_HEIGHT]))
        area = int(stats[index, cv2.CC_STAT_AREA])
        aspect = max(width, height) / min(width, height)
        if aspect >= 2.0 and area >= min_component:
            keep[index] = 1
    result = (keep[labels] * 255).astype(np.uint8)

    if include_irregular:
        # This branch is intentionally opt-in.  On real portraits, ordinary
        # hair, eyes, knitwear, and facial texture can resemble damage at this
        # scale, so broad residuals should be reviewed before inpainting.
        background = cv2.medianBlur(gray, 31).astype(np.float32)
        residual = np.abs(gray.astype(np.float32) - background)
        candidate = (residual >= max(float(threshold), 40.0)).astype(np.uint8)
        candidate = cv2.morphologyEx(candidate, cv2.MORPH_OPEN,
                                     np.ones((3, 3), np.uint8))
        candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE,
                                     np.ones((5, 5), np.uint8))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(candidate, 8)
        max_area = max(1, int(gray.size * max_component_fraction))
        keep = np.zeros(count, dtype=np.uint8)
        for index in range(1, count):
            area = int(stats[index, cv2.CC_STAT_AREA])
            if min_component <= area <= max_area:
                keep[index] = 1
        result |= (keep[labels] * 255).astype(np.uint8)
    if region_weight is not None:
        result[region_weight < 0.15] = 0
    if dilate:
        result = cv2.dilate(result, cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (3, 3)), iterations=int(dilate))
    return result
