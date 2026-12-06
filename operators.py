"""Classical restoration operators used by the REVIVE decision engine.

Each operator returns a *full-strength candidate* image. The decision engine
(see ``engine.py``) decides where and how strongly each candidate is used by
soft-blending it with the current image, so these functions intentionally do
not know anything about damage maps.

OpenCV is used for low-level building blocks only (filtering, colour
conversion, morphology, connected components, inpainting).
"""
import cv2
import numpy as np



# ---------------------------------------------------------------------------
# Noise
# ---------------------------------------------------------------------------
def estimate_noise_sigma(gray):
    """Global MAD noise estimate on the 3x3 median residual (same as Stage 2)."""
    gray = gray.astype(np.uint8)
    residual = gray.astype(np.float32) - cv2.medianBlur(gray, 3).astype(np.float32)
    return float(np.median(np.abs(residual - np.median(residual))) / 0.6745)


def denoise(bgr, sigma=None, method="nlmeans"):
    """
    Edge-preserving denoising.

    method="nlmeans"   Non-local means (Buades et al. [3]); filter strength h is
                       tied to the estimated noise sigma.
    method="bilateral" Bilateral filter (Tomasi & Manduchi [2]); range sigma is
                       tied to the estimated noise sigma.
    """
    if sigma is None:
        sigma = estimate_noise_sigma(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
    sigma = float(np.clip(sigma, 2.0, 40.0))

    if method == "nlmeans":
        h = 0.9 * sigma
        return cv2.fastNlMeansDenoisingColored(bgr, None, h, h, 7, 21)
    if method == "bilateral":
        return cv2.bilateralFilter(bgr, d=7, sigmaColor=2.5 * sigma, sigmaSpace=3.0)
    raise ValueError(f"Unknown denoise method: {method}")


# ---------------------------------------------------------------------------
# Blur
# ---------------------------------------------------------------------------
def unsharp_mask(bgr, sigma=1.4, amount=1.2, threshold=2.0):
    """
    Unsharp masking / high-boost filtering on the luminance channel only.

        g(x, y) = I(x, y) + k * (I(x, y) - G_sigma * I(x, y))

    The detail mask (I - G*I) is zeroed where |mask| < threshold so that flat
    regions and residual grain are not amplified. Working on L* avoids colour
    fringing.
    """
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    lum = lab[:, :, 0].astype(np.float32)
    blurred = cv2.GaussianBlur(lum, (0, 0), sigma)
    detail = lum - blurred
    detail[np.abs(detail) < threshold] = 0.0
    lab[:, :, 0] = np.clip(lum + amount * detail, 0, 255).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


# ---------------------------------------------------------------------------
# Fading
# ---------------------------------------------------------------------------
def estimate_fading(lum, gray_level=220.0, black_ref=8.0, low_pct=1.0, min_lift=20.0):
    """
    Estimate the fading weight alpha of I_f = (1 - alpha) I + alpha G from the
    black-level lift. Clean photographs almost always contain near-black
    pixels (P1 <= ~25 on the course test images); fading raises P1 toward G.

        alpha = (P1(I_f) - black_ref) / (G - black_ref),  0 if lift < min_lift
    """
    p_low = float(np.percentile(lum, low_pct))
    lift = p_low - black_ref
    if lift < min_lift:
        return 0.0
    return float(np.clip(lift / (gray_level - black_ref), 0.0, 0.9))


def contrast_restore(bgr, mode="model", gray_level=220.0, black_ref=8.0,
                     min_lift=20.0, low_pct=1.0, high_pct=99.0, clahe_clip=0.0):
    """
    Undo tonal compression on the luminance channel.

    mode="model"   Invert the Stage-2 fading model with alpha estimated from
                   the black-level lift (see ``estimate_fading``):
                       L = (L_f - alpha * G) / (1 - alpha)
                   A no-op when blacks are not lifted, so it does not
                   "enhance" healthy images (PSNR-safe).
    mode="stretch" Perceptual full-range stretch [P_low, P_high] -> [0, 255].
                   Useful for real prints whose highlights have dimmed, but it
                   changes tones of any image that does not span full range.

    The estimate uses the whole image on purpose: locally, "faded" and
    "bright, low-contrast content" (sky, walls) are indistinguishable, and a
    region-matched stretch cost >20 dB on such content in calibration. The
    engine still decides *where* the result is used via the strength map.
    """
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
        clahe = cv2.createCLAHE(clipLimit=float(clahe_clip), tileGridSize=(8, 8))
        out = clahe.apply(out)
    lab[:, :, 0] = out
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


# ---------------------------------------------------------------------------
# Scratches
# ---------------------------------------------------------------------------
def line_structuring_element(length, angle_deg):
    """Flat 1-pixel-wide line structuring element at an arbitrary angle."""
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
    """
    Contrast of thin structures against a median-estimated background.

        R(x, y) = I(x, y) - Median_{m x m}(I)(x, y)

    A median window of size m removes lines up to roughly m/2 pixels wide, so
    R isolates them. |R| is then attenuated in busy regions by
    t / (t + sigma_bg), where sigma_bg is the local standard deviation of the
    background; this suppresses natural fine texture (hair, grass) while
    leaving scratches on smooth areas almost untouched.
    """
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
        sigma_bg = np.sqrt(np.maximum(var, 0))
        residual *= texture_norm / (texture_norm + sigma_bg)
    return residual


def pixel_scratch_mask(gray, region_weight=None, median_size=11,
                       weak_threshold=25, strong_threshold=50,
                       segment_length=15, directions=12, min_length=20,
                       polarity="both", texture_norm=20.0, dilate=2):
    """
    Pixel-accurate scratch mask for inpainting.

    1. Texture-normalised thin-structure residual (see above).
    2. Weak threshold -> binary candidate map.
    3. Multidirectional linear opening (cf. Ardizzone et al. [6]): opening
       with a line structuring element at each of ``directions`` angles keeps
       only pixels that belong to a straight run of >= ``segment_length``
       pixels in some direction. Short, curly texture is removed.
    4. Hysteresis + length: keep connected components that contain at least
       one strong-response pixel and whose bounding diagonal >= min_length.
    5. Optional region gating with the regional scratch strength (>= 0.5).
    6. Small dilation so inpainting also covers the anti-aliased rim.

    Defaults were calibrated on synthetic Track-2 pairs (precision ~0.55,
    recall ~0.67 on visible scratch pixels, ~1% false coverage on clean images).
    For wide physical creases on real prints, increase ``median_size``.
    """
    response = thin_structure_residual(gray, median_size, polarity, texture_norm)
    weak = (response > weak_threshold).astype(np.uint8)

    linear = np.zeros_like(weak)
    for angle in np.arange(directions) * (180.0 / directions):
        linear |= cv2.morphologyEx(weak, cv2.MORPH_OPEN,
                                   line_structuring_element(segment_length, angle))

    n, labels, stats, _ = cv2.connectedComponentsWithStats(linear, connectivity=8)
    has_strong = np.zeros(n, dtype=bool)
    has_strong[np.unique(labels[(response > strong_threshold) & (linear > 0)])] = True
    long_enough = np.hypot(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]) >= min_length
    keep = has_strong & long_enough
    keep[0] = False
    mask = keep[labels].astype(np.uint8) * 255

    if region_weight is not None:
        mask[region_weight < 0.5] = 0
    if dilate:
        cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        mask = cv2.dilate(mask, cross, iterations=int(dilate))
    return mask


def inpaint_scratches(bgr, mask, radius=3, method="ns"):
    """
    Fill masked pixels from their surroundings.

    method="ns"    Navier-Stokes based inpainting (Bertalmio et al. [4]).
    method="telea" Fast marching method (Telea 2004).
    """
    if mask is None or not np.any(mask):
        return bgr.copy()
    flag = cv2.INPAINT_NS if method == "ns" else cv2.INPAINT_TELEA
    return cv2.inpaint(bgr, mask, float(radius), flag)
