"""Full-reference quality metrics: MSE, PSNR, SSIM — globally or inside a mask.

Masked variants answer REVIVE's preservation question: how much did the
restoration change regions that were *not* damaged, and how much did it help
regions that were?

SSIM follows Wang et al. (2004): 11x11 Gaussian window (sigma = 1.5),
K1 = 0.01, K2 = 0.03, L = 255, computed on luminance. The masked SSIM is the
mean of the SSIM map over the masked pixels.
"""
import cv2
import numpy as np


def _as_float(image):
    return np.asarray(image, dtype=np.float64)


def _luminance(image):
    image = np.asarray(image)
    if image.ndim == 3:
        return cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float64)
    return image.astype(np.float64)


def _mask_bool(mask, shape):
    if mask is None:
        return None
    mask = np.asarray(mask)
    if mask.shape[:2] != shape[:2]:
        raise ValueError("Mask shape does not match image shape.")
    return mask.astype(bool) if mask.dtype == bool else mask > 0


def _check(reference, test):
    if reference.shape != test.shape:
        raise ValueError(f"Shape mismatch: {reference.shape} vs {test.shape}")


def mse(reference, test, mask=None):
    """Mean squared error over all channels (optionally only masked pixels)."""
    _check(reference, test)
    err = (_as_float(reference) - _as_float(test)) ** 2
    m = _mask_bool(mask, reference.shape)
    if m is not None:
        if not m.any():
            return float("nan")
        err = err[m]
    return float(err.mean())


def psnr(reference, test, mask=None, data_range=255.0):
    """Peak signal-to-noise ratio in dB; inf when images are identical."""
    e = mse(reference, test, mask)
    if np.isnan(e):
        return float("nan")
    if e == 0:
        return float("inf")
    return float(10.0 * np.log10(data_range ** 2 / e))


def ssim_map(reference, test, data_range=255.0, sigma=1.5):
    """Per-pixel SSIM map on luminance."""
    _check(reference, test)
    x, y = _luminance(reference), _luminance(test)
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    def g(img):
        return cv2.GaussianBlur(img, (11, 11), sigma, borderType=cv2.BORDER_REFLECT)

    mu_x, mu_y = g(x), g(y)
    sxx = g(x * x) - mu_x ** 2
    syy = g(y * y) - mu_y ** 2
    sxy = g(x * y) - mu_x * mu_y
    num = (2 * mu_x * mu_y + c1) * (2 * sxy + c2)
    den = (mu_x ** 2 + mu_y ** 2 + c1) * (sxx + syy + c2)
    return num / den


def ssim(reference, test, mask=None, data_range=255.0):
    """Mean SSIM (optionally only over masked pixels)."""
    smap = ssim_map(reference, test, data_range)
    m = _mask_bool(mask, reference.shape)
    if m is not None:
        if not m.any():
            return float("nan")
        return float(smap[m].mean())
    return float(smap.mean())


def evaluate(reference, test, regions=None):
    """
    Compute MSE / PSNR / SSIM for the whole image and for each named region.

    regions: optional dict name -> mask, e.g.
             {"damaged": union_of_gt_masks, "undamaged": complement}
    Returns: {"all": {...}, "<region>": {...}, ...}
    """
    out = {"all": {"mse": mse(reference, test),
                   "psnr": psnr(reference, test),
                   "ssim": ssim(reference, test)}}
    for name, mask in (regions or {}).items():
        out[name] = {"mse": mse(reference, test, mask),
                     "psnr": psnr(reference, test, mask),
                     "ssim": ssim(reference, test, mask)}
    return out
