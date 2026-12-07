"""Full-reference MSE, PSNR, and SSIM metrics with optional region masks."""
import cv2
import numpy as np


def _luminance(image):
    image = np.asarray(image)
    if image.ndim == 3:
        return cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float64)
    return image.astype(np.float64)


def _mask(mask, shape):
    if mask is None:
        return None
    mask = np.asarray(mask)
    if mask.shape[:2] != shape[:2]:
        raise ValueError("Mask shape does not match image shape.")
    return mask.astype(bool) if mask.dtype == bool else mask > 0


def _check(reference, test):
    if np.asarray(reference).shape != np.asarray(test).shape:
        raise ValueError("Reference and test image shapes differ.")


def mse(reference, test, mask=None):
    _check(reference, test)
    err = (np.asarray(reference, dtype=np.float64) - np.asarray(test, dtype=np.float64)) ** 2
    selected = _mask(mask, np.asarray(reference).shape)
    if selected is not None:
        if not selected.any():
            return float("nan")
        err = err[selected]
    return float(err.mean())


def psnr(reference, test, mask=None, data_range=255.0):
    value = mse(reference, test, mask)
    if np.isnan(value):
        return float("nan")
    if value == 0:
        return float("inf")
    return float(10.0 * np.log10(data_range ** 2 / value))


def ssim_map(reference, test, data_range=255.0, sigma=1.5):
    _check(reference, test)
    x, y = _luminance(reference), _luminance(test)
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2

    def blur(image):
        return cv2.GaussianBlur(image, (11, 11), sigma, borderType=cv2.BORDER_REFLECT)

    mux, muy = blur(x), blur(y)
    sxx, syy = blur(x * x) - mux ** 2, blur(y * y) - muy ** 2
    sxy = blur(x * y) - mux * muy
    return ((2 * mux * muy + c1) * (2 * sxy + c2) /
            ((mux ** 2 + muy ** 2 + c1) * (sxx + syy + c2)))


def ssim(reference, test, mask=None, data_range=255.0):
    values = ssim_map(reference, test, data_range)
    selected = _mask(mask, np.asarray(reference).shape)
    if selected is not None:
        if not selected.any():
            return float("nan")
        values = values[selected]
    return float(values.mean())


def evaluate(reference, test, regions=None):
    """Return metrics for the full image and each named boolean region."""
    result = {"all": {"mse": mse(reference, test),
                       "psnr": psnr(reference, test),
                       "ssim": ssim(reference, test)}}
    for name, region in (regions or {}).items():
        result[name] = {"mse": mse(reference, test, region),
                        "psnr": psnr(reference, test, region),
                        "ssim": ssim(reference, test, region)}
    return result
