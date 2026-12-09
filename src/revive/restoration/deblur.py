"""Blur estimation and Richardson-Lucy deconvolution.

Blur is estimated with the re-blur gradient ratio of Zhuo & Sim (2011):
blurring an edge of unknown Gaussian blur ``s`` again with a known ``s_r``
reduces its gradient magnitude by ``sqrt(s^2 + s_r^2) / s``.  Solving for
``s`` at strong edges and taking the median gives a robust global estimate,
which then sets the point-spread function for deconvolution.
"""
import cv2
import numpy as np

# Linear correction fitted on synthetic Gaussian blur (sigma 1-4) of the
# sample photo; the raw ratio estimate under-reads strong blur slightly.
CALIBRATION = (1.27, -0.40)


def _gradient(image):
    gx = cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(image, cv2.CV_32F, 0, 1, ksize=3)
    return np.hypot(gx, gy)


def estimate_blur_sigma(gray, reblur=1.5, calibrated=True):
    """Return the estimated Gaussian blur sigma (pixels) of a grayscale image."""
    gray = gray.astype(np.uint8)
    g = gray.astype(np.float32)
    g1 = _gradient(g)
    g2 = _gradient(cv2.GaussianBlur(g, (0, 0), reblur))
    edges = cv2.Canny(cv2.GaussianBlur(gray, (0, 0), 1.0), 30, 90) > 0
    if edges.sum() < 50:
        return 0.0
    selected = edges & (g1 >= np.percentile(g1[edges], 50)) & (g2 > 1e-3)
    ratio = g1[selected] / g2[selected]
    ratio = ratio[ratio > 1.01]
    if ratio.size < 50:
        return 0.0
    sigma = float(np.median(np.clip(reblur / np.sqrt(ratio ** 2 - 1.0), 0, 8)))
    if calibrated:
        a, b = CALIBRATION
        sigma = max(0.0, a * sigma + b)
    return sigma


def gaussian_psf(sigma):
    size = int(np.ceil(3 * sigma)) * 2 + 1
    k = cv2.getGaussianKernel(size, sigma)
    return (k @ k.T).astype(np.float32)


def richardson_lucy(channel, psf, iterations=20):
    """Classic multiplicative Richardson-Lucy deconvolution on one channel."""
    observed = channel.astype(np.float32) + 1.0
    estimate = observed.copy()
    flipped = psf[::-1, ::-1]
    for _ in range(int(iterations)):
        blurred = cv2.filter2D(estimate, -1, psf, borderType=cv2.BORDER_REFLECT)
        ratio = observed / np.maximum(blurred, 1e-3)
        estimate *= cv2.filter2D(ratio, -1, flipped, borderType=cv2.BORDER_REFLECT)
    return estimate - 1.0


def choose_iterations(residual_noise):
    """Fewer iterations when noise remains, because RL amplifies it."""
    if residual_noise > 3.0:
        return 8
    if residual_noise > 1.5:
        return 12
    return 25


def deblur(bgr, sigma=None, iterations=None, min_sigma=0.9):
    """Deconvolve the luminance channel; returns (image, sigma, iterations)."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    lum = lab[:, :, 0]
    if sigma is None:
        sigma = estimate_blur_sigma(lum)
    if sigma < min_sigma:
        return bgr.copy(), float(sigma), 0
    if iterations is None:
        from .operators import estimate_noise_sigma
        iterations = choose_iterations(estimate_noise_sigma(lum))
    psf = gaussian_psf(min(sigma, 6.0))
    pad = psf.shape[0]
    padded = cv2.copyMakeBorder(lum.astype(np.float32), pad, pad, pad, pad,
                                cv2.BORDER_REFLECT)
    out = richardson_lucy(padded, psf, iterations)[pad:-pad, pad:-pad]
    lab[:, :, 0] = np.clip(np.rint(out), 0, 255).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), float(sigma), int(iterations)
