"""Damage-aware restoration decision engine with soft-mask blending (Stage 4).

Pipeline
--------
1. Stage 2/3 score maps S_k(x, y) in [0, 1] are converted to restoration
   strength maps alpha_k(x, y) with a smoothstep ramp between a lower and an
   upper score, followed by Gaussian feathering so there are no hard seams.
2. Operators run in a fixed, physically motivated order:

       scratches -> noise -> fading -> blur

   Scratches are inpainted first so the impulse-like lines are not smeared by
   denoising; sharpening runs last because it would otherwise amplify noise.
3. After each operator the candidate C_k is soft-blended with the current
   image I_{k-1}:

       I_k = alpha_k * C_k + (1 - alpha_k) * I_{k-1}

   Where alpha_k ~ 0 the original pixels are kept exactly (preservation).
4. An operator whose strength map is negligible everywhere is skipped, and the
   engine records why. This is the "decision" part.

``mode="uniform"`` sets every alpha_k = 1 and applies every operator to the
whole image; it is the baseline the adaptive mode is compared against.
"""
from dataclasses import dataclass, field

import cv2
import numpy as np

from ..damage.detection import build_damage_maps
from . import operators as ops


ORDER = ("scratches", "noise", "fading", "blur")
NOISE_SCORE_SCALE = 24.0  # inverse of s_noise = sigma / 24 in detection.score_features


@dataclass
class RestorationConfig:
    # Score -> strength ramps: alpha = 0 below low, 1 above high (smoothstep).
    # Calibrated on localized synthetic pairs (see README "Calibration").
    ramps: dict = field(default_factory=lambda: {
        "noise": (0.18, 0.30),
        "blur": (0.75, 0.95),
        "fading": (0.60, 0.85),
        "scratches": (0.01, 0.06),
    })
    # Gaussian feathering of strength maps (pixels).
    feather_sigma: float = 12.0
    scratch_feather_sigma: float = 1.0
    # Skip an operator if its mean strength is below this.
    min_mean_strength: float = 0.01

    denoise_method: str = "nlmeans"
    sharpen_sigma: float = 1.4
    sharpen_amount: float = 1.2
    contrast_mode: str = "model"        # "model" (PSNR-safe) | "stretch" (perceptual)
    contrast_clahe_clip: float = 0.0
    inpaint_method: str = "ns"
    inpaint_radius: int = 3
    scratch_polarity: str = "both"   # "both" | "bright" | "dark"
    scratch_weak_threshold: float = 25  # lower -> more recall, more false hits
    scratch_strong_threshold: float = 50
    scratch_median_size: int = 11       # ~2x widest scratch; raise for wide creases


def smoothstep(x, low, high):
    t = np.clip((x - low) / max(high - low, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def strength_map(score_map, low, high, feather_sigma):
    """Convert a [0,1] damage score map into a feathered [0,1] strength map."""
    alpha = smoothstep(score_map.astype(np.float32), low, high)
    if feather_sigma and feather_sigma > 0:
        alpha = cv2.GaussianBlur(alpha, (0, 0), feather_sigma)
    return np.clip(alpha, 0.0, 1.0).astype(np.float32)


def soft_blend(candidate, current, alpha):
    """I_out = alpha * candidate + (1 - alpha) * current, per pixel."""
    a = alpha[..., None] if candidate.ndim == 3 else alpha
    out = a * candidate.astype(np.float32) + (1.0 - a) * current.astype(np.float32)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def restore(bgr, analysis=None, mode="adaptive", config=None, operations=ORDER):
    """
    Restore a BGR uint8 image.

    Args:
        bgr: input image (already passed through ``prepare_image``).
        analysis: output of ``build_damage_maps``; computed if omitted.
        mode: "adaptive" (damage-aware, soft-blended) or "uniform" (baseline).
        config: RestorationConfig.
        operations: subset / order of operations to run.

    Returns dict with:
        restored      final image
        stages        image after each executed operator
        strengths     alpha_k map per operation (float32, [0,1])
        scratch_mask  pixel mask used for inpainting
        decisions     per-operation record: applied?, mean/coverage, reason
    """
    if mode not in ("adaptive", "uniform"):
        raise ValueError("mode must be 'adaptive' or 'uniform'")
    config = config or RestorationConfig()
    if analysis is None:
        analysis = build_damage_maps(bgr)
    score_maps = analysis["score_maps"]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    shape = gray.shape

    strengths = {}
    for name in operations:
        if mode == "uniform":
            strengths[name] = np.ones(shape, dtype=np.float32)
        else:
            low, high = config.ramps[name]
            sigma = config.scratch_feather_sigma if name == "scratches" else config.feather_sigma
            strengths[name] = strength_map(score_maps[name], low, high, sigma)

    current = bgr.copy()
    stages, decisions = {}, {}
    scratch_mask = np.zeros(shape, dtype=np.uint8)

    for name in operations:
        alpha = strengths[name]
        mean_alpha = float(alpha.mean())
        coverage = float(np.mean(alpha >= 0.5))
        record = {"mean_strength": mean_alpha, "coverage": coverage}

        if name == "fading" and mode == "adaptive" and config.contrast_mode == "model":
            # Fading is decided globally from the black-level lift (see
            # operators.estimate_fading); the regional fading score is kept
            # for reporting only because calibration showed it cannot tell
            # faded regions from bright low-contrast content.
            lum = cv2.cvtColor(current, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
            fade_alpha = ops.estimate_fading(lum)
            record["estimated_alpha"] = fade_alpha
            if fade_alpha <= 0:
                decisions[name] = {**record, "applied": False,
                                   "reason": "no black-level lift (not globally faded)"}
                continue
            alpha = np.ones(shape, dtype=np.float32)
            strengths[name] = alpha
            record.update(mean_strength=1.0, coverage=1.0)
        elif mode == "adaptive" and mean_alpha < config.min_mean_strength:
            decisions[name] = {**record, "applied": False,
                               "reason": "strength below min_mean_strength"}
            continue

        if name == "scratches":
            region = None if mode == "uniform" else alpha
            scratch_mask = ops.pixel_scratch_mask(
                cv2.cvtColor(current, cv2.COLOR_BGR2GRAY), region_weight=region,
                polarity=config.scratch_polarity,
                weak_threshold=config.scratch_weak_threshold,
                strong_threshold=config.scratch_strong_threshold,
                median_size=config.scratch_median_size)
            if not np.any(scratch_mask):
                decisions[name] = {**record, "applied": False,
                                   "reason": "no thin-line components found"}
                continue
            candidate = ops.inpaint_scratches(current, scratch_mask,
                                              config.inpaint_radius, config.inpaint_method)
            # Blend only on the scratch pixels themselves (lightly feathered).
            alpha = (scratch_mask.astype(np.float32) / 255.0)
            if config.scratch_feather_sigma > 0:
                alpha = np.maximum(alpha, cv2.GaussianBlur(alpha, (0, 0), config.scratch_feather_sigma))
            strengths[name] = alpha
            record["coverage"] = float(np.mean(scratch_mask > 0))
            record["mean_strength"] = float(alpha.mean())
        elif name == "noise":
            # Estimate sigma where the engine believes noise is present; a
            # global estimate is diluted by clean regions when noise is local.
            flagged = alpha >= 0.5
            if mode == "adaptive" and flagged.mean() > 0.01:
                sigma = float(np.median(score_maps["noise"][flagged])) * NOISE_SCORE_SCALE
            else:
                sigma = ops.estimate_noise_sigma(cv2.cvtColor(current, cv2.COLOR_BGR2GRAY))
            record["estimated_sigma"] = sigma
            candidate = ops.denoise(current, sigma=sigma, method=config.denoise_method)
        elif name == "fading":
            candidate = ops.contrast_restore(current, mode=config.contrast_mode,
                                             clahe_clip=config.contrast_clahe_clip)
        elif name == "blur":
            candidate = ops.unsharp_mask(current, config.sharpen_sigma, config.sharpen_amount)
        else:
            raise ValueError(f"Unknown operation: {name}")

        current = soft_blend(candidate, current, alpha)
        stages[name] = current.copy()
        decisions[name] = {**record, "applied": True}

    return {
        "restored": current,
        "stages": stages,
        "strengths": strengths,
        "scratch_mask": scratch_mask,
        "decisions": decisions,
        "mode": mode,
    }
