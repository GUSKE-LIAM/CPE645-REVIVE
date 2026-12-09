"""Damage-aware restoration decision engine with soft-mask blending."""
from dataclasses import dataclass, field

import cv2
import numpy as np

from ..damage.detection import build_damage_maps
from . import operators as ops
from .cracks import CrackParams, detect_cracks, grow_crack_network, snap_mask
from .deblur import deblur as rl_deblur, estimate_blur_sigma

ORDER = ("scratches", "noise", "fading", "blur")
NOISE_SCORE_SCALE = 24.0


@dataclass
class RestorationConfig:
    ramps: dict = field(default_factory=lambda: {
        "noise": (0.18, 0.30), "blur": (0.75, 0.95),
        "fading": (0.60, 0.85), "scratches": (0.01, 0.06)})
    feather_sigma: float = 12.0
    scratch_feather_sigma: float = 1.0
    min_mean_strength: float = 0.01
    denoise_method: str = "nlmeans"
    denoise_keep: float = 0.35          # share of original grain kept (texture)
    sharpen_sigma: float = 1.4
    # Selected by outputs/calibration/results.csv on the 20-image clean set.
    sharpen_amount: float = 0.6
    contrast_mode: str = "model"
    contrast_clahe_clip: float = 0.0
    inpaint_method: str = "ns"
    inpaint_radius: int = 3
    scratch_polarity: str = "both"
    scratch_weak_threshold: float = 25
    scratch_strong_threshold: float = 50
    scratch_median_size: int = 11
    aggressive_real_damage: bool = False
    broad_damage_threshold: float = 24.0
    broad_inpaint_radius: int = 5
    allow_large_inpaint: bool = False
    lama_model_path: str | None = None
    lama_mask_threshold: float = 55.0
    lama_allow_large_mask: bool = False
    protect_outside_mask: bool = True
    # "classic": thin-line scratch detector (synthetic experiments).
    # "fold": fold-aware crack detector for real damaged scans.
    crack_detector: str = "classic"
    fold_inpaint_radius: int = 5
    # fold mode: add bright crack branches that connect to detected cracks
    grow_network: bool = True
    # fold/reviewed masks: "exemplar" copies texture into wide damage, "diffusion" is NS/Telea only
    fold_fill: str = "exemplar"
    crack_params: CrackParams = field(default_factory=CrackParams)
    # "rl": blur-estimated Richardson-Lucy deconvolution; "unsharp": legacy sharpening.
    deblur_method: str = "rl"
    # Snap a loosely painted reviewed mask to the crack pixels inside it.
    snap_reviewed_mask: bool = False
    # Clean benchmark images estimate sigma <= 0.70; Gaussian blur of 1.1 estimates >= 0.87.
    deblur_min_sigma: float = 0.8
    deblur_full_sigma: float = 1.1
    # Closed-loop check: reject/soften deconvolution that inflates noise.
    verify_deblur: bool = True
    deblur_max_noise_gain: float = 1.5


def smoothstep(x, low, high):
    t = np.clip((x - low) / max(high - low, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def strength_map(score_map, low, high, feather_sigma):
    alpha = smoothstep(score_map.astype(np.float32), low, high)
    if feather_sigma and feather_sigma > 0:
        alpha = cv2.GaussianBlur(alpha, (0, 0), feather_sigma)
    return np.clip(alpha, 0.0, 1.0).astype(np.float32)


def soft_blend(candidate, current, alpha):
    a = alpha[..., None] if candidate.ndim == 3 else alpha
    out = a * candidate.astype(np.float32) + (1.0 - a) * current.astype(np.float32)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def _verify_deblur(before, candidate, sigma, iterations, config):
    """Closed-loop check: accept deconvolution only if it does not inflate noise.

    Noise is re-measured with the same MAD estimator used for detection. If
    the gain is too large the deconvolution is retried with half the
    iterations, and rejected if it still fails.
    """
    def noise(img):
        return ops.estimate_noise_sigma(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))

    base = noise(before)
    limit = config.deblur_max_noise_gain * base + 0.5
    after = noise(candidate)
    check = {"noise_before": base, "noise_after": after, "retries": 0}
    while after > limit and iterations > 4:
        iterations //= 2
        candidate, _, _ = rl_deblur(before, sigma=sigma, iterations=iterations,
                                    min_sigma=config.deblur_min_sigma)
        after = noise(candidate)
        check.update(noise_after=after, retries=check["retries"] + 1,
                     final_iterations=iterations)
    check["passed"] = bool(after <= limit)
    return (candidate if check["passed"] else None), check


def restore(bgr, analysis=None, mode="adaptive", config=None, operations=ORDER,
            damage_mask=None):
    """Run restoration and return the image plus intermediate diagnostics."""
    if mode not in ("adaptive", "uniform"):
        raise ValueError("mode must be 'adaptive' or 'uniform'")
    if bgr is None or bgr.dtype != np.uint8 or bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError("restore expects a uint8 BGR image")
    config = config or RestorationConfig()
    if damage_mask is not None:
        if damage_mask.shape != bgr.shape[:2]:
            raise ValueError("damage_mask must match the image dimensions")
        damage_mask = (damage_mask > 0).astype(np.uint8) * 255
        # Reviewed-mask LaMa output should not be darkened or sharpened again
        # by whole-image operators. Those stages can corrupt newly reconstructed
        # pixels even though the mask itself is accurate.
        if config.lama_model_path and config.protect_outside_mask:
            operations = ("scratches",)
    analysis = analysis if analysis is not None else build_damage_maps(bgr)
    score_maps = analysis["score_maps"]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    shape = gray.shape
    strengths = {}
    for name in operations:
        if name not in score_maps:
            raise ValueError(f"Missing damage score map for operation: {name}")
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
        record = {"mean_strength": float(alpha.mean()),
                  "coverage": float(np.mean(alpha >= 0.5))}
        blur_sigma = None
        if name == "blur" and config.deblur_method == "rl":
            blur_sigma = estimate_blur_sigma(cv2.cvtColor(current, cv2.COLOR_BGR2GRAY))
            record["estimated_sigma"] = blur_sigma
            if blur_sigma < config.deblur_min_sigma:
                decisions[name] = {**record, "applied": False,
                                   "reason": f"image already sharp (blur sigma {blur_sigma:.2f})"}
                continue
            if mode == "adaptive":
                # A clearly blurred photo is deblurred everywhere; borderline
                # blur stays limited to regions the blur score map flags.
                confidence = float(smoothstep(np.float32(blur_sigma), config.deblur_min_sigma,
                                              config.deblur_full_sigma))
                alpha = np.maximum(alpha, confidence).astype(np.float32)
                strengths[name] = alpha
                record.update(mean_strength=float(alpha.mean()),
                              coverage=float(np.mean(alpha >= 0.5)),
                              global_confidence=confidence)
        bypass_min = (name == "scratches" and
                      (damage_mask is not None or config.crack_detector == "fold"))
        if name == "fading" and mode == "adaptive" and config.contrast_mode == "model":
            lum = cv2.cvtColor(current, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
            estimated = ops.estimate_fading(lum)
            record["estimated_alpha"] = estimated
            if estimated <= 0:
                decisions[name] = {**record, "applied": False,
                                   "reason": "no black-level lift (not globally faded)"}
                continue
            alpha = np.ones(shape, dtype=np.float32)
            strengths[name] = alpha
            record.update(mean_strength=1.0, coverage=1.0)
        elif (mode == "adaptive" and not bypass_min
              and record["mean_strength"] < config.min_mean_strength):
            decisions[name] = {**record, "applied": False,
                               "reason": "strength below min_mean_strength"}
            continue

        if name == "scratches":
            region = None if mode == "uniform" else alpha
            if damage_mask is not None:
                scratch_mask = damage_mask.copy()
                if config.snap_reviewed_mask:
                    record["painted_coverage"] = float(np.mean(scratch_mask > 0))
                    scratch_mask = snap_mask(current, scratch_mask)
            elif config.crack_detector == "fold":
                scratch_mask = detect_cracks(current, config.crack_params)
                if config.grow_network and scratch_mask.any():
                    scratch_mask = grow_crack_network(current, scratch_mask)
            else:
                scratch_mask = (ops.pixel_scratch_mask(
                                cv2.cvtColor(current, cv2.COLOR_BGR2GRAY), region_weight=region,
                                polarity=config.scratch_polarity,
                                weak_threshold=config.scratch_weak_threshold,
                                strong_threshold=config.scratch_strong_threshold,
                                median_size=config.scratch_median_size))
            record["detector"] = ("reviewed mask" if damage_mask is not None
                                  else config.crack_detector)
            if damage_mask is None and config.aggressive_real_damage and mode == "adaptive":
                broad = ops.broad_damage_mask(
                    cv2.cvtColor(current, cv2.COLOR_BGR2GRAY),
                    region_weight=None,
                    threshold=config.broad_damage_threshold,
                    include_irregular=config.allow_large_inpaint)
                scratch_mask = np.maximum(scratch_mask, broad)
            if not np.any(scratch_mask):
                decisions[name] = {**record, "applied": False,
                                   "reason": "no thin-line components found"}
                continue
            if config.lama_model_path and damage_mask is None:
                from .lama import LamaInpainter
                lama_mask = ops.broad_damage_mask(
                    cv2.cvtColor(current, cv2.COLOR_BGR2GRAY),
                    threshold=config.lama_mask_threshold,
                    include_irregular=config.lama_allow_large_mask, dilate=1)
                # Keep the explicit thin-scratch detector as part of the mask.
                lama_mask = np.maximum(lama_mask, scratch_mask)
                candidate = LamaInpainter(config.lama_model_path).inpaint(
                    current, lama_mask)
                scratch_mask = lama_mask
            elif config.lama_model_path:
                from .lama import LamaInpainter
                candidate = LamaInpainter(config.lama_model_path).inpaint(
                    current, scratch_mask)
            else:
                radius = (config.broad_inpaint_radius
                          if config.allow_large_inpaint else config.inpaint_radius)
                if config.crack_detector == "fold" or damage_mask is not None:
                    radius = max(radius, config.fold_inpaint_radius)
                if ((config.crack_detector == "fold" or damage_mask is not None)
                        and config.fold_fill == "exemplar"):
                    from .exemplar import fill_large_and_small
                    candidate = fill_large_and_small(current, scratch_mask)
                    record["fill"] = "exemplar + diffusion"
                else:
                    candidate = ops.inpaint_scratches(current, scratch_mask,
                                                      radius, config.inpaint_method)
            alpha = scratch_mask.astype(np.float32) / 255.0
            if config.scratch_feather_sigma > 0:
                alpha = np.maximum(alpha, cv2.GaussianBlur(
                    alpha, (0, 0), config.scratch_feather_sigma))
            strengths[name] = alpha
            record["coverage"] = float(np.mean(scratch_mask > 0))
            record["mean_strength"] = float(alpha.mean())
        elif name == "noise":
            flagged = alpha >= 0.5
            if mode == "adaptive" and flagged.mean() > 0.01:
                sigma = float(np.median(score_maps["noise"][flagged])) * NOISE_SCORE_SCALE
            else:
                sigma = ops.estimate_noise_sigma(cv2.cvtColor(current, cv2.COLOR_BGR2GRAY))
            record["estimated_sigma"] = sigma
            candidate = ops.denoise(current, sigma=sigma, method=config.denoise_method,
                                    keep=config.denoise_keep)
        elif name == "fading":
            candidate = ops.contrast_restore(current, mode=config.contrast_mode,
                                             clahe_clip=config.contrast_clahe_clip)
        elif name == "blur":
            if config.deblur_method == "rl":
                candidate, _, iters = rl_deblur(current, sigma=blur_sigma,
                                                min_sigma=config.deblur_min_sigma)
                record["rl_iterations"] = iters
                if config.verify_deblur:
                    candidate, check = _verify_deblur(current, candidate, blur_sigma,
                                                      iters, config)
                    record["verification"] = check
                    if candidate is None:
                        decisions[name] = {**record, "applied": False,
                                           "reason": "rejected by verification (noise gain)"}
                        continue
            else:
                candidate = ops.unsharp_mask(current, config.sharpen_sigma,
                                             config.sharpen_amount)
        else:
            raise ValueError(f"Unknown operation: {name}")
        current = soft_blend(candidate, current, alpha)
        stages[name] = current.copy()
        decisions[name] = {**record, "applied": True}

    if damage_mask is not None and config.protect_outside_mask:
        outside = damage_mask == 0
        current[outside] = bgr[outside]
    return {"restored": current, "stages": stages, "strengths": strengths,
            "scratch_mask": scratch_mask, "decisions": decisions, "mode": mode}
