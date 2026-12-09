"""Tests for Stage 4 restoration, soft-mask blending, and evaluation metrics."""
import cv2
import numpy as np
import pytest

from src.revive.damage.detection import build_damage_maps
from src.revive.evaluation.metrics import evaluate, mse, psnr, ssim
from src.revive.restoration import RestorationConfig, restore, soft_blend, strength_map
from src.revive.restoration import operators as ops
from src.revive.utils.synthetic_damage import add_fading, create_damaged_image


def _smooth_image(h=320, w=400):
    """Smooth gradients plus a few soft shapes: a stand-in for a clean photo."""
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    base = 40 + 150 * (x / w) * 0.6 + 60 * (y / h) * 0.4
    img = np.stack([base, base * 0.9 + 10, base * 0.8 + 20], axis=2)
    cv2.circle(img, (120, 140), 60, (20, 20, 20), -1)
    cv2.rectangle(img, (240, 60), (360, 220), (230, 230, 230), -1)
    img = cv2.GaussianBlur(img, (0, 0), 2.0)
    return np.clip(img, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- metrics
def test_metrics_identity_and_known_mse():
    a = _smooth_image()
    assert mse(a, a) == 0
    assert psnr(a, a) == float("inf")
    assert ssim(a, a) == pytest.approx(1.0)

    b = np.clip(a.astype(np.int16) + 10, 0, 255).astype(np.uint8)
    expected = np.mean((a.astype(float) - b.astype(float)) ** 2)
    assert mse(a, b) == pytest.approx(expected)
    assert psnr(a, b) == pytest.approx(10 * np.log10(255 ** 2 / expected))


def test_masked_metrics_isolate_regions():
    a = _smooth_image()
    b = a.copy()
    b[:, :200] = 0                                   # change only the left half
    right = np.zeros(a.shape[:2], bool); right[:, 210:] = True
    res = evaluate(a, b, {"right": right})
    assert res["right"]["mse"] == 0
    assert res["all"]["mse"] > 0


# ---------------------------------------------------------------- blending
def test_soft_blend_preserves_where_alpha_zero():
    current = _smooth_image()
    candidate = np.zeros_like(current)
    alpha = np.zeros(current.shape[:2], np.float32)
    alpha[:, 200:] = 1.0
    out = soft_blend(candidate, current, alpha)
    assert np.array_equal(out[:, :200], current[:, :200])
    assert np.all(out[:, 200:] == 0)


def test_strength_map_is_bounded_and_monotone():
    score = np.tile(np.linspace(0, 1, 200, dtype=np.float32), (50, 1))
    alpha = strength_map(score, 0.3, 0.6, feather_sigma=0)
    assert alpha.min() == 0 and alpha.max() == 1
    assert np.all(np.diff(alpha[0]) >= -1e-6)


# ---------------------------------------------------------------- operators
def test_fading_inversion_recovers_model_and_ignores_clean():
    clean = _smooth_image()
    faded, _ = add_fading(clean, strength=0.35)
    restored = ops.contrast_restore(faded, mode="model")
    assert psnr(clean, restored) > psnr(clean, faded) + 5
    # A clean image (blacks present) must be left untouched.
    assert np.array_equal(ops.contrast_restore(clean, mode="model"), clean)


def test_scratch_mask_finds_lines_not_smooth_content():
    clean = _smooth_image()
    assert not ops.pixel_scratch_mask(cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY)).any()

    scratched = clean.copy()
    cv2.line(scratched, (20, 300), (380, 280), (255, 255, 255), 2)
    mask = ops.pixel_scratch_mask(cv2.cvtColor(scratched, cv2.COLOR_BGR2GRAY))
    line = np.zeros(clean.shape[:2], np.uint8)
    cv2.line(line, (20, 300), (380, 280), 255, 2)
    recall = np.mean(mask[line > 0] > 0)
    assert recall > 0.8


def test_denoise_reduces_error():
    clean = _smooth_image()
    noisy = np.clip(clean + np.random.default_rng(0).normal(0, 12, clean.shape), 0, 255).astype(np.uint8)
    assert psnr(clean, ops.denoise(noisy, sigma=12)) > psnr(clean, noisy) + 2


# ---------------------------------------------------------------- engine
def test_restore_outputs_and_decisions():
    damaged, _ = create_damaged_image(_smooth_image(), seed=3)
    result = restore(damaged)
    assert result["restored"].shape == damaged.shape
    assert result["restored"].dtype == np.uint8
    assert set(result["decisions"]) == {"scratches", "noise", "fading", "blur"}
    for alpha in result["strengths"].values():
        assert alpha.min() >= 0 and alpha.max() <= 1


def test_adaptive_preserves_clean_image_better_than_uniform():
    # _smooth_image() is built with a sigma=2 Gaussian blur, which the
    # blur-aware deconvolution correctly detects. Compare the preservation
    # behaviour with the legacy sharpening path so the test isolates blending.
    clean = _smooth_image()
    config = RestorationConfig(deblur_method="unsharp")
    adaptive = restore(clean, mode="adaptive", config=config)["restored"]
    uniform = restore(clean, mode="uniform", config=config)["restored"]
    assert psnr(clean, adaptive) > psnr(clean, uniform)


def test_restoration_improves_scratched_image():
    clean = _smooth_image()
    damaged, _ = create_damaged_image(clean, ["scratches"], seed=5)
    restored = restore(damaged, build_damage_maps(damaged))["restored"]
    assert psnr(clean, restored) > psnr(clean, damaged)


def test_localized_synthetic_damage_leaves_rest_untouched():
    clean = _smooth_image()
    damaged, masks, soft = create_damaged_image(clean, ["fading"], seed=1,
                                                localized=True, return_soft=True)
    outside = soft["fading"] < 1e-3
    assert outside.any() and (~outside).any()
    assert np.array_equal(damaged[outside], clean[outside])
