"""Tests for fold-aware crack detection, blur-estimated deblurring, and the web app."""
import io

import cv2
import numpy as np
import pytest

from src.revive.evaluation.metrics import psnr
from src.revive.restoration import RestorationConfig, restore
from src.revive.restoration.cracks import detect_cracks
from src.revive.restoration.deblur import deblur, estimate_blur_sigma


def _textured_photo(h=360, w=480, seed=0):
    """Smooth shading plus fine texture and a few shapes; sharp, like a clean scan."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    base = 70 + 60 * np.sin(x / 90.0) + 40 * np.cos(y / 70.0)
    img = np.repeat(base[..., None], 3, axis=2)
    cv2.circle(img, (150, 170), 70, (40, 40, 40), -1)
    cv2.rectangle(img, (280, 70), (420, 240), (200, 200, 200), -1)
    img += rng.normal(0, 3, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def _add_fold(img, x0=0, y0=200, x1=479, y1=230):
    """Draw a long, slightly jagged bright crack like a fold line."""
    out = img.copy()
    truth = np.zeros(img.shape[:2], np.uint8)
    n = 40
    xs = np.linspace(x0, x1, n)
    ys = np.linspace(y0, y1, n) + np.random.default_rng(1).normal(0, 1.2, n)
    pts = np.stack([xs, ys], 1).astype(np.int32)
    cv2.polylines(out, [pts], False, (235, 235, 230), 3)
    cv2.polylines(truth, [pts], False, 255, 3)
    return out, truth


def test_fold_crack_is_detected():
    clean = _textured_photo()
    cracked, truth = _add_fold(clean)
    mask = detect_cracks(cracked)
    recall = (mask[truth > 0] > 0).mean()
    assert recall > 0.7


def test_fold_detector_leaves_clean_photo_alone():
    mask = detect_cracks(_textured_photo())
    assert (mask > 0).mean() < 0.01


def test_fold_repair_improves_cracked_photo():
    clean = _textured_photo()
    cracked, _ = _add_fold(clean)
    out = restore(cracked, config=RestorationConfig(crack_detector="fold"),
                  operations=("scratches",))["restored"]
    assert psnr(clean, out) > psnr(clean, cracked) + 3


def test_blur_estimate_tracks_true_blur():
    sharp = cv2.cvtColor(_textured_photo(), cv2.COLOR_BGR2GRAY)
    low = estimate_blur_sigma(cv2.GaussianBlur(sharp, (0, 0), 1.2))
    high = estimate_blur_sigma(cv2.GaussianBlur(sharp, (0, 0), 2.5))
    assert estimate_blur_sigma(sharp) < 0.8
    assert 0.8 < low < high


def test_deblur_improves_blurred_image_and_skips_sharp_one():
    sharp = _textured_photo()
    blurred = cv2.GaussianBlur(sharp, (0, 0), 2.0)
    restored, sigma, iterations = deblur(blurred)
    assert iterations > 0 and sigma > 1.0
    assert psnr(sharp, restored) > psnr(sharp, blurred)
    same, _, skipped = deblur(sharp)
    assert skipped == 0 and np.array_equal(same, sharp)


def test_engine_reports_deblur_verification():
    blurred = cv2.GaussianBlur(_textured_photo(), (0, 0), 2.0)
    result = restore(blurred, operations=("blur",))
    decision = result["decisions"]["blur"]
    assert decision["applied"]
    assert decision["verification"]["passed"]


def test_reviewed_mask_is_used_even_when_scores_are_low():
    clean = _textured_photo()
    mask = np.zeros(clean.shape[:2], np.uint8)
    mask[100:104, 50:250] = 255
    damaged = clean.copy()
    damaged[mask > 0] = 255
    result = restore(damaged, damage_mask=mask, operations=("scratches",),
                     config=RestorationConfig(protect_outside_mask=False))
    assert result["decisions"]["scratches"]["applied"]
    assert psnr(clean, result["restored"]) > psnr(clean, damaged)


def test_webapp_restore_endpoint():
    flask = pytest.importorskip("flask")  # noqa: F841
    from src.revive.webapp import create_app

    client = create_app().test_client()
    assert client.get("/").status_code == 200
    ok, buf = cv2.imencode(".png", _add_fold(_textured_photo())[0])
    response = client.post("/api/restore", data={"image": (io.BytesIO(buf.tobytes()), "photo.png")},
                           content_type="multipart/form-data")
    assert response.status_code == 200
    data = response.get_json()
    assert data["after"].startswith("data:image/png;base64,")
    assert list(data["decisions"]) == ["scratches", "noise", "fading", "blur"]
    bad = client.post("/api/restore", data={"image": (io.BytesIO(b"not an image"), "x.txt")},
                      content_type="multipart/form-data")
    assert bad.status_code == 400


# ---------------------------------------------------------------- mask snapping
def _crazed():
    clean = _textured_photo(seed=3)
    rng = np.random.default_rng(5)
    cracked, truth = clean.copy(), np.zeros(clean.shape[:2], np.uint8)
    for _ in range(25):
        x, y, a = rng.uniform(0, 480), rng.uniform(0, 360), rng.uniform(0, 2 * np.pi)
        pts = []
        for _ in range(30):
            a += rng.normal(0, 0.3)
            x += 4 * np.cos(a)
            y += 4 * np.sin(a)
            pts.append((int(x), int(y)))
        pts = np.array(pts, np.int32)
        cv2.polylines(cracked, [pts], False, (230, 230, 230), 2)
        cv2.polylines(truth, [pts], False, 255, 2)
    return clean, cracked, truth


def test_snapping_beats_filling_a_loosely_painted_mask():
    from src.revive.restoration.cracks import snap_mask
    clean, cracked, truth = _crazed()
    painted = cv2.dilate(truth, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
    snapped = snap_mask(cracked, painted)
    assert (snapped > 0).mean() < 0.6 * (painted > 0).mean()
    assert (snapped[truth > 0] > 0).mean() > 0.7
    broad = cv2.inpaint(cracked, painted, 5, cv2.INPAINT_NS)
    tight = cv2.inpaint(cracked, snapped, 5, cv2.INPAINT_NS)
    assert psnr(clean, tight) > psnr(clean, broad)


def test_snapping_never_leaves_the_painted_area():
    from src.revive.restoration.cracks import snap_mask
    _, cracked, _ = _crazed()
    painted = np.zeros(cracked.shape[:2], np.uint8)
    painted[50:150, 50:250] = 255
    assert not snap_mask(cracked, painted)[painted == 0].any()


# ---------------------------------------------------------------- finishing
def test_finish_tone_options():
    from src.revive.finish import FinishParams, finish
    img = _textured_photo()
    faded = (img * 0.6 + 60).astype(np.uint8)
    toned, applied = finish(faded, FinishParams(clarity=0, colour=0))
    assert np.percentile(toned, 99.5) - np.percentile(toned, 0.5) > \
        np.percentile(faded, 99.5) - np.percentile(faded, 0.5)
    assert "auto_tone" in applied
    grey, _ = finish(img, FinishParams(tone="neutral", colour=0))
    lab = cv2.cvtColor(grey, cv2.COLOR_BGR2LAB).astype(int)
    assert np.abs(lab[:, :, 1:] - 128).max() <= 2
    sepia, _ = finish(img, FinishParams(tone="sepia", colour=0))
    assert cv2.cvtColor(sepia, cv2.COLOR_BGR2LAB)[:, :, 2].mean() > 135


def test_colour_slider_changes_filtered_black_and_white_photo():
    from src.revive.finish import FinishParams, finish
    grey = cv2.cvtColor(cv2.cvtColor(_textured_photo(), cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    b_channel = lambda c: cv2.cvtColor(finish(grey, FinishParams(tone="sepia", colour=c))[0],
                                       cv2.COLOR_BGR2LAB)[:, :, 2].astype(float).mean()
    assert b_channel(-0.8) < b_channel(0.0) < b_channel(0.8)


def test_filter_previews_cover_every_filter():
    from src.revive.finish import FILTER_LABELS, filter_previews
    previews = filter_previews(_textured_photo())
    assert set(previews) == set(FILTER_LABELS)
    assert all(v.shape[1] == 220 for v in previews.values())


def test_webapp_finish_endpoint():
    pytest.importorskip("flask")
    from src.revive.webapp import create_app
    client = create_app().test_client()
    ok, buf = cv2.imencode(".png", _textured_photo())
    response = client.post("/api/finish", data={"image": (io.BytesIO(buf.tobytes()), "r.png"),
                                                "clarity": "0.5", "colour": "0.3", "tone": "sepia"},
                           content_type="multipart/form-data")
    assert response.status_code == 200
    assert response.get_json()["applied"]["filter"] == "sepia"
    previews = client.post("/api/filters", data={"image": (io.BytesIO(buf.tobytes()), "r.png")},
                           content_type="multipart/form-data")
    assert len(previews.get_json()["filters"]) == 3


# ---------------------------------------------------------------- condition grading
def _levels(report):
    return {c["key"]: c["level_index"] for c in report["categories"]}


def test_grading_clean_photo_is_good():
    from src.revive.grading import grade_damage
    report = grade_damage(_textured_photo())
    assert report["grade"] in ("good", "fair")
    assert len(report["categories"]) == 8


def test_grading_detects_fading_yellowing_and_losses():
    from src.revive.grading import grade_damage
    clean = _textured_photo()
    faded = (clean.astype(np.float32) * 0.45 + 120).astype(np.uint8)
    assert _levels(grade_damage(faded))["fading"] >= 2
    lab = cv2.cvtColor(clean, cv2.COLOR_BGR2LAB).astype(np.int16)
    lab[:, :, 2] += 28
    yellow = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
    assert _levels(grade_damage(yellow))["yellowing"] >= 2
    torn = clean.copy()
    torn[:, 380:] = 250
    report = grade_damage(torn)
    assert _levels(report)["losses"] == 3 and report["grade"] == "very poor"


def test_fold_check_rejects_object_edges():
    from src.revive.restoration.cracks import side_asymmetry
    img = np.full((200, 300), 90, np.uint8)
    crack = img.copy(); crack[:, 148:152] = 220                 # same background both sides
    edge = img.copy(); edge[:, 150:] = 200; edge[:, 147:151] = 240  # bright rim on a step edge
    seg = (150, 10, 150, 190)
    assert side_asymmetry(crack, seg) < 0.4 < side_asymmetry(edge, seg)


def test_webapp_returns_condition():
    pytest.importorskip("flask")
    from src.revive.webapp import create_app
    client = create_app().test_client()
    ok, buf = cv2.imencode(".png", _textured_photo())
    data = client.post("/api/restore", data={"image": (io.BytesIO(buf.tobytes()), "p.png")},
                       content_type="multipart/form-data").get_json()
    assert data["condition"]["grade"] in ("good", "fair", "poor", "very poor")


# ---------------------------------------------------------------- full repair
def test_exemplar_fill_completes_a_large_hole():
    from src.revive.restoration.exemplar import exemplar_fill
    clean = _textured_photo()
    hole = np.zeros(clean.shape[:2], np.uint8)
    hole[120:200, 300:360] = 255
    damaged = clean.copy()
    damaged[hole > 0] = 255
    filled = exemplar_fill(damaged, hole)
    assert (filled[hole > 0] >= 250).all(axis=-1).mean() < 0.01      # no white left
    assert psnr(clean, filled) > psnr(clean, damaged) + 5


def test_full_repair_fills_tears_and_cracks():
    from src.revive.restoration.exemplar import full_repair
    clean = _textured_photo()
    torn, _ = _add_fold(clean)
    torn[:, 440:] = 252                                             # a torn-off edge
    out, mask, info = full_repair(torn)
    assert info["method"] == "exemplar" and info["total"] > 0.05
    assert (out[:, 440:] >= 250).all(axis=-1).mean() < 0.05
    assert psnr(clean, out) > psnr(clean, torn)


def test_webapp_full_repair():
    pytest.importorskip("flask")
    from src.revive import ml
    from src.revive.webapp import create_app
    client = create_app().test_client()
    torn = _textured_photo(); torn[:, 440:] = 252
    ok, buf = cv2.imencode(".png", torn)
    response = client.post("/api/restore", data={"image": (io.BytesIO(buf.tobytes()), "p.png"),
                                                 "repair": "full"},
                           content_type="multipart/form-data")
    if ml.available().get("lama"):
        data = response.get_json()
        assert data["repair_used"] == "ai"
        assert data["decisions"]["scratches"]["detector"] == "full repair"
    else:
        # no silent fallback: full repair without models explains how to install them
        assert response.status_code == 409
        assert "download_models" in response.get_json()["error"]


def test_damage_levels_follow_damage_type():
    from src.revive.grading import damage_level
    base = dict(fading=0, yellowing=0, stains=0, cracks=0, folds=0, losses=0, blur=0, grain=0)
    assert damage_level(base)["level"] == 1
    assert damage_level({**base, "fading": 2})["level"] == 1                 # aging only
    assert damage_level({**base, "fading": 3})["level"] == 2                 # heavy aging
    assert damage_level({**base, "cracks": 1})["level"] == 2                 # surface cracks
    assert damage_level({**base, "cracks": 3})["level"] == 3                 # crack network
    assert damage_level({**base, "losses": 2})["level"] == 4                 # missing pieces
    assert damage_level({**base, "losses": 3})["level_name"] == "Severely damaged"


def test_dark_tear_is_found_but_not_dark_outlines():
    from src.revive.grading import dark_tears
    img = np.full((300, 400, 3), 150, np.uint8)
    torn = img.copy()
    cv2.polylines(torn, [np.array([(0, 150), (130, 140), (260, 160), (399, 150)], np.int32)], False, (8, 8, 8), 4)
    assert dark_tears(torn).mean() > 0.002
    outline = img.copy()
    outline[:, 200:] = 60                                              # darker object
    cv2.line(outline, (200, 0), (200, 299), (20, 20, 20), 3)          # its dark edge
    assert dark_tears(outline).mean() == 0


def test_network_growth_adds_branches_touching_a_crack():
    from src.revive.restoration.cracks import grow_crack_network
    img = _textured_photo()
    seed = np.zeros(img.shape[:2], np.uint8)
    cv2.line(img, (20, 180), (460, 180), (235, 235, 235), 3)       # main crack
    cv2.line(img, (240, 180), (300, 60), (235, 235, 235), 2)       # branch
    cv2.line(img, (40, 40), (120, 60), (235, 235, 235), 2)         # unconnected line
    cv2.line(seed, (20, 180), (460, 180), 255, 7)
    grown = grow_crack_network(img, seed)
    assert grown[120, 270] > 0                                     # branch picked up
    assert grown[50, 80] == 0                                      # isolated line left alone


def test_full_repair_keeps_a_wide_bright_region():
    from src.revive.restoration.exemplar import full_repair_mask
    img = np.full((400, 400, 3), 60, np.uint8)
    cv2.ellipse(img, (200, 200), (45, 60), 0, 0, 360, (200, 200, 200), -1)  # a lit face
    cv2.line(img, (0, 210), (399, 190), (240, 240, 240), 3)                  # crack through it
    mask, _ = full_repair_mask(img)
    face = np.zeros(img.shape[:2], bool)
    cv2.ellipse(face.view(np.uint8), (200, 200), (35, 50), 0, 0, 360, 1, -1)
    assert (mask[face] > 0).mean() < 0.3


# ---------------------------------------------------------------- AI models (skipped if absent)
def _models_or_skip(*names):
    from src.revive import ml
    have = ml.available()
    if not all(have.get(n) for n in names):
        pytest.skip("models not downloaded (python -m src.revive.download_models)")
    return ml


def test_lama_fill_completes_a_tear():
    ml = _models_or_skip("lama")
    clean = ml.to_gray3(_textured_photo())
    torn = clean.copy()
    hole = np.zeros(clean.shape[:2], np.uint8)
    hole[100:220, 300:380] = 255
    torn[hole > 0] = 250
    filled = ml.lama_fill(torn, hole)
    assert psnr(clean, filled) > psnr(clean, torn) + 5
    assert np.array_equal(filled[hole == 0][:1000], torn[hole == 0][:1000]) or \
        psnr(torn, filled, hole == 0) > 40          # outside the hole is kept


def test_ml_full_repair_is_black_and_white():
    ml = _models_or_skip("lama")
    cracked, _ = _add_fold(_textured_photo())
    out, mask, info = ml.ml_full_repair(cracked)
    assert np.array_equal(out[:, :, 0], out[:, :, 1]) and np.array_equal(out[:, :, 1], out[:, :, 2])
    assert info["method"].startswith("LaMa")


# ---------------------------------------------------------------- scene-aware masks
def test_scene_filter_keeps_long_cracks_and_drops_blobs():
    from src.revive import ml
    rng = np.random.default_rng(0)
    gray = np.clip(rng.normal(90, 6, (400, 400)), 0, 255).astype(np.uint8)
    cv2.line(gray, (20, 50), (380, 70), 235, 2)                      # a long white crack
    for _ in range(12):                                             # blotchy mottling
        x, y = rng.integers(40, 360, 2)
        cv2.circle(gray, (int(x), int(y + 120) % 380), 9, 150, -1)
    mask = np.zeros_like(gray)
    cv2.line(mask, (20, 50), (380, 70), 255, 9)
    blobs = ((gray == 150) * 255).astype(np.uint8)
    out, info = ml.scene_filter(mask | cv2.dilate(blobs, np.ones((5, 5), np.uint8)), gray, None, level=2)
    assert out[60, 200] > 0                                         # the crack is kept
    assert (out[120:, :] > 0).mean() < 0.01                         # blobs are not cracks


def test_bright_textured_objects_are_content_but_bare_paper_is_not():
    from src.revive import ml
    rng = np.random.default_rng(1)
    gray = np.full((400, 400), 70, np.uint8)
    flower = np.clip(rng.normal(200, 30, (22, 22)), 0, 255).astype(np.uint8)
    gray[100:122, 100:122] = flower                                  # textured bright object
    gray[250:272, 250:272] = 235                                     # flat bare paper (a loss)
    content = ml.bright_content(gray)
    assert content[111, 111]
    assert not content[261, 261]


def test_no_physical_damage_means_no_crack_filling():
    from src.revive.webapp import has_physical_damage
    assert not has_physical_damage({"categories": [{"key": "fading", "level_index": 2},
                                                   {"key": "cracks", "level_index": 0}]})
    assert has_physical_damage({"categories": [{"key": "cracks", "level_index": 1}]})


def test_progress_endpoint_reports_unknown_job_as_starting():
    pytest.importorskip("flask")
    from src.revive.webapp import create_app
    data = create_app().test_client().get("/api/progress/nojob").get_json()
    assert data["fraction"] == 0.0
