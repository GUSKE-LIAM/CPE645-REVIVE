"""Local web app for REVIVE: landing page, upload, restoration, and mask editing.

Run from the repository root:

    python -m src.revive.webapp

then open http://127.0.0.1:8645 (it opens automatically).
"""
import argparse
import base64
import threading
import webbrowser
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, request, send_from_directory

from .damage.detection import build_damage_maps
from .damage.severity import calculate_severity
from .grading import grade_damage
from .finish import FILTER_LABELS, FinishParams, chroma_of, filter_previews, finish
from .preprocessing import prepare_image
from .restoration import RestorationConfig, restore
from .restoration.exemplar import fill_large_and_small, full_repair
from . import ml
from .restoration.deblur import estimate_blur_sigma
from .restoration.operators import estimate_noise_sigma

ROOT = Path(__file__).resolve().parent
WEB_DIR = ROOT / "web"
REPO = ROOT.parent.parent
SAMPLE = REPO / "data" / "original" / "test_photo.jpg"
MAX_UPLOAD_MB = 25
OPERATIONS = ("scratches", "noise", "fading", "blur")

# Progress of running restorations, by job id sent from the page.
PROGRESS = {}
_PROGRESS_LOCK = threading.Lock()


def report(job, fraction, label):
    if job:
        with _PROGRESS_LOCK:
            PROGRESS[job] = {"fraction": round(float(fraction), 3), "label": label}


def has_physical_damage(condition):
    """True when grading found cracks, folds, tears or missing pieces."""
    cats = {c["key"]: c["level_index"] for c in condition.get("categories", [])}
    return any(cats.get(k, 0) >= 1 for k in ("cracks", "folds", "losses"))


LEVEL4_NOTE = ("Severe damage is a known limit of REVIVE: large tears and missing pieces through "
               "the subject are filled with plausible detail that the model invents, so check "
               "the result closely. Levels 1 to 3 are where REVIVE is most reliable.")

# Map colours: mat board -> selenium plum -> slate ink.
_STOPS = np.array([[225, 231, 228], [89, 60, 107], [39, 38, 30]], np.float32)  # BGR


def _lut():
    t = np.linspace(0, 1, 256)[:, None]
    low = _STOPS[0] + (_STOPS[1] - _STOPS[0]) * np.clip(t * 2, 0, 1)
    high = _STOPS[1] + (_STOPS[2] - _STOPS[1]) * np.clip(t * 2 - 1, 0, 1)
    return np.where(t < 0.5, low, high).astype(np.uint8)


LUT = _lut()


def _png(image):
    ok, buf = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("Could not encode image")
    return "data:image/png;base64," + base64.b64encode(buf).decode("ascii")


def _jpg(image, quality=92):
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode("ascii")


def _colour(score):
    idx = np.clip(score * 255, 0, 255).astype(np.uint8)
    return LUT[idx]


def _decode(file_storage, flags=cv2.IMREAD_COLOR):
    data = np.frombuffer(file_storage.read(), np.uint8)
    image = cv2.imdecode(data, flags)
    if image is None:
        raise ValueError("That file isn't an image REVIVE can read. Use JPG, PNG, TIFF, or WebP.")
    return image


def find_lama_model():
    """Use a LaMa ONNX model automatically if one is in models/ and onnxruntime is installed."""
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        return None
    for path in sorted((REPO / "models").glob("*.onnx")):
        if "lama" in path.name.lower():
            return str(path)
    return None


class ModelsMissing(Exception):
    pass


def run_pipeline(bgr, options, mask=None):
    """Run analysis + restoration and return JSON-ready results.

    options["repair"]: "auto" (the damage level decides), "careful" (classical
    only), or "full" (AI models at the strongest setting).
    """
    original = bgr
    fill_record = None
    job = options.get("job")
    report(job, 0.03, "Grading the damage")
    condition = grade_damage(options.get("scan", bgr))
    if condition["level"] >= 4:
        condition["limitation"] = LEVEL4_NOTE
    repair = options.get("repair", "auto")
    have_models = bool(ml.available().get("lama"))
    skip_reason = None
    if repair == "auto":
        use_ai, level = condition["level"] >= 2, condition["level"]
        if mask is None and not has_physical_damage(condition):
            # Level 1, or Level 2 only because of aging or grain: there is no
            # crack or tear to fill, so neither the AI nor crack filling runs
            use_ai, skip_reason = False, "no_physical"
            options = {**options, "scratches": False}
    elif repair == "full":
        use_ai, level = True, 4
    else:
        use_ai, level = False, condition["level"]
    if use_ai and not have_models:
        if repair == "full":
            raise ModelsMissing()
        use_ai = False
        options = {**options, "models_note": True}
    people = None
    if use_ai:
        bgr, fill_mask, info = ml.ml_full_repair(
            original, extra_mask=mask, level=level,
            progress=lambda f, label: report(job, f, label))
        people = info.pop("people_map", None)
        face_area = np.zeros(fill_mask.shape, np.uint8)
        for x, y, w, h in info.get("face_boxes", []):
            face_area[max(0, int(y)):int(y + h), max(0, int(x)):int(x + w)] = 255
        fill_record = {"applied": True, "detector": "full repair", "method": info["method"],
                       "coverage": info["total"], "mean_strength": info["total"],
                       "faces": info["faces"], "verify_refill": info.get("verify_refill", 0.0),
                       "level": info["level"], "policy": info["policy"],
                       "scene": info.get("scene")}
        if info["total"] == 0 and info["faces"] == 0:
            fill_record = {**fill_record, "applied": False, "reason": "scene_none"}
        options = {**options, "scratches": False}
        mask = None
    analysis = build_damage_maps(bgr)
    severity = calculate_severity(analysis["score_maps"])
    operations = tuple(op for op in OPERATIONS if options.get(op, True))
    cracks = options.get("cracks", "fold")
    config = RestorationConfig(
        crack_detector="classic" if cracks == "classic" else "fold",
        deblur_method=options.get("deblur", "rl"),
        protect_outside_mask=False,
        snap_reviewed_mask=bool(options.get("snap", True)),
    )
    report(job, 0.85, "Reducing grain and restoring contrast")
    if operations:
        result = restore(bgr, analysis, mode=options.get("mode", "adaptive"),
                         config=config, operations=operations, damage_mask=mask)
    else:
        result = {"restored": bgr.copy(), "scratch_mask": np.zeros(bgr.shape[:2], np.uint8),
                  "decisions": {}}
    if fill_record is not None:
        result["decisions"] = {"scratches": fill_record, **result["decisions"]}
        result["scratch_mask"] = fill_mask
        result["repaired_area"] = fill_mask | face_area if "face_area" in locals() else fill_mask
        analysis = build_damage_maps(original)
        severity = calculate_severity(analysis["score_maps"])
        bgr = original
    elif skip_reason:
        result["decisions"] = {"scratches": {"applied": False, "reason": skip_reason},
                               **{k: v for k, v in result["decisions"].items() if k != "scratches"}}
    # keep fabric and pattern texture on people, outside what was repaired
    if people is None and have_models and options.get("texture", True):
        people = ml.people_mask(original)
    if people is not None:
        keep_out = result.get("repaired_area", result["scratch_mask"])
        result["restored"] = ml.restore_texture(original, result["restored"], people, keep_out)
        result["texture"] = {"applied": True, "people": float(np.mean(people > 0.5))}
    report(job, 0.95, "Preparing the comparison")
    maps = {name: _png(_colour(score)) for name, score in analysis["score_maps"].items()}
    maps["overall"] = _png(_colour(severity))
    changed = np.abs(result["restored"].astype(np.int16) - bgr.astype(np.int16)).max(axis=2)
    return {
        "width": int(bgr.shape[1]),
        "height": int(bgr.shape[0]),
        "before": _jpg(bgr),
        "after": _png(result["restored"]),
        "mask": _png(result["scratch_mask"]),
        "mask_view": _png(_colour(result["scratch_mask"].astype(np.float32) / 255.0 * 0.55)),
        "changed": _png(_colour(np.clip(changed / 40.0, 0, 1))),
        "changed_fraction": float(np.mean(changed > 6)),
        "maps": maps,
        "decisions": _clean(result["decisions"]),
        "condition": _clean(condition),
        "repair_used": "ai" if fill_record is not None else "careful",
        "texture": result.get("texture", {"applied": False}),
        "models_note": bool(options.get("models_note")),
        "metrics": _clean(measure(bgr, result["restored"],
                                  result.get("repaired_area", result["scratch_mask"]))),
        "models": ml.available(),
    }


def measure(before, after, repaired):
    """No-reference before/after measurements for a real photo (no clean original exists)."""
    from .restoration.cracks import CrackParams, detect_cracks
    from .grading import loss_mask

    inside = cv2.dilate((repaired > 0).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    damage_free = ~(inside | loss_mask(before))
    if damage_free.mean() < 0.05:
        damage_free = np.ones_like(inside)

    def stats(img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        # detail and tonal range are measured on undamaged areas only, so
        # removing harsh crack and tear edges doesn't read as lost detail
        lo, hi = np.percentile(gray[damage_free], [0.5, 99.5])
        lap = cv2.Laplacian(gray, cv2.CV_64F)
        return {
            "cracks": float(np.mean(detect_cracks(img, CrackParams(paper_gate=False)) > 0)),
            "missing": float(np.mean(loss_mask(img))),
            "blur": float(estimate_blur_sigma(gray)),
            "sharpness": float(lap[damage_free].var()),
            "noise": float(estimate_noise_sigma(gray)),
            "range": float(hi - lo),
        }
    b, a = stats(before), stats(after)
    changed = np.abs(after.astype(np.int16) - before.astype(np.int16)).max(axis=2) > 6
    outside = ~inside
    return {
        "before": b, "after": a,
        "changed": float(changed.mean()),
        "changed_outside_repairs": float(changed[outside].mean()) if outside.any() else 0.0,
        "repaired_area": float(inside.mean()),
    }


def _clean(obj):
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


@lru_cache(maxsize=1)
def sample_result():
    bgr = ml.to_gray3(prepare_image(cv2.imread(str(SAMPLE)))["bgr"])
    result = run_pipeline(bgr, {})
    restored = cv2.imdecode(np.frombuffer(base64.b64decode(result["after"].split(",", 1)[1]),
                                          np.uint8), cv2.IMREAD_COLOR)
    result["finished"] = _png(finish(restored)[0])
    return result


def create_app():
    app = Flask(__name__, static_folder=None)
    app.json.sort_keys = False  # keep decisions in pipeline order
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024

    @app.get("/")
    def index():
        return send_from_directory(WEB_DIR, "index.html")

    @app.get("/assets/<path:name>")
    def assets(name):
        return send_from_directory(WEB_DIR, name)

    @app.get("/api/sample")
    def sample():
        if not SAMPLE.exists():
            return jsonify(error="Sample photo not found in data/original/."), 404
        return jsonify(sample_result())

    @app.post("/api/restore")
    def restore_endpoint():
        upload = request.files.get("image")
        if upload is None or not upload.filename:
            return jsonify(error="Choose a photo to restore."), 400
        try:
            scan = prepare_image(_decode(upload))["bgr"]
            bgr = ml.to_gray3(scan)
            options = {
                "scan": scan,
                "mode": request.form.get("mode", "adaptive"),
                "cracks": request.form.get("cracks", "fold"),
                "deblur": request.form.get("deblur", "rl"),
                "snap": request.form.get("snap", "on") == "on",
                "repair": request.form.get("repair", "auto"),
                "job": request.form.get("job", "")[:64],
            }
            for op in OPERATIONS:
                options[op] = request.form.get(op, "on") == "on"
            mask = None
            if "mask" in request.files:
                raw = _decode(request.files["mask"], cv2.IMREAD_GRAYSCALE)
                if raw.shape != bgr.shape[:2]:
                    raw = cv2.resize(raw, (bgr.shape[1], bgr.shape[0]),
                                     interpolation=cv2.INTER_NEAREST)
                mask = (raw > 127).astype(np.uint8) * 255
                if options["repair"] == "careful":
                    options["scratches"] = True
            try:
                return jsonify(run_pipeline(bgr, options, mask))
            finally:
                with _PROGRESS_LOCK:
                    PROGRESS.pop(options["job"], None)
        except ValueError as exc:
            return jsonify(error=str(exc)), 400
        except ModelsMissing:
            return jsonify(error="Full repair needs the AI models, which aren't installed. "
                                 "In the terminal, stop REVIVE and run: "
                                 "python -m src.revive.download_models  (about 1.1 GB), "
                                 "then start REVIVE again."), 409

    @app.get("/api/progress/<job>")
    def progress(job):
        with _PROGRESS_LOCK:
            return jsonify(PROGRESS.get(job[:64], {"fraction": 0.0, "label": "Starting"}))

    @app.get("/api/status")
    def status():
        return jsonify(models=ml.available(), diagnosis=ml.diagnose())

    @app.post("/api/finish")
    def finish_endpoint():
        upload = request.files.get("image")
        if upload is None:
            return jsonify(error="No restored image to finish. Restore a photo first."), 400
        try:
            bgr = _decode(upload)
            params = FinishParams(
                auto_tone=request.form.get("auto_tone", "on") == "on",
                clarity=float(request.form.get("clarity", 0.35)),
                colour=float(request.form.get("colour", 0.0)),
                tone=request.form.get("tone", "neutral"),
            )
            out, applied = finish(bgr, params)
            return jsonify(image=_png(out), applied=_clean(applied),
                           has_colour=chroma_of(bgr) >= 4.0)
        except ValueError as exc:
            return jsonify(error=str(exc)), 400

    @app.post("/api/filters")
    def filters_endpoint():
        upload = request.files.get("image")
        if upload is None:
            return jsonify(error="No restored image to preview. Restore a photo first."), 400
        try:
            bgr = _decode(upload)
            params = FinishParams(auto_tone=request.form.get("auto_tone", "on") == "on",
                                  clarity=float(request.form.get("clarity", 0.35)))
            previews = filter_previews(bgr, params)
            return jsonify(filters=[{"name": k, "label": FILTER_LABELS[k], "image": _jpg(v, 85)}
                                    for k, v in previews.items()])
        except ValueError as exc:
            return jsonify(error=str(exc)), 400

    @app.get("/api/benchmark")
    def benchmark():
        path = WEB_DIR / "benchmark.json"
        if not path.exists():
            return jsonify(error="No benchmark yet. Run: python -m src.revive.benchmark"), 404
        return send_from_directory(WEB_DIR, "benchmark.json")

    @app.errorhandler(413)
    def too_large(_):
        return jsonify(error=f"That file is larger than {MAX_UPLOAD_MB} MB. Use a smaller scan."), 413

    return app


def main():
    parser = argparse.ArgumentParser(description="REVIVE web app")
    parser.add_argument("--port", type=int, default=8645)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    url = f"http://127.0.0.1:{args.port}"
    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    print(f"REVIVE is running at {url}  (press Ctrl+C to stop)")
    create_app().run(host="127.0.0.1", port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
