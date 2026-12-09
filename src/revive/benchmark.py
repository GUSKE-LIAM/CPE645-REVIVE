"""Benchmark: restoration accuracy against clean originals (synthetic damage).

Real damaged photos have no clean original, so accuracy is measured by
damaging clean black-and-white photos in known ways and comparing each
method's output with the clean original (PSNR, SSIM), separately for damaged
and undamaged pixels. Results are written to src/revive/web/benchmark.json and
shown on the web page.

    python -m src.revive.benchmark --clean data/clean
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from . import ml
from .evaluation.metrics import psnr, ssim
from .restoration import RestorationConfig, restore
from .restoration.exemplar import full_repair
from .utils.synthetic_damage import add_gaussian_noise

OUT = Path(__file__).resolve().parent / "web" / "benchmark.json"


def add_cracks(gray3, rng, count=40):
    """Branching bright crack network, like crazed emulsion."""
    out, truth = gray3.copy(), np.zeros(gray3.shape[:2], np.uint8)
    h, w = truth.shape
    for _ in range(count):
        x, y, a = rng.uniform(0, w), rng.uniform(0, h), rng.uniform(0, 2 * np.pi)
        pts = []
        for _ in range(int(rng.integers(15, 45))):
            a += rng.normal(0, 0.35)
            x += 5 * np.cos(a)
            y += 5 * np.sin(a)
            pts.append((int(x), int(y)))
        pts = np.array(pts, np.int32)
        width = int(rng.integers(1, 4))
        tone = int(rng.integers(215, 245))
        cv2.polylines(out, [pts], False, (tone, tone, tone), width)
        cv2.polylines(truth, [pts], False, 255, width)
    return out, truth


def add_tear(gray3, rng):
    """A torn-off piece at one edge: bare paper with a ragged boundary."""
    out, truth = gray3.copy(), np.zeros(gray3.shape[:2], np.uint8)
    h, w = truth.shape
    xs = np.linspace(0, h, 25)
    base = w * rng.uniform(0.82, 0.9)
    edge = base + np.cumsum(rng.normal(0, w * 0.01, xs.size))
    poly = np.array([(int(e), int(y)) for e, y in zip(edge, xs)] + [(w, h), (w, 0)], np.int32)
    cv2.fillPoly(truth, [poly], 255)
    out[truth > 0] = 250
    return out, truth


def damage(clean, scenario, seed):
    rng = np.random.default_rng(seed)
    img, truth = clean.copy(), np.zeros(clean.shape[:2], np.uint8)
    if scenario in ("cracks_tears", "mixed"):
        img, t = add_cracks(img, rng)
        truth |= t
    if scenario == "cracks_tears":
        img, t = add_tear(img, rng)
        truth |= t
    if scenario == "mixed":
        img = cv2.GaussianBlur(img, (0, 0), 1.2)
        img, _ = add_gaussian_noise(img, sigma=8, rng=rng)
        truth[:] = 255  # blur and noise affect every pixel
    return ml.to_gray3(img), truth


def score(clean, out, truth):
    # a repair legitimately touches a few pixels beside each crack
    damaged = cv2.dilate(truth, np.ones((11, 11), np.uint8)) > 0
    row = {"psnr": psnr(clean, out), "ssim": ssim(clean, out),
           "psnr_damaged": psnr(clean, out, damaged)}
    if (~damaged).any() and (~damaged).mean() > 0.02:
        row["psnr_undamaged"] = psnr(clean, out, ~damaged)
    return {k: float(min(v, 99.0)) for k, v in row.items()}


def methods():
    m = {
        "Damaged input": lambda d: d,
        "Uniform filtering": lambda d: restore(d, mode="uniform",
                                               config=RestorationConfig(deblur_method="unsharp"))["restored"],
        "REVIVE careful": lambda d: restore(d, config=RestorationConfig(crack_detector="fold"))["restored"],
        "REVIVE full (classical)": lambda d: full_repair(d)[0],
    }
    if ml.available().get("lama"):
        m["REVIVE full (AI models)"] = lambda d: ml.ml_full_repair(d)[0]
    return m


def run(clean_paths, max_side=640):
    scenarios = {"cracks_tears": "Cracks and a torn-off piece",
                 "mixed": "Cracks plus blur and grain"}
    table = {key: {} for key in scenarios}
    timing = {}
    started = time.time()
    for i, path in enumerate(clean_paths):
        if i:
            left = (time.time() - started) / i * (len(clean_paths) - i)
            print(f"photo {i + 1} of {len(clean_paths)}  (about {left / 60:.0f} min left)", flush=True)
        else:
            print(f"photo 1 of {len(clean_paths)}", flush=True)
        clean = cv2.imread(str(path))
        h, w = clean.shape[:2]
        s = min(1.0, max_side / max(h, w))
        clean = ml.to_gray3(cv2.resize(clean, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA))
        for key in scenarios:
            damaged, truth = damage(clean, key, seed=100 + i)
            for name, fn in methods().items():
                t = time.time()
                out = ml.to_gray3(fn(damaged))
                timing.setdefault(name, []).append(time.time() - t)
                table[key].setdefault(name, []).append(score(clean, out, truth))
    summary = {}
    for key, rows in table.items():
        summary[key] = {"label": scenarios[key], "methods": {}}
        for name, scores in rows.items():
            summary[key]["methods"][name] = {
                metric: round(float(np.mean([r[metric] for r in scores if metric in r])), 3)
                for metric in ("psnr", "ssim", "psnr_damaged", "psnr_undamaged")
                if any(metric in r for r in scores)}
    return {"images": [Path(p).name for p in clean_paths], "max_side": max_side,
            "seconds_per_image": {k: round(float(np.mean(v)), 1) for k, v in timing.items()},
            "results": summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean", required=True, help="Folder of clean photos")
    parser.add_argument("--max-side", type=int, default=640)
    parser.add_argument("--limit", type=int, default=0,
                        help="use this many photos, spread evenly through the folder (0 = all)")
    args = parser.parse_args()
    paths = sorted(p for p in Path(args.clean).iterdir()
                   if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"))
    if not paths:
        raise SystemExit(f"No images in {args.clean}")
    if 0 < args.limit < len(paths):
        paths = [paths[round(k * (len(paths) - 1) / (args.limit - 1))] for k in range(args.limit)] \
            if args.limit > 1 else paths[:1]
    result = run(paths, args.max_side)
    OUT.write_text(json.dumps(result, indent=2))
    for key, block in result["results"].items():
        print(f"\n{block['label']}")
        for name, row in block["methods"].items():
            print(f"  {name:26s} " + "  ".join(f"{k}={v:.3f}" for k, v in row.items()))
    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    main()
