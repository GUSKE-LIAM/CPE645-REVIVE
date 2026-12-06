"""Adaptive-vs-uniform restoration experiment on synthetic pairs.

For each clean image:
  1. Prepare it (Stage 1) and corrupt it (Stage 2, optionally localized).
  2. Restore with the uniform baseline and with the adaptive engine.
  3. Score damaged / uniform / adaptive against the clean reference with
     MSE, PSNR, SSIM over the whole image, the damaged region, and the
     undamaged region (complement of the dilated ground-truth masks).

Usage:
    python -m src.revive.experiment --clean data/clean --localized
    python -m src.revive.experiment --clean data/clean/img.png --damage noise fading
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from .utils.image_io import load_image, save_image
from .preprocessing import prepare_image
from .utils.synthetic_damage import create_damaged_image
from .damage.detection import build_damage_maps
from .restoration import restore
from .evaluation.metrics import evaluate

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def region_masks(gt_masks, shape, margin=25):
    """Damaged = union of GT masks; undamaged = complement of the dilated union."""
    union = np.zeros(shape[:2], dtype=np.uint8)
    for m in gt_masks.values():
        union |= (m > 0).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin + 1, 2 * margin + 1))
    grown = cv2.dilate(union, kernel)
    return {"damaged": union.astype(bool), "undamaged": grown == 0}


def run_one(clean_bgr, damage_types, localized, seed):
    damaged, gt_masks = create_damaged_image(clean_bgr, damage_types, seed=seed,
                                             localized=localized)
    analysis = build_damage_maps(damaged)
    uniform = restore(damaged, analysis, mode="uniform")
    adaptive = restore(damaged, analysis, mode="adaptive")
    regions = region_masks(gt_masks, clean_bgr.shape)
    if not regions["undamaged"].any():
        regions.pop("undamaged")
    results = {
        "damaged": evaluate(clean_bgr, damaged, regions),
        "uniform": evaluate(clean_bgr, uniform["restored"], regions),
        "adaptive": evaluate(clean_bgr, adaptive["restored"], regions),
    }
    return results, {"damaged": damaged, "uniform": uniform, "adaptive": adaptive,
                     "gt_masks": gt_masks, "analysis": analysis}


def format_table(name, results):
    regions = list(results["damaged"].keys())
    lines = [f"\n{name}"]
    header = f"{'':10s}" + "".join(f"| {r:^26s}" for r in regions)
    lines += [header, f"{'':10s}" + "| PSNR    SSIM     MSE      " * len(regions)]
    for variant, res in results.items():
        row = f"{variant:10s}"
        for r in regions:
            m = res[r]
            row += f"| {m['psnr']:6.2f}  {m['ssim']:.4f}  {m['mse']:8.2f} "
        lines.append(row)
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="REVIVE adaptive vs uniform experiment")
    parser.add_argument("--clean", default="data/clean",
                        help="Clean image or directory of clean images.")
    parser.add_argument("--damage", nargs="+",
                        default=["noise", "blur", "fading", "scratches"],
                        choices=["noise", "blur", "fading", "scratches"])
    parser.add_argument("--localized", action="store_true",
                        help="Confine noise/blur/fading to random regions.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="outputs/experiment")
    parser.add_argument("--save-images", action="store_true")
    args = parser.parse_args()

    src = Path(args.clean)
    paths = sorted(p for p in src.iterdir() if p.suffix.lower() in IMAGE_EXTS) \
        if src.is_dir() else [src]
    if not paths:
        raise SystemExit(f"No images found in {src}")

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, path in enumerate(paths):
        clean = prepare_image(load_image(path))["bgr"]
        results, artefacts = run_one(clean, args.damage, args.localized, args.seed + i)
        print(format_table(path.name, results))
        for variant, res in results.items():
            for region, m in res.items():
                rows.append({"image": path.name, "variant": variant, "region": region, **m})
        if args.save_images:
            stem = out_dir / path.stem
            save_image(f"{stem}_clean.png", clean)
            save_image(f"{stem}_damaged.png", artefacts["damaged"])
            save_image(f"{stem}_uniform.png", artefacts["uniform"]["restored"])
            save_image(f"{stem}_adaptive.png", artefacts["adaptive"]["restored"])

    csv_path = out_dir / "metrics.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["image", "variant", "region", "mse", "psnr", "ssim"])
        writer.writeheader()
        writer.writerows(rows)

    # Mean over images
    print("\nMean over images:")
    for variant in ("damaged", "uniform", "adaptive"):
        for region in sorted({r["region"] for r in rows}):
            sel = [r for r in rows if r["variant"] == variant and r["region"] == region]
            if sel:
                print(f"  {variant:9s} {region:10s} PSNR {np.mean([r['psnr'] for r in sel]):6.2f}"
                      f"  SSIM {np.mean([r['ssim'] for r in sel]):.4f}")
    print(f"\nMetrics written to {csv_path.resolve()}")


if __name__ == "__main__":
    main()
