"""Run adaptive-vs-uniform restoration experiments on synthetic image pairs."""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from .damage.detection import build_damage_maps
from .evaluation.metrics import evaluate
from .preprocessing import prepare_image
from .restoration import restore
from .utils.image_io import load_image, save_image
from .utils.synthetic_damage import create_damaged_image

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


def region_masks(gt_masks, shape, margin=25):
    """Return damaged and conservatively undamaged regions."""
    union = np.zeros(shape[:2], dtype=np.uint8)
    for mask in gt_masks.values():
        union |= (mask > 0).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin + 1, 2 * margin + 1))
    return {"damaged": union.astype(bool),
            "undamaged": cv2.dilate(union, kernel) == 0}


def run_one(clean_bgr, damage_types, localized=False, seed=42):
    damaged, gt_masks = create_damaged_image(
        clean_bgr, damage_types, seed=seed, localized=localized)
    analysis = build_damage_maps(damaged)
    regions = region_masks(gt_masks, clean_bgr.shape)
    if not regions["undamaged"].any():
        regions.pop("undamaged")
    outputs = {"damaged": damaged,
               "uniform": restore(damaged, analysis, mode="uniform"),
               "adaptive": restore(damaged, analysis, mode="adaptive")}
    results = {"damaged": evaluate(clean_bgr, damaged, regions),
               "uniform": evaluate(clean_bgr, outputs["uniform"]["restored"], regions),
               "adaptive": evaluate(clean_bgr, outputs["adaptive"]["restored"], regions)}
    return results, {"damaged": damaged, "uniform": outputs["uniform"],
                     "adaptive": outputs["adaptive"], "gt_masks": gt_masks}


def _paths(source):
    source = Path(source)
    if source.is_file():
        return [source]
    return sorted(p for p in source.iterdir() if p.suffix.lower() in IMAGE_EXTS)


def run_experiment(source, damage_types=None, localized=False, seed=42,
                   output="outputs/experiment", save_images=False):
    paths = _paths(source)
    if not paths:
        raise ValueError(f"No images found in {source}")
    damage_types = damage_types or ["noise", "blur", "fading", "scratches"]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, path in enumerate(paths):
        clean = prepare_image(load_image(path))["bgr"]
        results, artefacts = run_one(clean, damage_types, localized, seed + index)
        for variant, regions in results.items():
            for region, values in regions.items():
                rows.append({"image": path.name, "variant": variant,
                             "region": region, **values})
        if save_images:
            stem = output / path.stem
            save_image(f"{stem}_clean.png", clean)
            save_image(f"{stem}_damaged.png", artefacts["damaged"])
            save_image(f"{stem}_uniform.png", artefacts["uniform"]["restored"])
            save_image(f"{stem}_adaptive.png", artefacts["adaptive"]["restored"])
    csv_path = output / "metrics.csv"
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["image", "variant", "region",
                                                    "mse", "psnr", "ssim"])
        writer.writeheader()
        writer.writerows(rows)
    return csv_path, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean", default="data/clean")
    parser.add_argument("--damage", nargs="+", default=["noise", "blur", "fading", "scratches"],
                        choices=["noise", "blur", "fading", "scratches"])
    parser.add_argument("--localized", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="outputs/experiment")
    parser.add_argument("--save-images", action="store_true")
    args = parser.parse_args()
    csv_path, rows = run_experiment(args.clean, args.damage, args.localized,
                                     args.seed, args.output, args.save_images)
    for variant in ("damaged", "uniform", "adaptive"):
        selected = [r for r in rows if r["variant"] == variant and r["region"] == "all"]
        if selected:
            print(f"{variant:9s} PSNR={np.mean([r['psnr'] for r in selected]):.2f} "
                  f"SSIM={np.mean([r['ssim'] for r in selected]):.4f}")
    print(f"Metrics written to {csv_path.resolve()}")


if __name__ == "__main__":
    main()
