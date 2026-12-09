"""Calibrate transparent Phase 4 restoration settings on synthetic pairs."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .damage.detection import build_damage_maps
from .evaluation.metrics import evaluate
from .preprocessing import prepare_image
from .restoration import RestorationConfig, restore
from .utils.image_io import load_image
from .utils.synthetic_damage import create_damaged_image
from .experiment import _paths, region_masks


def candidate_configs():
    """Small, interpretable grid; intentionally avoids black-box tuning."""
    for feather in (3.0, 6.0, 12.0):
        for sharpen in (0.6, 1.0, 1.2):
            yield (f"feather{feather:g}_sharp{sharpen:g}", RestorationConfig(
                feather_sigma=feather, sharpen_amount=sharpen,
                ramps={"noise": (0.18, 0.30), "blur": (0.75, 0.95),
                       "fading": (0.60, 0.85), "scratches": (0.01, 0.06)}))


def calibrate(source, output="outputs/calibration", localized=True, seed=42):
    paths = _paths(source)
    if not paths:
        raise ValueError(f"No images found in {source}")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, config in candidate_configs():
        totals = {(region, metric): []
                  for region in ("all", "damaged", "undamaged")
                  for metric in ("psnr", "ssim")}
        for index, path in enumerate(paths):
            clean = prepare_image(load_image(path))["bgr"]
            damaged, masks = create_damaged_image(
                clean, ["noise", "blur", "fading", "scratches"],
                seed=seed + index, localized=localized)
            regions = region_masks(masks, clean.shape)
            result = restore(damaged, build_damage_maps(damaged),
                             mode="adaptive", config=config)["restored"]
            scores = evaluate(clean, result, regions)
            for region, values in scores.items():
                for metric in ("psnr", "ssim"):
                    totals[(region, metric)].append(values[metric])
        row = {"config": name}
        for region in ("all", "damaged", "undamaged"):
            for metric in ("psnr", "ssim"):
                row[f"{region}_{metric}"] = float(
                    np.nanmean(totals[(region, metric)]))
        row["objective"] = (row["damaged_psnr"] + 20.0 * row["damaged_ssim"] +
                             0.25 * row["undamaged_psnr"])
        rows.append(row)
    rows.sort(key=lambda row: row["objective"], reverse=True)
    with (output / "results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)
    best = rows[0]
    (output / "best.json").write_text(json.dumps(best, indent=2))
    return output / "results.csv", best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean", default="data/clean")
    parser.add_argument("--output", default="outputs/calibration")
    parser.add_argument("--global", dest="localized", action="store_false")
    args = parser.parse_args()
    path, best = calibrate(args.clean, args.output, args.localized)
    print(json.dumps(best, indent=2))
    print(f"Calibration written to {path.resolve()}")


if __name__ == "__main__":
    main()
