"""Command-line demonstration of the REVIVE pipeline (phases 1–4)."""
import argparse
import json
from pathlib import Path
import numpy as np

from .utils.image_io import load_image, save_image
from .preprocessing import prepare_image
from .damage.detection import build_damage_maps
from .damage.severity import calculate_severity, severity_labels
from .restoration import RestorationConfig, restore


def main():
    parser = argparse.ArgumentParser(description="REVIVE damage analysis and restoration demo")
    parser.add_argument(
        "--input",
        default="data/original/REPLACE_WITH_IMAGE.jpg",
        help="Path to an input photograph."
    )
    parser.add_argument("--output", default="outputs", help="Output directory.")
    parser.add_argument("--no-restore", action="store_true",
                        help="Only run damage analysis (phases 1–3).")
    parser.add_argument("--mode", choices=["adaptive", "uniform"], default="adaptive",
                        help="Damage-aware soft-blended restoration, or uniform baseline.")
    parser.add_argument("--contrast-mode", choices=["model", "stretch"], default="model",
                        help="'model' inverts the fading model only if blacks are lifted; "
                             "'stretch' always expands to full range (perceptual).")
    parser.add_argument("--scratch-polarity", choices=["both", "bright", "dark"], default="both",
                        help="'bright' suits emulsion cracks that expose white paper.")
    parser.add_argument("--scratch-median", type=int, default=11,
                        help="Median window for scratch background; raise for wide creases.")
    args = parser.parse_args()

    image = load_image(args.input)
    prepared = prepare_image(image)
    bgr = prepared["bgr"]

    analysis = build_damage_maps(bgr)
    severity = calculate_severity(analysis["score_maps"])
    labels = severity_labels(severity)

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    save_image(output_dir / "input_prepared.png", bgr)
    save_image(output_dir / "overall_severity.png",
               np.clip(severity * 255, 0, 255).astype(np.uint8))
    save_image(output_dir / "severity_labels.png", labels * 127)

    for name, score_map in analysis["score_maps"].items():
        save_image(output_dir / f"{name}_score.png",
                   np.clip(score_map * 255, 0, 255).astype(np.uint8))
        save_image(output_dir / f"{name}_mask.png",
                   analysis["detection_masks"][name])

    print(f"Analyzed image: {args.input}")
    print(f"Patch count: {len(analysis['features'])}")

    if not args.no_restore:
        config = RestorationConfig(contrast_mode=args.contrast_mode,
                                   scratch_polarity=args.scratch_polarity,
                                   scratch_median_size=args.scratch_median)
        result = restore(bgr, analysis, mode=args.mode, config=config)
        save_image(output_dir / f"restored_{args.mode}.png", result["restored"])
        save_image(output_dir / "comparison.png", np.hstack([bgr, result["restored"]]))
        save_image(output_dir / "scratch_pixel_mask.png", result["scratch_mask"])
        for name, alpha in result["strengths"].items():
            save_image(output_dir / f"strength_{name}.png",
                       np.clip(alpha * 255, 0, 255).astype(np.uint8))
        with open(output_dir / "decisions.json", "w") as f:
            json.dump(result["decisions"], f, indent=2)

        print(f"Restoration mode: {args.mode}")
        for name, d in result["decisions"].items():
            status = "applied" if d["applied"] else f"skipped ({d['reason']})"
            print(f"  {name:9s} {status:45s} coverage={d['coverage']:.3f}")

    print(f"Results saved to: {output_dir.resolve()}")
    print("Note: thresholds and score mappings are initial heuristics; validate them.")


if __name__ == "__main__":
    main()
