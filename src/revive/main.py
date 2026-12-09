"""Command-line demonstration of the complete REVIVE pipeline."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np

from .utils.image_io import load_image, save_image
from .preprocessing import prepare_image
from .damage.detection import build_damage_maps
from .damage.severity import calculate_severity, severity_labels
from .restoration import RestorationConfig, restore
from .restoration.masks import load_mask
from .grading import grade_damage


def main():
    parser = argparse.ArgumentParser(description="REVIVE damage analysis and restoration demo")
    parser.add_argument(
        "--input",
        default="data/original/test_photo.jpg",
        help="Path to an input photograph."
    )
    parser.add_argument("--output", default="outputs", help="Output directory.")
    parser.add_argument("--no-restore", action="store_true",
                        help="Run only preprocessing and damage analysis.")
    parser.add_argument("--mode", choices=["adaptive", "uniform"], default="adaptive")
    parser.add_argument("--contrast-mode", choices=["model", "stretch"], default="model")
    parser.add_argument("--aggressive-real-damage", action="store_true",
                        help="Enable multi-scale crack, tear, and peeling detection.")
    parser.add_argument("--lama-model", default=None,
                        help="Optional pretrained LaMa ONNX checkpoint for masked inpainting.")
    parser.add_argument("--lama-mask-threshold", type=float, default=55.0,
                        help="Residual threshold used for the LaMa damage mask.")
    parser.add_argument("--lama-allow-large-mask", action="store_true",
                        help="Allow broad irregular regions in the LaMa mask; review carefully.")
    parser.add_argument("--cracks", choices=["fold", "classic"], default="fold",
                        help="Crack detector: fold-aware (real scans) or classic thin-line.")
    parser.add_argument("--deblur", choices=["rl", "unsharp"], default="rl",
                        help="Deblurring: Richardson-Lucy deconvolution or unsharp masking.")
    parser.add_argument("--damage-mask", default=None,
                        help="Reviewed PNG mask; white is damage and black is protected content.")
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

    if not args.no_restore:
        damage_mask = (load_mask(args.damage_mask, bgr.shape[:2])
                       if args.damage_mask else None)
        result = restore(
            bgr, analysis, mode=args.mode,
            config=RestorationConfig(
                contrast_mode=args.contrast_mode,
                aggressive_real_damage=args.aggressive_real_damage,
                lama_model_path=args.lama_model,
                lama_mask_threshold=args.lama_mask_threshold,
                lama_allow_large_mask=args.lama_allow_large_mask,
                protect_outside_mask=damage_mask is not None,
                crack_detector=args.cracks,
                deblur_method=args.deblur),
            damage_mask=damage_mask)
        save_image(output_dir / f"restored_{args.mode}.png", result["restored"])
        save_image(output_dir / "comparison.png", np.hstack([bgr, result["restored"]]))
        save_image(output_dir / "scratch_pixel_mask.png", result["scratch_mask"])
        if damage_mask is not None:
            save_image(output_dir / "reviewed_damage_mask.png", damage_mask)
        for name, alpha in result["strengths"].items():
            save_image(output_dir / f"strength_{name}.png",
                       np.clip(alpha * 255, 0, 255).astype(np.uint8))
        with (output_dir / "decisions.json").open("w") as stream:
            json.dump(result["decisions"], stream, indent=2)

    condition = grade_damage(bgr)
    with (output_dir / "condition.json").open("w") as stream:
        json.dump(condition, stream, indent=2)

    print(f"Analyzed image: {args.input}")
    print(f"Condition: {condition['grade']}. {condition['summary']}")
    for item in condition["categories"]:
        print(f"  {item['name']:30s} {item['level']:9s} {item['measure']}")
    print(f"Patch count: {len(analysis['features'])}")
    print(f"Results saved to: {output_dir.resolve()}")
    print("Note: thresholds and score mappings are initial heuristics; validate them.")


if __name__ == "__main__":
    main()
