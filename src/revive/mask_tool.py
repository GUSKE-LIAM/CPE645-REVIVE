"""Generate damage-mask proposals that must be reviewed before restoration."""
import argparse
from pathlib import Path

import cv2

from .restoration.masks import save_proposal
from .restoration.operators import broad_damage_mask


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Image or directory of images")
    parser.add_argument("--output", required=True, help="Directory for editable PNG masks")
    parser.add_argument("--threshold", type=float, default=55.0)
    args = parser.parse_args()
    source = Path(args.input)
    paths = [source] if source.is_file() else sorted(
        p for p in source.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    output = Path(args.output)
    for path in paths:
        image = cv2.imread(str(path))
        if image is None:
            continue
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        mask = broad_damage_mask(gray, threshold=args.threshold,
                                 include_irregular=True, dilate=1)
        save_proposal(output / f"{path.stem}_mask.png", mask)
        print(f"Saved proposal: {output / f'{path.stem}_mask.png'}")


if __name__ == "__main__":
    main()
