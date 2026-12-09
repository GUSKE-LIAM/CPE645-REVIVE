"""Check the damage levels on folders of photos.

    python -m src.revive.evaluate_levels --clean  path/to/clean_photos
    python -m src.revive.evaluate_levels --damaged path/to/damaged_photos
    python -m src.revive.evaluate_levels --labels levels.csv   (columns: file,level)

--clean    photos with little damage. They should grade Level 1 (Aged); any
           higher grade is a false alarm, so this gives the false-alarm rate.
--damaged  photos with heavy damage. Reports how many REVIVE grades Level 3 or 4.
--labels   your own level for each photo (1-4), e.g. the 11-photo folder.
           Reports exact agreement and agreement within one level.

Writes every grade to levels_report.csv in the current folder.
"""
import argparse
import csv
from collections import Counter
from pathlib import Path

import cv2

from .grading import grade_damage

EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".bmp"}


def grade_folder(folder):
    rows = []
    paths = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in EXTS)
    for i, path in enumerate(paths, 1):
        print(f"\rgrading {Path(folder).name}: {i} of {len(paths)}", end="", flush=True)
        image = cv2.imread(str(path))
        if image is None:
            continue
        rows.append({"file": path.name, "path": str(path), "level": grade_damage(image)["level"]})
    print()
    if not rows:
        raise SystemExit(f"No images in {folder}")
    return rows


def spread(rows):
    counts = Counter(r["level"] for r in rows)
    return "  ".join(f"L{k}: {counts.get(k, 0)}" for k in (1, 2, 3, 4))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--clean")
    parser.add_argument("--damaged")
    parser.add_argument("--labels", help="CSV with columns file,level; images are looked up next to it")
    args = parser.parse_args()
    if not (args.clean or args.damaged or args.labels):
        parser.error("give --clean, --damaged or --labels")
    report = []
    if args.clean:
        rows = grade_folder(args.clean)
        alarms = sum(r["level"] > 1 for r in rows)
        print(f"Clean photos ({len(rows)}): {spread(rows)}")
        print(f"  graded Level 1: {len(rows) - alarms}/{len(rows)}   false-alarm rate: {alarms / len(rows):.0%}")
        report += [{**r, "set": "clean"} for r in rows]
    if args.damaged:
        rows = grade_folder(args.damaged)
        heavy = sum(r["level"] >= 3 for r in rows)
        print(f"Damaged photos ({len(rows)}): {spread(rows)}")
        print(f"  graded Level 3 or 4: {heavy}/{len(rows)} ({heavy / len(rows):.0%})")
        report += [{**r, "set": "damaged"} for r in rows]
    if args.labels:
        base = Path(args.labels).parent
        with open(args.labels, newline="") as f:
            truth = {row["file"].strip(): int(row["level"]) for row in csv.DictReader(f)}
        rows = []
        for name, level in truth.items():
            image = cv2.imread(str(base / name))
            if image is None:
                print(f"  skipped {name}: not found next to the CSV")
                continue
            got = grade_damage(image)["level"]
            rows.append({"file": name, "path": str(base / name), "level": got, "label": level})
        exact = sum(r["level"] == r["label"] for r in rows)
        near = sum(abs(r["level"] - r["label"]) <= 1 for r in rows)
        print(f"Labelled photos ({len(rows)}): exact {exact}/{len(rows)}, within one level {near}/{len(rows)}")
        for r in rows:
            if r["level"] != r["label"]:
                print(f"  {r['file']}: you said L{r['label']}, REVIVE says L{r['level']}")
        report += [{**r, "set": "labelled"} for r in rows]
    with open("levels_report.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["set", "file", "level", "label", "path"], restval="")
        writer.writeheader()
        writer.writerows(report)
    print("Every grade is in levels_report.csv")


if __name__ == "__main__":
    main()
