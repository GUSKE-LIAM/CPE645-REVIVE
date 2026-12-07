# REVIVE — Phases 1–4

This starter package implements:
1. Image loading, validation, and preprocessing.
2. Synthetic degradation generation with ground-truth masks.
3. Hand-engineered, patch-level damage features, detection maps, and severity maps.
4. Damage-aware restoration with soft-mask blending and full-reference evaluation.

The data folders are intentionally placeholders. Add your own permitted photographs under `data/`.

## Setup

From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate        # macOS/Linux
# .venv\\Scripts\\activate     # Windows
pip install -r requirements.txt
```

Run the demo:

```bash
python -m src.revive.main --input data/original/test_photo.jpg
```

The demo writes diagnostic maps, restoration outputs, strength maps, a scratch
mask, and `decisions.json` to `outputs/`. Use `--no-restore` to run only phases
1–3 or `--mode uniform` to produce the whole-image baseline.

Run the adaptive-vs-uniform evaluation suite against one clean image or a
directory of clean images:

```bash
python -m src.revive.experiment --clean data/clean --localized --save-images
```

The experiment creates `outputs/experiment/metrics.csv` with MSE, PSNR, and
SSIM for the full image, damaged regions, and conservatively defined undamaged
regions. It compares the damaged input with both a uniform restoration
baseline and the adaptive restoration engine.

## Reviewed-mask restoration for real damage

Automatic detection is useful for proposing candidate regions, but it should not
decide which facial or clothing texture to rewrite. Generate editable proposals:

```bash
python -m src.revive.mask_tool --input data/real_damaged --output data/masks/real_damaged
```

Open each generated PNG in an image editor and paint actual damage white and
valid content black. Then run LaMa with the reviewed mask:

```bash
python -m src.revive.main \
  --input data/real_damaged/portrait_03.jpeg \
  --damage-mask data/masks/real_damaged/portrait_03_mask.png \
  --lama-model models/lama_fp16.onnx \
  --output outputs/portrait_03-reviewed
```

Pixels outside a reviewed mask are restored from the original image after the
pipeline finishes. Large missing regions over faces still require human review
because an inpainting model cannot know the original identity details.

## Important scope note

The project uses OpenCV and NumPy as low-level computational building blocks (convolution, morphology, image I/O, and array operations). The feature definitions, patch scoring, thresholding, synthetic degradation generation, and severity aggregation are implemented in this repository. The optional LaMa ONNX model is used only when explicitly supplied through `--lama-model`; it is not required for the synthetic evaluation suite.

The restoration thresholds and score mappings are heuristic starting points,
not validated universal thresholds. Calibrate them using your synthetic image
pairs and report their limitations.

## Data placeholders

- `data/original/`: photographs you want to analyze.
- `data/clean/`: clean source images used to generate synthetic pairs.
- `data/synthetic/`: optional saved synthetic damaged images.
- `data/real_damaged/`: real damaged photographs.

Do not commit private family photographs or large datasets without permission. The `.gitignore` excludes data contents by default.
