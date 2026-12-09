# REVIVE: damage-aware restoration of old black-and-white photographs

## Quick start: the web app

```bash
pip install -r requirements.txt
python -m src.revive.download_models   # once, about 1.1 GB, checksum-verified
python -m src.revive.webapp
```

REVIVE is scoped to **black-and-white photographs**: uploads are converted to
greyscale, and finishing offers three filters (Black and white, Sepia, High
contrast). Without the AI models, Auto and Careful repair use classical
methods and the app shows a banner saying so; Full repair stops with install
instructions.

## Damage levels

Every photo gets one of four levels, from aging to losses:

| Level | Name | Typical damage | Auto repair |
|---|---|---|---|
| 1 | Aged | fading, yellowing, grain, a few spots | classical only, no AI |
| 2 | Worn | scratches, fine cracks, a crease, stains, heavy aging; nothing missing | AI fill of confirmed cracks and tears; faces only where a crack crosses them (CodeFormer fidelity 0.8) |
| 3 | Damaged | crack networks, folds through the subject, peeling emulsion, small edge losses | generous AI mask, faces at fidelity 0.7 |
| 4 | Severely damaged | tears or missing pieces through the subject | generous AI mask including dark tears, faces at fidelity 0.6 |

The level comes from the condition categories (`grading.damage_level`):
long, connected cracks weighted by fold evidence, losses inside the central 80%
(a white print border is not damage), dark tears that show the backing (at
least 85 grey levels darker than their surroundings), and a 10% margin that
ignores card mounts. On an 11-photo test folder labelled by eye, the automatic
level matched 10 of 11 and all were within one level. On the 146 clean
candidates of the Kaggle vintage set, however, only 41 graded Level 1 (a 72%
false-alarm rate): small, low-resolution scans with dust and print borders are
graded too harshly. This is a known limitation to fix before reporting
Kaggle numbers. The app's **Auto** mode
(default) uses the level to choose how strongly to repair, so lightly aged
photos are never rebuilt by AI. Full repair without the models stops with
install instructions instead of falling back silently.

**Known limitation: Level 4.** Large tears and missing pieces through the
subject are filled with detail the model invents; results there need checking
and the app says so. REVIVE is tuned and evaluated for Levels 1 to 3.

To test the levels on folders of photos (for example the Kaggle *Vintage Photo
Restoration Clean and Damaged* set, MIT licence):

```bash
python -m src.revive.evaluate_levels --clean   data/kaggle/01_Clean_Candidates_GT   # false-alarm rate
python -m src.revive.evaluate_levels --damaged data/kaggle/02_Damaged_Testing_Set # share graded 3-4
python -m src.revive.evaluate_levels --labels  data/folder/levels.csv        # columns file,level
```

## What is different about REVIVE (novelty)

Commercial and research restorers (e.g. Wan et al., "Bringing Old Photos
Back to Life", CVPR 2020) run networks over the whole photo. REVIVE is a
**damage-gated hybrid**:

1. **Interpretable damage analysis decides where models may act.** Fold-aware
   crack detection (fold-line prior, paper check, two-sided check), peeled
   emulsion and tear detection build a mask; LaMa only fills inside it and
   CodeFormer only touches detected faces. Everything else is the original
   scan, which is measured ("changed outside repairs").
2. **Face-aware masking.** Thin cracks inside faces are left to the face
   model (a learned face prior) instead of being inpainted, which would
   smear eyes and mouths.
3. **Verify-then-refill.** After filling, REVIVE re-detects bright leftovers
   inside repaired areas and long bright tear-edge bands anywhere (faces and
   necks excluded) and refills them. Deblurring is rejected if it inflates noise.
4. **Damage-level-driven strength.** The grade decides the repair policy:
   no AI for aged photos, crack-only filling for worn ones, generous filling
   only for damaged and severely damaged ones. A photo with no cracks, folds,
   tears or losses (graded only for fading, yellowing or grain) never reaches
   the AI or crack filling, whatever its level.
5. **Scene-aware masks (`ml.scene_filter`).** U^2-Net finds people. A mark must
   be long and thin to count as a crack (medium-length marks must also be
   fairly straight, so foliage highlights don't count); on people it must be
   part of a large crack network or a long, clearly bright line, so fabric
   folds and prints stay. Bright, compact, textured objects (flowers, white
   shirts, collars; `ml.bright_content`) are never filled; where a crack
   crosses one, only the thin crack line is. Bright edges along a person's
   outline and flat print borders are ignored. After grain reduction,
   `ml.restore_texture` puts the original fine detail back (70% on people,
   40% on the background), and grain reduction itself keeps 35% of the
   original grain, so tintypes and prints don't turn plastic.
6. **Transparency.** Condition grade before repair, per-change explanations,
   before/after measurements, an editable repair mask, and a benchmark.

## AI models (full repair)

| Model | Job | Licence |
|---|---|---|
| LaMa (Suvorov et al., WACV 2022), ONNX | fill cracks, tears, missing pieces in overlapping 512 px tiles | Apache-2.0 |
| CodeFormer (Zhou et al., NeurIPS 2022), ONNX; GFPGAN v1.4 fallback | rebuild aligned faces (fidelity 0.8 / 0.7 / 0.6 for Levels 2 / 3 / 4) | S-Lab 1.0 (non-commercial) / Apache-2.0 |
| YuNet (OpenCV Zoo) | face detection and five landmarks | MIT |
| U^2-Net human segmentation | people vs background map (available in `ml.people_mask`) | Apache-2.0 |

All run on CPU with ONNX Runtime; no training. A full repair takes about
1–2 minutes on a laptop CPU.

If the app says the models aren't installed, run
`python -m src.revive.download_models --check`. It prints the Python that is
running, whether onnxruntime imports, and which model files are missing. The
banner in the app shows the same reason. On a Mac with Python from python.org,
downloads can fail with an SSL certificate error; `pip install certifi` fixes it
(it is in `requirements.txt`).

## Metrics

On each photo the app reports, before and after: crack coverage, missing
area, estimated blur, fine detail (Laplacian variance) and tonal range on
undamaged areas, grain, and the share of pixels changed outside repairs and
faces. `python -m src.revive.benchmark --clean data/clean` damages clean
greyscale photos with branching cracks, a torn-off piece, blur and grain, and
reports PSNR/SSIM overall, on damaged pixels, and on pixels more than 5 px
from damage. On 8 clean images (up to 640 px):

| Scenario | Method | PSNR | SSIM |
|---|---|---|---|
| Cracks + torn piece | Damaged input | 12.7 | 0.736 |
| | REVIVE full (classical) | **20.2** | 0.720 |
| | REVIVE full (AI models) | 19.0 | 0.735 |
| Cracks + blur + grain | Damaged input | 19.3 | 0.570 |
| | REVIVE full (classical) | 22.6 | 0.595 |
| | REVIVE full (AI models) | **23.5** | **0.614** |

SSIM is dominated by the undamaged pixels, so on the tear scenario both fills
stay close to the input's SSIM while PSNR rises by 6 to 7 dB.

PSNR favours smooth averages over realistic but non-identical texture, which
is why the classical fill scores higher PSNR on large tears while the models
score higher SSIM. Careful mode's undamaged-area PSNR is pulled down mainly by
the clock image's fading false alarm (no true blacks).

Your browser opens http://127.0.0.1:8645. Upload a scanned photo, compare
before and after, read what was repaired and why, and use **Edit repair mask**
to mark cracks REVIVE missed (or unmark false ones) before repairing again.
Everything runs locally; photos are not uploaded anywhere.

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

## Fold-aware crack repair and blur-estimated deblurring

- `restoration/cracks.py` detects real fold cracks. It combines a multi-scale
  Hessian ridge measure, a fold-line prior (Hough segments extended along
  their direction and accepted only if brighter on the line than beside it),
  and context guards (faces get fold-corridor pixels only; isolated
  detections are accepted only on flat backgrounds). Selected with
  `RestorationConfig(crack_detector="fold")` or `--cracks fold` (the CLI and
  web app default). The synthetic experiments keep the classic detector.
- `restoration/deblur.py` estimates Gaussian blur with the re-blur gradient
  ratio (Zhuo & Sim, 2011) and reverses it with Richardson-Lucy
  deconvolution. Iterations drop when noise remains. A closed-loop check
  re-measures noise after deconvolution, retries with fewer iterations, and
  rejects the repair if noise still grows by more than 1.5x.
- **Brush-to-crack snapping** (`cracks.snap_mask`): in the web app a loosely
  painted mask is reduced to the line-shaped, high-contrast pixels inside it,
  with thick structures removed, so faces and texture under the brush are
  kept. On a synthetic crazed portrait painted with a 25 px brush, snapping
  raised PSNR from 17.7 dB (fill everything painted) to 23.9 dB.
- **Finishing** (`finish.py`): optional auto tone, clarity, and one of three
  filters (Black and white, Sepia with a tint-strength slider, High contrast)
  applied after restoration. It is kept out of the
  restoration metrics because it enhances rather than restores.
- A reviewed `damage_mask` is now always applied, even when automatic
  scratch scores are low.
- `FADING_MIN_LIFT` was raised from 20 to 40: mild blur alone could lift the
  black point by 20 on clean images and trigger a harmful global contrast
  stretch.

Note: `data/original/test_photo.jpg` is a *damaged* portrait. Do not use it
as a clean reference in `experiment.py`; use genuinely clean images in
`data/clean/`.

## Full repair (fill tears and missing pieces)

`restoration/exemplar.py` makes badly damaged photos look complete. The web
app offers it as **Run full repair**, or under Repair settings.

1. `full_repair_mask` marks missing paper with a margin for torn fibres,
   fold cracks, the bright crack network at two widths, and wide bands of
   peeled emulsion (bright, elongated, low fill ratio against a broad median).
2. Wide damage is filled by **exemplar-based inpainting** (Criminisi, Pérez &
   Toyama, IEEE TIP 2004): patches of real texture are copied from intact
   areas, filling first where the boundary is confident and strong edges
   meet the hole, at up to 1000 px. Thin cracks get Navier-Stokes inpainting
   at full resolution.
3. If a LaMa ONNX model is in `models/` (any name containing `lama`) and
   `onnxruntime` is installed, the app uses it instead for higher-quality
   large fills.

Exemplar filling cannot invent detail that is gone (half a face, an eye), so
large losses come out plausible rather than faithful. Expect 10–30 s per photo.

## Condition grading

`grading.py` grades how damaged a scan is before restoration. It is shown in
the web app, and the CLI prints it and writes `condition.json`.

| Family | Categories | Measured from |
|---|---|---|
| Light and chemical aging | fading, yellowing and discolouration, stains and spots (foxing) | black point and tonal span; highlight (monochrome) or grey-world (colour) b* shift; compact blotches on flat areas |
| Physical damage | cracks and crazing, folds and creases, tears and missing pieces | fold-aware crack mask; accepted fold lines; flat, bright, colourless "bare paper" regions |
| Image quality | blur, grain | re-blur sigma estimate; MAD noise estimate |

Each category is scored 0–1 and labelled none, slight, moderate, or severe.
The overall grade uses the four-level condition-survey scale: good, fair,
poor, and very poor (the surveys' "unacceptable"). Categories follow the
real-defect taxonomy of Ardizzone et al. (ICDAR 2009), NEDCC's chemical and
physical damage categories, and the Library of Congress list of light damage
(fading, yellowing, darkening, bleaching). Biological damage and silver
mirroring need the physical print and are out of scope.

On 8 clean benchmark images: 3 good, 1 fair, 4 false alarms (cat whiskers and
a tripod read as cracks, a warm coffee photo reads as yellowed, and a photo of
a clock with no true black reads as faded). Report these as limitations.

To make the grading usable, the crack detector gained two physically
motivated checks: a crack exposes paper, so it must be near-neutral and
clearly brighter than its surroundings; and a fold lies on top of the
picture, so brightness must match on both sides of the line (object edges
differ). Together these cut false crack coverage on clean images from 17% to
under 6%.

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

Do not commit private family photographs or large datasets without permission. The `.gitignore` excludes `models/`, `data/kaggle/`, `data/clean/`, `data/real_damaged/` and `data/masks/`.
