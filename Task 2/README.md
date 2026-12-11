# One-shot product finder: classical CV, one example box, no detector

> *"A new product shows up on the line tomorrow. No labelled data, no time to train a detector, but we still need to find every instance of it on camera."*

An operator draws **one box around one example of each product**. The system then finds and labels every instance in the image using classical computer vision only, with no YOLO, SSD, R-CNN, DETR, SAM, OWL-ViT or VLM. It needs only OpenCV + NumPy: **no GPU, no model weights, no training**, and it runs in about **14 ms per frame (≈ 70 FPS) on a laptop CPU** for the brief's scene (see [Speed](#speed)).

| Input + the two exemplar boxes (the only supervision) | Output |
|---|---|
| ![exemplars](docs/exemplars_main.jpg) | ![result](outputs/main/annotated.jpg) |

**On the brief's photo: 5/5 apples, 5/5 oranges, no false positives** (F1 = 1.00, mean IoU 0.82). That includes a partly hidden apple and an orange of which only a sliver shows.

---

## Approach: search → describe → decide

The brief asks three questions: *how would you search the image, describe a region, and decide what counts as a match?* Each one is a stage of the pipeline.

```
SET-UP (once per product)       one box per class ─► colour model (Hue-Sat histogram, smoothed) + reference size
                                                       │
image ─► resize so the exemplar is 32 px in radius ─► blur ─► HSV
  SEARCH    per-class back-projection ─► "is it any product?" (solid foreground, holes filled)
            ─► "which product?" (neighbourhood vote) ─► distance transform seeds + watershed
            ─► size prior: clip regions to 1.25 × exemplar radius, cut-off pieces become new candidates
  DESCRIBE  each region: H-S colour histogram (eroded region) + shape (size, solidity)
  DECIDE    Bhattacharyya distance to each exemplar ─► accept if close enough (≤ 0.45)
            AND clearly closer to one class (ratio ≤ 0.75) AND plausible size ─► NMS (IoU + containment)
```

![search stages](docs/search_stages_main.jpg)
*The search stages on `main.jpg`: (1) input, (2) back-projection per class, (3) solid foreground with class vote, (4) distance transform with seeds (red), (5) final instance regions. Regenerate it with `python tools/debug_search.py`.*

| Step | Method | Why this method |
|---|---|---|
| Set-up | Hue-Saturation histogram from the **central ellipse** of the box, Gaussian-smoothed with hue wrap-around | The ellipse avoids background and neighbours in the box corners. Dropping V (brightness) gives lighting tolerance. Smoothing lets one sample cover nearby colours. |
| Scale | Resize so the exemplar radius is 32 px | Cost no longer depends on camera resolution, and one set of kernel sizes works for any camera (119 → 23 ms on the same image, same result) |
| Search | Histogram **back-projection** | One table lookup per pixel. Rotation-invariant. Far cheaper than a sliding window over scales and angles. |
| Split | **Distance transform + watershed**, seed spacing from the exemplar radius | Touching fruit becomes separate "hills". Thresholds come from the product's size, not from the image's content. |
| Size prior | Clip to 1.25 × exemplar radius, re-propose the remainder | Same product, same camera, so same size. A region much bigger than one product has swallowed a neighbour. |
| Describe | Colour histogram, compared with **Bhattacharyya distance** | Measured: correct class 0.05–0.27 vs wrong class 0.55–0.71. LBP texture was measured and rejected (see ablations). |
| Decide | Absolute gate + **Lowe ratio test** + shape gate | An ambiguous region is rejected, not guessed. A wrong label costs more than a miss. |
| Clean-up | NMS on IoU **and on containment** | Plain IoU misses a fragment that sits *inside* a whole object |

The full reasoning, including every bug found along the way and every idea that was rejected, is in **[docs/LEARNING_GUIDE.md](docs/LEARNING_GUIDE.md)**.

---

## Results

Ground truth was drawn by hand (`tools/annotate_gt.py`) and is used **only for evaluation**. The protocol is PASCAL VOC: IoU ≥ 0.5, each GT matched once, and "difficult" slivers (fruit peeking through a gap) neither rewarded nor penalised. "Confused" means a box on a real object with the wrong class. All tables are produced by `python tools/evaluate.py` into [outputs/eval/](outputs/eval/).

### A. Main results: one exemplar per class, drawn on the same image

| image | GT | TP | FP | FN | confused | P | R | F1 | mIoU |
|---|---|---|---|---|---|---|---|---|---|
| **main** (the brief's photo) | 10 | 10 | 0 | 0 | 0 | **1.00** | **1.00** | **1.00** | 0.82 |
| exemplar_pair | 2 | 2 | 0 | 0 | 0 | 1.00 | 1.00 | 1.00 | 0.86 |
| rows_dark_apples | 12 | 5 | 3 | 7 | 0 | 0.62 | 0.42 | 0.50 | 0.68 |
| basket_sunlight | 8 | 4 | 18 | 4 | 1 | 0.18 | 0.50 | 0.27 | 0.71 |
| **total (4 images)** | 32 | 21 | 21 | 11 | 1 | 0.50 | 0.66 | 0.57 | 0.77 |

`market_stall` and `crates_apples_persimmons` hold 40–70 densely packed objects and have no GT; their outputs are in `outputs/<image>/annotated.jpg`. Apples and oranges/persimmons are separated correctly in both, but the counts are low because the fruit is packed too densely.

**Read this honestly:**
- With only six photos, the images served as both development set and test set.
- Thresholds were set from the descriptor table of `main.jpg` (`tools/inspect_descriptors.py`), so its 1.00 is a best case.
- The other photos were deliberately chosen to be hard (overlapping rows, harsh sunlight on a wicker basket that has the apples' hue in shadow), and they are the fairer estimate of the limits.

### B. Textbook classical baselines (same exemplars, same working scale)

| method | P | R | F1 | why |
|---|---|---|---|---|
| ORB keypoints + ratio test + RANSAC homography | – | 0.00 | **0.00** | Smooth, round, self-similar fruit has no stable corners, and a homography assumes a flat object |
| Multi-scale template matching (NCC) | 0.91 | 0.31 | **0.47** | Compares pixel layout, so it finds the exemplar itself and little else; it called one orange an apple |
| **Ours** | 0.50 | 0.66 | **0.57** | On `main`: 1.00 vs 0.43 (template) and 0.00 (ORB) |

### C. Robustness on `main.jpg` (exemplars drawn once on the clean image, then the scene changes)

| change | F1 | | change | F1 |
|---|---|---|---|---|
| darker ×0.6 | **1.00** | | gaussian noise σ = 15 | **1.00** |
| brighter ×1.4 | **1.00** | | JPEG quality 15 | **1.00** |
| warm cast (R +15%, B −15%) | **1.00** | | rotated 90° | **1.00** |
| cool cast (B +15%, R −15%) | 0.74 | | mirrored | **1.00** |
| gaussian blur σ = 3 | 0.95 | | | |
| zoom ×0.5, size **not** re-given | 0.53 | | zoom ×0.5, size re-given | **1.00** |
| zoom ×1.5, size **not** re-given | 0.69 | | zoom ×1.5, size re-given | **1.00** |

The size prior assumes a **fixed camera**. If the camera moves, re-draw one box (or give one size number) and accuracy is fully restored.

### D. Cross-image: exemplars from `main.jpg`, applied to other photos

| query | F1 (exemplars from `main`) | F1 (own exemplars) |
|---|---|---|
| exemplar_pair | 1.00 | 1.00 |
| basket_sunlight | 0.21 | 0.27 |
| rows_dark_apples | 0.12 | 0.50 |

**One exemplar describes one product, not a category.** The bright-red apples in `main` don't describe the dark-red variety in `rows`. On a production line this is the intended behaviour (find *this* product); for a category, give several exemplars.

### E. Ablations: remove one decision at a time

| variant | F1 total | F1 main | F1 rows | F1 basket | F1 pair | conclusion |
|---|---|---|---|---|---|---|
| **full method (default)** | 0.57 | **1.00** | 0.50 | 0.27 | 1.00 | |
| no histogram smoothing | 0.62 | 0.82 | 0.60 | 0.29 | 1.00 | needed on `main` (two fruit lost); the total hides it |
| no size prior | 0.54 | 0.95 | **0.14** | 0.27 | 1.00 | the key split mechanism for overlapping fruit |
| no ratio test | 0.55 | 1.00 | 0.50 | 0.25 | 1.00 | small, consistent gain from rejecting ambiguity |
| no containment NMS | 0.55 | 1.00 | 0.50 | 0.24 | 1.00 | removes fragments from shadow-split fruit |
| no neighbourhood class vote | 0.62 | 1.00 | 0.60 | 0.30 | 1.00 | **no measurable benefit here**: candidate for removal |
| no watershed split | 0.60 | 1.00 | 0.60 | 0.28 | 1.00 | **no measurable benefit here**: the size prior already splits touching fruit |
| + LBP texture (w = 0.5) | 0.57 | 1.00 | 0.50 | 0.27 | 1.00 | rejected: peel pores are 1–2 px and lost to JPEG |
| + Swain-Ballard ratio back-projection | 0.54 | 1.00 | 0.42 | 0.21 | 1.00 | rejected: didn't suppress the basket |
| gray-world white balance on | **0.70** | 0.89 | 0.63 | **0.46** | 1.00 | big win under a colour cast, but costs `main` two fruit, so it's a **preset**, not the default |
| native resolution (no object scaling) | 0.61 | 0.90 | 0.70 | 0.32 | 1.00 | about **400× slower** (≈ 10 s per image) |

Per-image columns matter. Several "no X" rows look better in the total only because the basket's 18 false positives dominate it.

**Gray-world white balance** is the biggest single gain overall: under warm sunlight, the shaded wicker becomes near-grey and drops below the saturation floor. It also costs the clean studio image two fruit. A rule that turns it on automatically couldn't be fitted honestly from a single warm-lit photo, so it's an **installation preset** ([configs/warm_light.yaml](configs/warm_light.yaml)), chosen once at set-up, like the exemplars.

### Speed

`python tools/benchmark.py --runs 200`: laptop CPU (Intel 11th-gen mobile, 4 threads, Windows "Balanced" power plan), OpenCV 5.1, single image, no batching. The two variants run **interleaved after a warm-up**, so changes in CPU clock affect both equally. The **min** is the cost of the code itself; the **median** includes interference from the rest of the machine.

| image | photo | working image | full photo ms (median / min) | at camera resolution ms (median / min) | FPS |
|---|---|---|---|---|---|
| **main** | 661×360 | 288×157 | 15.1 / 12.8 | **13.8 / 11.7** | **72** |
| exemplar_pair | 1245×700 | 155×87 | 10.0 / 5.8 | 6.1 / 3.6 | 165 |
| rows_dark_apples | 612×408 | 206×137 | 16.1 / 9.2 | 14.1 / 8.3 | 71 |
| basket_sunlight | 2592×3456 | 213×284 | 72.9 / 55.2 | 38.7 / 32.6 | 26 |
| market_stall (≈40 objects) | 2784×4176 | 441×662 | 181.5 / 140.5 | 148.5 / 111.4 | 7 |
| crates (≈70 objects) | 2304×3806 | 321×530 | 147.0 / 104.2 | 127.3 / 91.0 | 8 |

- **"At camera resolution"** means the frame already arrives at the working size, as a line camera set up for the job would deliver it. "Full photo" adds shrinking a 12 MP phone photo, about 35 ms on the big images.
- **Cost depends on how many products fit in the frame, not on megapixels**, because the image is normalised to the object's size. A line camera framing 5–10 products runs at 70+ FPS on a laptop CPU. A crowded market scene with 40–70 objects drops to about 7–8 FPS.
- **On a Raspberry Pi 4–class ARM CPU**, expect roughly 3–5× slower per frame; that's a rule-of-thumb estimate, not measured here. That's still about 15–25 FPS for the `main` scene. Everything is OpenCV and NumPy, with no model to load.
- **Two optimisations came from profiling:**
  - A 111 px elliptical dilation (O(k²) per pixel) was replaced by a rectangular one (O(1)): 872 → ~110 ms.
  - Per-region work moved from full frames to bounding-box crops, and the object-scale normalisation followed: ~110 → 14 ms.

---

## Quick start

```bash
python -m venv .venv && .venv/Scripts/activate          # Windows (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
pytest -q                                                # 12 unit tests on synthetic scenes

# 1. set-up: draw ONE box per product (interactive), or pass boxes as x,y,w,h
python tools/select_exemplar.py --image data/images/main.jpg --classes apple orange
python tools/select_exemplar.py --image data/images/main.jpg --box apple=108,190,148,148 --box orange=512,162,146,150

# 2. detect -> outputs/main/annotated.jpg + detections.json (boxes in original pixels)
python -m src.pipeline --image data/images/main.jpg --exemplars data/exemplars/main.json
python -m src.pipeline --image data/images/basket_sunlight.jpg --exemplars data/exemplars/basket_sunlight.json --config configs/warm_light.yaml

# 3. inspect / evaluate
python tools/debug_search.py --image data/images/main.jpg      # stage-by-stage picture
python tools/inspect_descriptors.py                             # the distance table the thresholds came from
python tools/evaluate.py                                        # all tables -> outputs/eval/
python tools/benchmark.py                                       # speed table (run on an idle machine)
```

Exemplars from one image can be applied to another with `--exemplar-image data/images/main.jpg` (same camera assumed).

## Repository layout

```
configs/     default.yaml (every threshold, with the reason for its value) · warm_light.yaml (preset)
src/         preprocess · exemplar · proposals (SEARCH) · descriptors (DESCRIBE) · matcher (DECIDE)
             pipeline (Detector class + CLI) · baselines · evaluation · viz · config
tools/       select_exemplar · annotate_gt · evaluate · benchmark · debug_search · inspect_descriptors
tests/       test_core.py (synthetic scenes: splitting, colour separation, rejection, protocol)
data/        images/ (inputs + SOURCES.csv) · exemplars/ (one box per class) · annotations/ (GT, eval only)
outputs/     <image>/annotated.jpg + detections.json · baselines/ · cross/ · robustness/ · eval/*.md
docs/        LEARNING_GUIDE.md · figures
```

## Assumptions and limitations

1. **The camera is fixed** (the size prior). If it moves, give the size again with one box.
2. **One exemplar = one appearance.**
   - A green apple next to a red-apple exemplar gets labelled "orange".
   - Fix: several exemplars per class (minimum distance). The structure already supports it.
3. **Classes must differ in colour.** Same-coloured products of different shape need a shape cue (Hu moments or contour matching) in DECIDE.
4. **Dense, fully overlapping piles** (only the tops visible, no gaps) are under-segmented: recall 0.42 on `rows_dark_apples`.
5. **Strong colour casts on backgrounds of a similar colour** produce false positives (basket). Use the `warm_light` preset, or control the lighting, which is standard practice on a line.
6. **The sample is small:** 4 images with ground truth (32 objects). With more data I'd hold out a proper test set and fit the decision thresholds on a separate development set.
