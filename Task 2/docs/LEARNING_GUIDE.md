# Learning guide: every decision in Task 2, and why it was made

Read this from top to bottom once, with each file open next to it. By the end you should be able to defend any line of the system in an interview, including the parts that did not work.

---

## 1. How to think about the problem (before any code)

The brief: *a new product arrives tomorrow, there is no labelled data and no time to train, and pretrained detectors are banned. Find every instance.* It also asks three questions, and these become the three stages of the pipeline:

| The brief's question | Our stage | One-line answer |
|---|---|---|
| How would you **search** the image? | `src/proposals.py` | Colour back-projection gives a "looks like the exemplar" heat map, then watershed and a size prior split it into candidate regions |
| How would you **describe** a region? | `src/descriptors.py` | Hue-saturation histogram (colour), plus shape numbers as a plausibility check (LBP texture was measured and rejected) |
| What **counts as a match**? | `src/matcher.py` | Close enough to one exemplar AND clearly closer to it than to any other class (ratio test), with a plausible size |

The key reframing: this is **one-shot instance search**, not "object detection". The only supervision available is what an operator can give in 10 seconds: **one box around one example of each product.** Everything is derived from that box:
- **colour model**: what the product looks like
- **size**: how big it is at this camera distance
- **every spatial parameter**: blur, morphology, seed spacing, all scaled to that size

**Why classical and light?** It's an edge device on a production line. The whole system is OpenCV + NumPy, uses no GPU and no model weights, has a sub-second set-up, and runs in about 14 ms per frame (≈ 70 FPS) on a laptop CPU for the brief's scene. Timing is measured by `tools/benchmark.py`: interleaved runs after a warm-up, reporting median and minimum, because a laptop's power plan makes single timings unreliable. The first timing tables in this project were 3× off for exactly that reason.

---

## 2. Set-up: the exemplar (`src/exemplar.py`, `tools/select_exemplar.py`)

- The operator draws one box per class (`cv2.selectROI`).
- **Colour comes only from a central ellipse** (35% of the box size), not the whole box. A box's corners always contain background or a neighbouring fruit. If you sample them, the "apple" model also learns orange.
- **Hue + Saturation, not RGB.** HSV splits *what colour* (H, S) from *how bright* (V). Shading and highlights mostly change V, so leaving V out makes the model largely insensitive to lighting. The robustness test confirms it: brightness ×0.6 and ×1.4 both still score F1 = 1.00.
- **Pixels with S < 40 or V < 30 are ignored.** White background, specular highlights and deep shadow have no reliable hue: grey has *any* hue.
- **2D histogram, 30 hue × 32 saturation bins, L1-normalised**, so it is a probability distribution of the product's colours.
- **The histogram is smoothed with a Gaussian (σ = 1 bin).** One exemplar shows only part of its class's colour range; the lit side and the shaded side differ. Without smoothing, an unseen but adjacent colour scores 0. Hue is **circular**: red sits at both 0 and 179. The smoothing therefore pads the hue axis with wrap-around, and a unit test checks this.
  - Ablation: without smoothing, `main.jpg` drops from F1 1.00 to 0.82.

---

## 3. SEARCH (`src/proposals.py`)

### 3.1 Working scale normalised to the OBJECT (`src/preprocess.py: object_scale`)
The image is resized so the exemplar's radius becomes **32 px**. This was the biggest single design change:
- **Speed:** 119 ms → 23 ms on `main.jpg`, with identical detections. The "native resolution" ablation takes about 10 s per image on the large photos.
- **Resolution independence:** a 12 MP photo and a VGA frame cost about the same after the resize.
- **Tune once:** every kernel size in `configs/default.yaml` is written for a 32 px object, so it holds for any camera.
- **Assumption:** the line camera is fixed, so the product's pixel size is constant. If the camera moves, give the size again (one box). The robustness table shows what happens if you don't: zoom ×0.5 scores F1 0.53, and 1.00 once the size is re-given.

### 3.2 Back-projection
For each pixel, look up its (H, S) bin in the class histogram. The result is a score map, "how typical is this colour of the exemplar". This is **one table lookup per pixel**, so it's cheap, and it doesn't care about rotation. A short disc filter (3 px) then averages the evidence, so isolated matching pixels fade.

*Why not a sliding window?* Windows × scales × rotations, each with its own descriptor, costs orders of magnitude more and still breaks on rotation. Back-projection gives the same "where could it be" answer in one pass.

### 3.3 "Is it any object?" and "which class?" as two separate questions
- **Foreground** = best class score ≥ `min_prob`. Morphological opening removes specks, closing bridges gaps, and **holes are filled**. This is done ONCE for all classes, so highlights and stems end up *inside* a solid object.
- **Class per pixel** = argmax of the class scores after a 9 px box blur, i.e. a neighbourhood vote. A white highlight on an apple takes its neighbours' label.
- *The bug this fixed:* the first version thresholded each class separately, so highlights punched holes in the apple masks. The distance-transform peaks became too flat, seeds were lost, and a partly hidden apple was merged into its neighbour.

### 3.4 Splitting touching objects: distance transform + watershed
- The **distance transform** gives every foreground pixel its distance to the nearest edge. A round object becomes a hill whose height is its radius, and two touching fruits give two hills with a saddle between them.
- **Seeds** are hilltops that are local maxima over 1.5 × the exemplar radius and higher than 0.30 × that radius. The thresholds come from the **exemplar's** size, not from "the biggest object in this image", so the rule doesn't depend on how many objects there are.
- **Watershed** grows the seeds along the image's colour gradient. The dark crease between two fruits becomes the dividing line.
- Bugs met along the way, each visible in `tools/debug_search.py` panels:
  1. *A background marker stole half of every fruit.* It touches every object's edge and floods inward. Fix: no background marker; clip to the mask afterwards.
  2. *Without a background marker, seeds flooded into other blobs.* Fix: run watershed per connected blob, with only that blob's seeds.
  3. *Two seeds in one apple.* The local-max window was too small (0.8 r). Fix: 1.5 r. Two touching fruits have centres about 2 r apart, so anything up to about 2 r is safe.
  4. *An 872 ms runtime.* The profiler showed a 111 px **elliptical** dilation took 85% of the time; OpenCV dilates with a rectangle in O(1) per pixel, but with an ellipse in O(k²). A square window answers "is this the highest point nearby?" just as well.

### 3.5 The size prior, and re-proposing what it cuts off
- A region is clipped to a disc of 1.25 × the exemplar radius around its deepest point, because one instance can't be much bigger than the product.
- **Whatever gets cut off goes back into the queue as a new candidate.** That's how the orange hidden behind the apple in `main.jpg` is found: it was first stuck to the right orange.
- Ablation: without the size prior, `rows_dark_apples` drops from F1 0.50 to 0.14.
- An idea **tried and rejected**: morphological black-hat to find the dark creases between fruits and cut along them. It found the creases in the bottom row but not in the flatter-lit upper rows, so it was too unreliable to depend on.

---

## 4. DESCRIBE (`src/descriptors.py`)

Every candidate gets three cues, and each one was **measured before it was trusted** (`tools/inspect_descriptors.py` prints the table):

| Cue | Measured on `main.jpg` | Verdict |
|---|---|---|
| **Colour**: H-S histogram over the slightly eroded region (edges mix in neighbours), compared by **Bhattacharyya distance** (0 = identical, 1 = no overlap) | correct class 0.05–0.27, wrong class 0.55–0.71 | **The discriminating cue.** There's a wide gap between the two ranges. |
| **Texture**: rotation-invariant uniform LBP (10 bins, NumPy only) | 7 of 10 right, margins ≈ 0.02 | **Rejected (weight 0).** An orange is about 145 px in this photo, so its peel pores are 1–2 px and JPEG has erased them. Still useless in the ablation, even on striped wicker. |
| **Shape**: area ÷ exemplar area, circularity, solidity | circularity 0.33–0.81 for real fruit | **Gate only.** Occlusion changes shape more than class does (apples and oranges are both round). |

---

## 5. DECIDE (`src/matcher.py`)

1. Distance to each class's exemplar (colour only, given the table above).
2. **Size gate:** 0.08–2.0 × the exemplar area. **Solidity ≥ 0.6.**
3. **Absolute gate:** best distance ≤ 0.45. This sits in the measured gap between 0.27 (worst correct) and 0.55 (closest wrong).
4. **Ratio test (Lowe):** best ÷ second-best ≤ 0.75. A region that looks about equally like both classes is **rejected, not guessed**, because on a line a wrong label (wrong bin, wrong count) is worse than a miss you can flag.
5. **Confidence** = 1 − best ÷ second-best: 0 is a coin flip, 1 is certain. It comes out at 0.80–0.93 for fully visible fruit and 0.5–0.7 for partly hidden fruit, which is the behaviour you'd want.
6. **NMS (non-maximum suppression) in two forms:** IoU ≥ 0.5 (duplicates), plus **containment** (a box ≥ 70% inside a more confident one). Plain IoU misses a fragment inside a whole object, such as half an orange split by a hard shadow line.

---

## 6. Evaluation thinking (`tools/evaluate.py`, `src/evaluation.py`)

- **The ground truth is hand-drawn and used only for evaluation**, never by the detector, otherwise the measurement is circular. `tools/annotate_gt.py` has draw, review and grid modes.
- **PASCAL VOC protocol:** IoU ≥ 0.5, the same class, each GT matched once, in order of confidence. **"Difficult"** objects (slivers peeking between fruits) are neither rewarded nor punished.
- **"Confused"** separates *found the object but gave the wrong label* from *hallucinated something on the background*. Those are different failures with different fixes.
- **Five sections, each answering one question:**
  - A. Does it work as intended (exemplar on the same image)?
  - B. Is the complexity justified (textbook baselines)?
  - C. Does the colour model carry over to a different photo or variety?
  - D. Does it survive lighting, noise, compression and geometry changes?
  - E. What does each design decision contribute (ablations, **per image**, not only the total)?
- **Report per image.** The total is dominated by the basket's 18 false positives and hides that removing histogram smoothing breaks `main.jpg`.
- **Honesty about the data:**
  - Six photos, so they served as both the development set and the test set.
  - Only `main.jpg` was used to set the thresholds. Its 1.00 is therefore a best case, and the other images are the fairer estimate.
- **An assumption I got wrong and the data corrected:**
  - I disabled gray-world white balance on a hunch ("a basket of oranges would turn blue").
  - The ablation showed it is the biggest single gain overall (F1 0.57 → 0.70): basket false positives fall from 18 to 2, because the shaded wicker becomes near-grey and drops below the saturation floor. But it costs `main.jpg` two fruit.
  - A switch-on-when-there's-a-cast rule couldn't be fitted honestly from one warm-lit photo: the mean-colour "cast" metric mixes up lighting with the objects.
  - So it became an **installation preset** (`configs/warm_light.yaml`), chosen once at set-up, like the exemplars.

---

## 7. Why the baselines fail (`src/baselines.py`)

- **ORB + ratio test + RANSAC homography: F1 0.00.** This is the textbook recipe for finding a *textured, planar* object (book cover, logo). Fruit is smooth, round and self-similar. It has few corners, those corners look like every other fruit's corners, and a homography assumes a flat object.
- **Multi-scale template matching (NCC, normalised cross-correlation): F1 0.47.** It compares raw pixel layouts, so it finds the exemplar itself and little else. Highlight position, rotation and occlusion all change the layout, and on `main.jpg` it called an orange "apple".
- **Why ours works where they don't:** a colour *distribution* ignores layout, rotation and partial occlusion, which are exactly the things that vary between instances of one product.

---

## 8. Known limitations (say these before the interviewer does)

1. **One exemplar = one appearance.**
   - A green apple next to a red-apple exemplar is labelled "orange", and a dark-red variety doesn't match a bright-red exemplar: cross-image F1 0.12.
   - Fix: several exemplars per class, then take the minimum distance. The code structure already allows this.
2. **Colour-defined classes only.** Two products of the same colour but different shape need a shape descriptor (e.g. Hu moments or contour matching) to take over the decision.
3. **Dense, overlapping piles.** When only the tops of fruit show with no gaps (`rows_dark_apples`), the distance transform finds no separate hills, giving recall 0.42.
4. **Strong colour casts and colour-matching backgrounds** (warm sunlight on wicker): use the `warm_light` preset, or control the lighting, which is normal practice on a line.
5. **A fixed camera is assumed** (the size prior). If the camera moves, give the size again with one box.

---

## 9. Likely interview questions

- **Why not just train a small CNN?** The brief rules it out: no labelled data, no time to train. Beyond that, the set-up here is one box, takes 10 seconds, and needs no retraining for the next product.
- **Why HSV and not RGB or Lab?** H and S separate colour from brightness in one cheap conversion, and the 2D H-S histogram is the standard back-projection space. Lab would also work; you'd drop L the same way.
- **How do you handle touching objects?** Two cases:
  - *Different classes:* the pixel-wise class vote separates them by colour.
  - *Same class:* distance-transform seeds plus watershed, then the size prior with re-proposal for anything still merged.
- **How do you handle lighting?** H-S drops brightness, there's a saturation floor for grey pixels, and the histogram is smoothed. For colour casts, a white-balance preset. Robustness section: ±40% brightness keeps F1 = 1.00.
- **What sets the speed?** Pixel count. That's why the image is normalised to a 32 px object. The other big win was the profiler: a rectangular kernel instead of an elliptical one, and per-region crops instead of full-frame operations.
- **How did you pick thresholds?** From measured distance tables: each threshold sits in the gap between correct and wrong matches. I also say openly that `main.jpg` was both where they were set and where they were tested.
- **What would you do with more time?**
  - Multiple exemplars per class.
  - An automatic colour-cast check validated on more lighting conditions.
  - A shape cue for same-colour products.
  - Temporal tracking on video (reuse the Task 1 tracker).
  - A C++ port for a microcontroller-class device.
