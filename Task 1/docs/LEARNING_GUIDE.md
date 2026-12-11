# Learning guide: understand every decision in this project

Read this top to bottom once and open each file alongside it. By the end you should be able to explain any line of the system in an interview.

---

## 1. How to think about the problem (before any code)

The manager asks for three numbers. A beginner reaches for "the best model". An engineer first asks: **what physical quantity is each number, and what could go wrong when measuring it?**

| Number | Physical meaning | What can go wrong |
|---|---|---|
| Count | Number of distinct objects that went past a point | The same object seen in 300 frames; jitter on a stopped belt; touching objects merging |
| Object speed | How fast each object moves | Box jitter; the object slips relative to the belt |
| Belt speed | How fast the **surface** moves | Belt empty or fully covered; belt stops; light changes |

Key realisation: **belt speed ≠ object speed.** If you compute belt speed from objects, you can't detect slip, and you have no belt speed when the belt is empty. So we measure the belt surface directly.

The second realisation is **units**. px/s is meaningless to a manager. One calibration (cm per pixel) turns everything into cm/s.

---

## 2. Module by module

### `src/calibration.py`: pixels to centimetres
- Put two marks on the belt a known distance apart (tape every 10 cm). Measure their pixel distance. Then `cm_per_px = 10 / pixel_distance`.
- `speed_cm_s = px_per_frame × cm_per_px × fps`
- **Assumption:** the camera looks straight down, so the scale is the same everywhere. If it's tilted, far parts of the belt look smaller, and you'd need a *homography* (4-point perspective transform).

### `src/belt_speed.py`: belt speed via optical flow
- **Optical flow** = how far each pixel moved between two frames.
- We use **sparse Lucas-Kanade (LK)**: pick ~200 corner points (`goodFeaturesToTrack`) and find where each went in the next frame. It's sparse (cheap), not dense (every pixel, slow).
- **Objects are masked out** before picking points, so only belt texture is measured.
- **Forward-backward check**: track points forward, then backward. If a point doesn't come back to where it started, it was unreliable (glare, occlusion), so drop it.
- **Median**, not mean: 10% bad points can't move a median much.
- **Rolling median** over 9 frames: stable display. The cost is about 0.17 s lag on an instant stop.
- **STOPPED** below 0.5 cm/s: the manager sees "STOPPED", not "0.03 cm/s".
- **Fallback**: belt fully covered means too few points, so use the median object speed and label it "est.".
- **CLAHE** (local contrast equalisation) on the grey image helps flow find corners in dim light.

### `src/detectors.py`: finding objects
1. **MOG2 background subtraction (baseline, fails).** It learns a "static background" and flags anything different. Our background (the belt) **moves**, and a stopped object eventually *becomes* background. Result on the lighting clip: 87 counts for 11 objects. We keep it to prove the point.
2. **Classical (no training).**
   - Convert to **Lab** colour space: L = lightness, a/b = colour. Shadows mainly change L, so we down-weight L by 0.5.
   - Estimate the **local belt colour** with a big median filter on a ¼-size image. Objects are small relative to the window, so the median "ignores" them. A *global* belt colour failed under a shadow, which produced ghost boxes; that's the bug we found and fixed.
   - Pixels far from the belt colour = object. **Morphological opening** (erode then dilate) removes thin tape lines and noise.
   - **Watershed** splits touching objects. The distance transform gives each pixel its distance to the blob edge, so two touching circles have two "peaks". Each peak becomes a seed, and watershed floods from the seeds to separate them. We tuned `split_ratio`: lower merged peaks (worse), 0.65 split all touching pairs.
   - Limitation: a dark object on a dark belt in dim light is invisible to it (our one lighting miss).
3. **YOLO11n (learned).**
   - A CNN detector trained on labelled boxes. It learns shape and edges, not just colour, so it handles low contrast and touching objects better.
   - **Nano** version, about 2.6M parameters: real-time on CPU or edge. We don't need SOTA accuracy on a fixed, simple scene.
   - **Transfer learning**: start from COCO-pretrained weights, so a few hundred images are enough.
   - **ONNX export**: runs without PyTorch on edge runtimes (ONNX Runtime, OpenVINO, TensorRT).

### `src/tracker.py`: giving each object an ID
- Detection says "there are 3 objects in this frame". Tracking says "*this* object is the same one as in the last frame".
- Matching uses **IoU** (intersection over union of two boxes), then centroid distance as a fallback.
- **Why our own tracker instead of ByteTrack?** ByteTrack and SORT predict the next position with a Kalman filter assuming constant velocity. When the belt stops abruptly, that prediction keeps moving and IDs can break. We already *measure* the belt shift each frame, so we predict with it. That's domain knowledge beating a generic assumption.
- `max_age`: a track survives ~0.5 s without detections (occlusion or a missed frame), so it keeps its ID and isn't re-counted.
- `min_hits`: a track must be seen 3 times before it's "real", which filters one-frame false detections.

### `src/counter.py`: counting
- Count when an ID goes from the BEFORE side to the AFTER side of a line, **once per ID**.
- **Hysteresis band** (±6 px): inside the band the side never changes, so an object jittering on the line while the belt is stopped can't be counted repeatedly.
- A track that *starts* past the line is never counted, which protects against an ID switch causing a double count.

### `src/speed.py`: per-object speed
- **Linear regression** (`np.polyfit`) over the last 10 positions gives the slope = px/frame.
- A two-frame difference turns 1 px of jitter into 3 cm/s of error. Regression averages it out (the unit test proves this).

### `src/pipeline.py`: wiring it together
Order per frame: **detect → belt speed (mask using detections) → track (predict with belt shift) → speed → count → draw → log CSVs**.
The order matters: the belt estimate needs the object boxes, and the tracker needs the belt shift.

---

## 3. Data and evaluation thinking

- **Simulator** (`tools/simulate_belt.py`): real footage only gives approximate ground truth (stopwatch). Synthetic footage gives **exact** belt speed, object speed and crossing frame for every frame, and lets us test each hard case in isolation.
- **A bug we found through evaluation:** objects were spawned on a timer, so while the belt was stopped they piled on top of each other, which is impossible in reality. Lesson: **validate your test data, not just your model**. Spawning is now by belt distance.
- **No data leakage:** YOLO trains on simulator videos with seed 100 and is tested on seed 7 videos.
- **Metrics, and why each:**
  - count accuracy: the number the manager sees
  - crossing **precision** (are there double counts or ghosts?) and **recall** (are there misses?): the count can be "right" by luck if one ghost cancels one miss, and P/R exposes that
  - speed MAE (cm/s, absolute) and MAPE (%, relative)
  - ID switches: tracking quality
  - stop/start latency: how fast the display reacts
  - FPS: whether it's real-time
- **Report per scenario.** An average hides the scenario where the system is weak.

---

## 3b. What real footage taught us

The system was built and tested on the simulator. Two real factory clips (crackers, cookies on a mesh belt) then exposed four problems. The method below is the part worth copying.

**Step 1: check what moves before running anything.** Run raw optical flow per image region and look at the median and at the fraction of points that don't move.
- That told us travel direction and rough speed.
- It also told us that in two CGI roller-conveyor clips we tried first (later dropped as unrealistic) about 75% of belt points never move. Rollers spin in place, so "belt texture flow" measures 0 even though parcels move.
- That is a property of the scene, not a bug, and real roller conveyors behave the same way.

**Step 2: ground truth that doesn't depend on our own detector (slit-scan).**
- Counting objects in our own annotated video is circular: you see what the detector saw.
- Instead, take from every frame the strip of pixels that crosses the count line, about as wide as the belt moves in one frame, and paste the strips side by side.
- The result is a panorama of everything that crossed the line. Each object appears exactly once, and a human counts it.
- The cracker clip: 6 rows × 14 = 84.
- On the cookie clip the holders are fixtures in a repeating pattern, so the count was made exact and checkable:
  - **period:** the autocorrelation of the panorama gives 523 px, the same in every window
  - **positions:** averaging the periods gives the 8 holder positions per period
  - **check:** all 121 predicted positions were drawn on the panorama, and every holder has exactly one circle

**Step 3: match events to ground truth, not just counts.** For each counted event, find its ground-truth object.
- The cookie errors were then not "5 too many" but **11 misses, all the same holder**: the lower member of a touching diagonal pair.
- That pointed straight at the cause: splitting was switched off. A count alone would never have shown this.

**Step 4: one cause → one config knob, grounded in a measurement.** Each fix is a per-site setting, like the ROI, set once at installation. Defaults are unchanged, so simulator results are unchanged and unit-tested.

| Knob | Measured reason |
|---|---|
| `belt_speed.source: objects` | Plain white belt, no trackable texture. The flow locked onto a static bracket |
| `detector.classical.min_area: 120` | One cracker = 289 px². The old 250 dropped slightly cut-off crackers. Rule: about 0.4 × object area |
| `detector.classical.close_ksize: 15` | The holder's white rails cut notches about 4–5 px wide. A closing kernel larger than 2× the notch fills them, so watershed no longer sees a "peanut" |

**Honesty rule:** these values were chosen on the same clips they are scored on, and the README says so. What the numbers show is that a new line needs *configuration, not retraining*. They are not an unbiased accuracy estimate. An unbiased estimate needs a third clip that is never used for tuning.

---

## 4. Recording your own setup (do this next)

1. Phone on a stand, **looking straight down**, locked exposure if possible, 30 fps, 720p or 1080p.
2. Belt: treadmill (its display gives ground-truth speed), or a long strip of paper or cloth pulled steadily. **Tape marks every 10 cm.**
3. Objects that contrast with the belt: bottle caps, dice, small boxes, fruit.
4. Record 30–60 s per scenario: normal, touching, uneven spacing, slow, stop and restart, light change (lamp on/off, hand shadow).
5. Hand-count the objects that cross the middle for each clip, and write it down.
6. Run `tools/calibrate.py`, then the pipeline. Compare the count to your hand count.
7. For YOLO on real footage: `make_yolo_dataset.py --from-video` → label ~200 frames in Roboflow → `train_yolo.py`.

---

## 5. Likely interview questions

- *Why not just count detections?* Each object appears in many frames. You need identity (tracking) and a single counting event (line crossing).
- *Why optical flow for the belt and not object motion?* Objects can slip, and the belt can be empty. The surface is the thing being asked about.
- *What happens when the belt stops with an object on the line?* The hysteresis band plus once-per-ID means no double count, and belt-shift prediction means the ID survives.
- *How do you handle lighting changes?* A local belt-colour model, Lab with down-weighted lightness, CLAHE for flow, brightness augmentation for YOLO, and median aggregation.
- *How did you get ground truth on real video without labelling every frame?* A slit-scan panorama of the count line. Every crossing object appears once in one image, so one person counts one picture. It's independent of the detector, so it can't share its mistakes.
- *Your belt speed on the cracker clip comes from the objects. Isn't that circular?* Yes, and it's stated. It's a per-site choice for belts with no texture or with rollers. The cost: a slip of *all* objects together is invisible; a single deviating object is still flagged. On the mesh clip, flow and object speed are independent and agree within 2%.
- *Didn't you tune on your test set?* Yes. Three per-site values, each derived from a measured quantity (object area, notch width, belt texture), and reported as such. The next step is a held-out clip.
- *What would you do with more time?* A homography for tilted cameras, Kalman smoothing on belt speed for lower lag, real-footage YOLO training, an INT8-quantised ONNX model for a Raspberry Pi or Jetson, and alerting on slip or jam.
