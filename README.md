# Air Canvas — a real-time virtual whiteboard using hand tracking (classical vs deep learning)

Draw in the air with your index finger (or a coloured marker cap) in front of a webcam; the strokes
appear live on a virtual whiteboard. The project is a Computer Vision course project, so the **vision
pipeline is the focus**: three interchangeable trackers (MediaPipe CNN, HSV colour marker, YCrCb skin +
convex hull), rule-based vs learned gesture recognition, four temporal filters, Lucas–Kanade optical flow
between detections and a homography "real surface" mode. Every stage can be swapped from the command line
and is measured by `evaluate.py`.

```
capture → preprocess → hand/pen detection → fingertip → gesture (+debounce) → temporal filter
        → (optional) homography → stroke model → rendering
```

![Air Canvas live session](report/figures/real_clear.png)

**Results at a glance** (full analysis in [`report/air_canvas_report.tex`](report/air_canvas_report.tex)):

| | MediaPipe (deep) | Colour marker | Skin + convex hull |
|---|---|---|---|
| Detection time per frame | 11.0 ms | 1.3 ms | 2.9 ms |
| Median fingertip error, synthetic video | out-of-domain | **0.95 px** | 4.9 px |
| Gesture accuracy, real webcam video | **82.9 %** | n/a (no gestures) | 6.1 % (29.0 % with MOG2) |

The live app runs at the 30 fps camera rate on a laptop CPU.

> **Submission note (size limit).** To keep the archive under 10 MB, large binary files were left out:
> the demo video (`media/demo_session.mp4`), the raw live-session input (`data/live/`), the benchmark
> videos (`data/eval/*.mp4`) and the MediaPipe model (`models/hand_landmarker.task`). The model is
> re-downloaded with `python setup_models.py`; the synthetic benchmark videos are regenerated with
> `python record.py --synthetic`; real videos can be re-recorded with `record.py --condition ...`.
> All evaluation results computed from them are included in `results/`, and the per-frame label CSVs
> are still in `data/eval/`. Screenshots and debug views used in the report are in `report/figures/`.

---

## 1. Gestures

The app opens with a built-in **help screen** (gestures, toolbar, keyboard, about). Press **H** at any time to
open it or go to the next page, and **Esc** to close it. The gesture page adapts to the active tracker.
While the help screen is open, the hand is still tracked but nothing is drawn.

| Gesture | Action |
|---|---|
| ☝ index only | **DRAW** (pen down) |
| ✌ index + middle | **HOVER / SELECT** — cursor only; hold 0.4 s on a toolbar button to click it (progress ring) |
| 🤟 index + middle + ring | **ERASER** — circular eraser that follows the fingertip |
| 🖐 open palm, held 1 s | **CLEAR** (countdown shown; undoable) |
| ✊ fist / no hand | **IDLE** — ends the current stroke |
| 👌 thumb–index pinch | alternative pen-down mode (`--pen pinch` or key **P**; then index-only becomes a cursor) |

Pointing at the toolbar never draws — it always acts as hover/select. With the **colour tracker** the pen is
down whenever the marker is visible (hide/cover it to lift the pen; use the toolbar or keys for tools).
With the **skin tracker** the gesture is the number of extended fingers (0 fist, 1 draw, 2 hover, 3 erase, 4–5 palm).

## 2. Setup

Requires Python 3.10+ (tested with Python 3.12.3 on Windows 11 and on Linux).

**Windows (PowerShell)**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install -r requirements.txt
python setup_models.py               # downloads models/hand_landmarker.task (7.8 MB) from Google
```

**macOS / Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python setup_models.py
```

`setup_models.py` downloads the official MediaPipe HandLandmarker model from
`https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task`
and caches it in `models/` (re-download with `--force`).

## 3. Running

```bash
python -m air_canvas.main                         # webcam, MediaPipe, rule gestures, One Euro filter
python -m air_canvas.main --demo                  # no webcam needed: scripted synthetic hand
python -m air_canvas.main --tracker color         # coloured marker cap on your fingertip
python -m air_canvas.main --tracker skin --bgsub  # bare hand, skin + convex hull (+ MOG2)
python -m air_canvas.main --gestures model        # learned MLP gesture classifier
python -m air_canvas.main --detect-every 3        # detector every 3rd frame, optical flow in between
python -m air_canvas.main --surface               # real-surface (homography) mode
python -m air_canvas.main --source video --video data/eval/synth_normal.mp4 --realtime
python -m air_canvas.main --calibrate color       # HSV trackbar calibration (also: --calibrate skin)
```
(`python air_canvas/main.py ...` works too.)

### All options

| Option | Values (default) | Meaning |
|---|---|---|
| `--source` | `webcam` \| `video` \| `demo` (`webcam`) | input; `--demo` is a shortcut for `--source demo` |
| `--camera` | int (0) | webcam index |
| `--video` | path | input video for `--source video` (`--loop` to repeat) |
| `--tracker` | `mediapipe` \| `color` \| `skin` \| `synthetic` (`mediapipe`; `synthetic` in demo) | hand / pen tracker |
| `--gestures` | `rules` \| `model` (`rules`) | gesture recogniser for landmark trackers |
| `--filter` | `none` \| `ema` \| `oneeuro` \| `kalman` (`oneeuro`) | fingertip smoothing |
| `--detect-every` | N (1) | run the detector every N frames, Lucas–Kanade flow in between |
| `--preprocess` | `none` \| `clahe` (`none`) | CLAHE on the LAB L-channel for poor lighting |
| `--surface` | flag | homography mode (click 4 corners, or **A** = auto: ArUco sheet, then paper) |
| `--record` | out.mp4 | save the raw input frames (replay with `--source video`) |
| `--record-output` | out.mp4 | save the rendered application view (UI, strokes, HUD) |
| `--pen` | `index` \| `pinch` | pen-down gesture |
| `--view` | `camera` \| `board` (`camera`) | strokes over the live feed / clean board with camera preview |
| `--debug` | flag | start with the debug view on |
| `--no-help` | flag | do not show the help screen at start-up (H still opens it) |
| `--bgsub` | flag | skin tracker: AND the skin mask with an MOG2 foreground mask |
| `--calibrate` | `color` \| `skin` | trackbar calibration window, saves `data/*_calib.json` |
| `--config` | file.json | override any value of `air_canvas/config.py`, e.g. `{"skin": {"min_area": 4000}}` |
| `--demo-condition` | `normal` \| `lowlight` \| `cluttered` | synthetic demo scene |
| `--headless`, `--max-frames N`, `--save-last img.png`, `--realtime` | | testing helpers |

### Keys

| Key | Action | Key | Action |
|---|---|---|---|
| H / ? | help screen: open / next page / close | Esc | close help (quit when help is closed) |
| Q | quit | D | debug view (masks, contour, hull, defects, landmarks, raw vs filtered tip, Kalman prediction, timings) |
| C | clear | T | cycle tracker (mediapipe → color → skin) |
| S | save PNG to `output/` | F | cycle filter (none → ema → oneeuro → kalman) |
| Z / Y | undo / redo | P | toggle pen gesture index / pinch |
| V | toggle camera / board view | B | toggle MOG2 background subtraction (skin tracker) |
| 1–6 | colours | E | eraser tool on/off |
| + / − | brush size | R / A | surface mode: reset corners / auto-detect |

Toolbar (gesture dwell or mouse-free): 6 colours, eraser, 3 brush sizes, undo, redo, clear, save, view.

### Real-surface mode
Print `output/aruco_sheet.png` (`python -m air_canvas.surface`), lay it on a desk / tape it to a wall and press
**A**, or click the four corners of any flat rectangle (TL, TR, BR, BL). The fingertip is mapped with the
homography into a rectified board coordinate system; the "Rectified board" window shows the bird's-eye view
with the strokes, and the strokes are projected back onto the camera view. Pen-down is still decided by the
gesture (we do not detect physical touch).

## 4. Data collection → training → evaluation

```bash
# 1) gesture landmarks (MediaPipe): keys 1..6 = draw, hover, erase, palm, fist, pinch; SPACE pause; Q quit
python -m air_canvas.gestures.collect_data --out data/gestures.csv
#    no webcam? generate a synthetic set instead:
python -m air_canvas.gestures.collect_data --synthetic 3000 --out data/gestures_synthetic.csv

# 2) train MLP + SVM + kNN baselines, compare with the rules, save the model
python -m air_canvas.gestures.train --data data/gestures.csv --shift-test --save mlp
#    -> results/gesture_metrics.csv, gesture_report_*.txt, confusion_*.png, models/gesture_clf.joblib

# 3) evaluation videos
python record.py --condition normal --countdown 10   # guided webcam recording (marker cap optional)
python record.py --condition lowlight      # dim the lights
python record.py --condition cluttered     # busy background, wooden furniture, etc.
python record.py --synthetic               # synthetic benchmark with exact ground truth

# 4) all experiments -> results/<set>/*.csv, *.png and summary.md
python evaluate.py --only synth_normal synth_lowlight synth_cluttered --out results/synthetic
python evaluate.py --only real_normal --out results/real --skip-gestures
```

**How to record evaluation videos.** `record.py` shows a 3-second countdown and then on-screen prompts:
keep the hand **out of view** (2 s, lets background subtraction learn the scene) → hold the index finger
**still** (4 s, jitter) → **slow circles** (5 s) → **fast zig-zag** (4 s) (lag, accuracy) → each gesture for 2.5 s
(gesture accuracy). Wear the coloured marker cap on the index fingertip so all three trackers see the same
video. Raw (un-mirrored) frames are saved to `data/eval/real_<condition>.mp4` with a per-frame label CSV.
For real videos the reference fingertip is MediaPipe; for synthetic videos it is the exact ground truth.

Run the tests (no webcam needed): `pytest` (84 tests: fingers-up rules for left/right hands, normalisation,
debounce, EMA / One Euro / Kalman, optical flow, homography, ArUco detection, convexity-defect finger
counting on drawn hand masks, colour tracker, stroke model + undo/redo, controller logic, the help overlay,
and the full `--demo` loop with three tracker/filter combinations).

## 5. Project layout

```
air_canvas/
  main.py            argparse entry point (no logic)      app.py       controller + main loop + rendering
  config.py          ALL thresholds / parameters           pipeline.py  swappable vision pipeline (shared with evaluate.py)
  preprocess.py      mirror, resize, blur, CLAHE           sources.py   webcam / video / synthetic sources
  trackers/          base.py (interface), tracker_mediapipe.py, tracker_color.py, tracker_skin.py,
                     tracker_synthetic.py (demo oracle), calibrate.py (trackbars)
  gestures/          rules.py, features.py, debounce.py, model_classifier.py, collect_data.py, train.py
  tracking.py        EMA, One Euro, Kalman, Lucas–Kanade flow
  surface.py         homography, ArUco / paper detection    canvas.py  stroke model, undo/redo, render, save
  ui.py              toolbar, dwell buttons, HUD, debug views
  help.py            in-app help screen (gestures, toolbar & keys, about)
  synthetic.py       kinematic hand model + renderer + scripted videos (demo, tests, benchmark)
report/              NeurIPS-format project report (LaTeX source, style file, figures)
media/               extra screenshots of the real webcam demo (others in report/figures/)
results/synthetic/   evaluation on the synthetic benchmark (exact ground truth)
results/real/        evaluation on the real webcam recording (reference = MediaPipe)
data/eval/           per-frame labels of the benchmark videos (videos omitted, see note above)
evaluate.py  record.py  setup_models.py  requirements.txt
models/ output/ tests/
```

## 6. Design decisions and defaults

* **Resolution 640×480 @ 30 fps**, mirrored (selfie) view; one hand (`mediapipe.num_hands = 1`).
* **Blur is applied inside the classical trackers**, not before MediaPipe (the CNN prefers the sharp image).
* **Default marker colour is blue** (HSV 100–130); use `--calibrate color` for any other colour (red wraps
  around hue 180 and is supported).
* **Pen-down** = index-only gesture; the toolbar region never draws.
* **Skin-tracker finger counting** maps 4 *or* 5 fingers to "palm" (the thumb–index valley is often too wide).
  Its fingertip is the hull point farthest from the palm centre *above* it (the forearm is ignored), which
  assumes a roughly upright hand.
* **Classical thresholds** (defect depth 1.2 × palm radius, angle < 95°, one-finger ratio 2.5) were tuned on
  the synthetic hand model; re-tune them in `config.py` for your camera if needed.
* Results come in two sets. `results/synthetic/` uses rendered hands with exact per-frame ground truth
  (fully reproducible); MediaPipe is out-of-domain on these rendered hands. `results/real/` uses a real webcam
  recording (`data/eval/real_normal.*`), where the reference fingertip is MediaPipe. Record more conditions
  with `record.py --condition lowlight|cluttered` and re-run `evaluate.py`.
* `--demo` defaults to an oracle tracker (`synthetic`: ground-truth landmarks + 1.5 px noise) so the gesture,
  filter and UI layers can be exercised; it is never used for accuracy numbers. The demo also runs with
  `--tracker skin`, `color` or `mediapipe`.
* Pinned versions use `opencv-contrib-python` (a dependency of `mediapipe`) instead of `opencv-python`;
  installing both breaks `cv2`.

## 7. Troubleshooting

| Problem | Fix |
|---|---|
| `Cannot open camera 0` | try `--camera 1`; close Teams/Zoom/browser tabs using the camera; on macOS grant Terminal camera access (System Settings → Privacy → Camera); on Linux check `ls /dev/video*` and that your user is in the `video` group. Use `--demo` or `--source video` to work without a camera. |
| Black / frozen window on Windows | the code uses DirectShow (`CAP_DSHOW`); if your camera needs MSMF, edit `sources.py` to `cv2.VideoCapture(index)` |
| Low FPS | use `--tracker color` or `skin` (5–10× faster than MediaPipe), `--detect-every 2/3`, or set `preprocess.resize_width` to 480 in a `--config` file; close the debug view (D) |
| Jittery cursor | `--filter oneeuro` (default) or `kalman`; lower `filters.oneeuro_min_cutoff` or `filters.ema_alpha` for more smoothing (at the cost of lag) |
| Poor lighting | `--preprocess clahe`; face a light source; re-run `--calibrate color/skin` under the actual light |
| Skin tracker grabs the background / face | `--bgsub` (keep the hand out of view for the first second), calibrate YCrCb, avoid wooden / beige backgrounds behind the hand |
| Colour tracker jumps | something else in view has the marker colour — choose a rarer colour and re-calibrate; increase `color.min_area` |
| `mediapipe` fails to install | it ships binary wheels only for some 64-bit CPython versions — check pypi.org/project/mediapipe for your OS and use a supported Python (3.12 is tested here); upgrade pip (`python -m pip install -U pip`); on Apple Silicon use a native arm64 Python. The colour and skin trackers work without MediaPipe. |
| `hand_landmarker.task missing` | run `python setup_models.py` (behind a proxy: download the URL above manually into `models/`) |
| `--gestures model` fails | train first: `python -m air_canvas.gestures.train` |
| `cv2` import errors after installing extra packages | `pip uninstall opencv-python opencv-contrib-python` then `pip install -r requirements.txt` |

## 8. Report

The project report is in `report/` (NeurIPS 2025 style). Compile it with any LaTeX distribution, or upload
the `report/` folder to Overleaf:

```bash
cd report
pdflatex air_canvas_report.tex && pdflatex air_canvas_report.tex   # twice, for cross-references
```
