# Setup and usage

This guide covers the desktop application (Python) and the browser demo (`web/`). For an overview, see [README.md](README.md).

## Prerequisites

| | Version | Notes |
|---|---|---|
| Python | 3.10–3.12 (3.12 tested; see `.python-version`) | `mediapipe` ships wheels for some CPython versions only |
| Webcam | any | optional: `--demo` and `--source video` work without one |
| Node.js | 20+ | only for the web tests |
| LaTeX | any | only to rebuild the report |

## Install

**macOS / Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt        # pinned runtime dependencies
pip install -e . --no-deps             # adds the air-canvas command
python setup_models.py                 # downloads models/hand_landmarker.task (7.8 MB)
```

**Windows (PowerShell)**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install -r requirements.txt
pip install -e . --no-deps
python setup_models.py
```

`setup_models.py` downloads the official MediaPipe HandLandmarker model from
`https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task`
into `models/` (re-download with `--force`). For development tools (pytest, Ruff) use `pip install -r requirements-dev.txt`.

## Running

```bash
air-canvas                         # webcam, MediaPipe, rule gestures, One Euro filter
air-canvas --demo                  # no webcam needed: scripted synthetic hand
air-canvas --tracker color         # coloured marker cap on your fingertip
air-canvas --tracker skin --bgsub  # bare hand, skin + convex hull (+ MOG2)
air-canvas --gestures model        # learned MLP gesture classifier
air-canvas --detect-every 3        # detector every 3rd frame, optical flow in between
air-canvas --surface               # real-surface (homography) mode
air-canvas --source video --video data/eval/synth_normal.mp4 --realtime
air-canvas --calibrate color       # HSV trackbar calibration (also: --calibrate skin)
```
`air-canvas` is installed by `pip install -e .`; `python -m air_canvas.main ...` works without installing.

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

## Data collection, training and evaluation

```bash
# 1) gesture landmarks (MediaPipe): keys 1..6 = draw, hover, erase, palm, fist, pinch; SPACE pause; Q quit
python -m air_canvas.gestures.collect_data --out data/gestures.csv
#    no webcam? generate a synthetic set instead:
python -m air_canvas.gestures.collect_data --synthetic 3000 --out data/gestures_synthetic.csv

# 2) train MLP + SVM + kNN baselines, compare with the rules, save the model
python -m air_canvas.gestures.train --data data/gestures.csv --shift-test --save mlp
#    (--save none evaluates without replacing models/gesture_clf.joblib)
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

## Tests and lint

```bash
pip install -r requirements-dev.txt
ruff check . && ruff format --check .
pytest                                          # 86 tests, no webcam or model needed
air-canvas --demo --headless --max-frames 120 --save-last demo.png
```

## Browser demo

```bash
cd web
python3 scripts/serve.py                        # http://127.0.0.1:8000 with the production headers
npm test                                        # parity and unit tests (no install needed)
npm ci && npx playwright install chromium       # once, for the end-to-end test
npm run e2e                                     # headless Chromium, fake camera
```

Press **Start camera** and allow access. The first visit downloads the MediaPipe runtime (jsDelivr) and the model (Google Cloud Storage); later visits use the browser cache. Video frames stay in the page. Without a camera you can draw with the mouse, a pen or touch. The keys are <kbd>1</kbd>–<kbd>6</kbd> for colours, then E, Z, Y, C, S and V, as in the desktop app.

If `web/tests/fixtures.json` needs regenerating after a change to the Python rules, run `python web/tests/make_fixtures.py` from the repository root.

### Deploying the browser demo

The demo is live at <https://kathan-air-canvas.vercel.app> (Vercel project `kathan-air-canvas`, Hobby plan). The project is linked to this repository, so every push to `main` redeploys it. To check a deployment, run `E2E_URL=https://kathan-air-canvas.vercel.app/ npm run e2e`.

The site is static, so no build command or environment variables are needed. On the Vercel Hobby (free) plan:

1. Import the GitHub repository in Vercel (**Add New → Project**).
2. Set **Root Directory** to `web`, with framework preset **Other**. Leave the build and output settings empty.
3. Deploy. `web/vercel.json` adds the Content Security Policy, `Permissions-Policy: camera=(self)` and other security headers. `web/.vercelignore` keeps tests and tooling out of the upload.

Any static host that serves HTTPS works too (GitHub Pages, Netlify, Render static sites); copy the headers from `vercel.json`.

## Design decisions and defaults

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

## Troubleshooting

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
| `libGLESv2.so.2` or `libEGL.so.1`: cannot open shared object file | MediaPipe needs the EGL and OpenGL ES libraries, which headless Linux servers and containers often lack: `sudo apt-get install -y libegl1 libgles2` |
| `hand_landmarker.task missing` | run `python setup_models.py` (behind a proxy: download the URL above manually into `models/`) |
| `air-canvas: command not found` | run `pip install -e . --no-deps` in the activated venv, or use `python -m air_canvas.main` |
| `--gestures model` fails | train first: `python -m air_canvas.gestures.train` |
| `cv2` import errors after installing extra packages | `pip uninstall opencv-python opencv-contrib-python` then `pip install -r requirements.txt` |
| Browser demo: camera does not start | the page must be served over `https://` or from `localhost` / `127.0.0.1`; allow the camera in the address-bar prompt; close other apps using the camera. Mouse drawing works without a camera. |
| Browser demo: stuck on "Loading the hand-tracking model" | the first visit downloads the MediaPipe runtime from cdn.jsdelivr.net and the model from storage.googleapis.com; check that ad-blockers or a firewall do not block them |

## Rebuilding the report

```bash
cd report
pdflatex air_canvas_report.tex && pdflatex air_canvas_report.tex   # twice, for cross-references
```
