# Air Canvas: a real-time virtual whiteboard using hand tracking

[![CI](https://github.com/kathanCodes/Wizinaries_CV_Project/actions/workflows/ci.yml/badge.svg)](https://github.com/kathanCodes/Wizinaries_CV_Project/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776ab)
![OpenCV 5](https://img.shields.io/badge/OpenCV-5.0-5c3ee8)
![MediaPipe](https://img.shields.io/badge/MediaPipe-HandLandmarker-0097a7)
![Ruff](https://img.shields.io/badge/lint-ruff-d7ff64)
[![Live demo](https://img.shields.io/badge/demo-live-38bdf8)](https://kathan-air-canvas.vercel.app)

Draw in the air with your index finger, or with a coloured marker cap, in front of a webcam, and the strokes appear live on a virtual whiteboard. This is a Computer Vision course project by **Team Wizinaries**, so the focus is the vision pipeline. It has:

- three interchangeable trackers: MediaPipe CNN, an HSV colour marker, and YCrCb skin segmentation with a convex hull;
- rule-based and learned gesture recognition;
- four temporal filters;
- Lucas–Kanade optical flow between detections;
- a homography "real surface" mode.

Every stage can be swapped from the command line, and `evaluate.py` measures each one.

```
capture → preprocess → hand/pen detection → fingertip → gesture (+debounce) → temporal filter
        → (optional) homography → stroke model → rendering
```

![Air Canvas live session](report/figures/real_clear.png)

> **About this version (1.1).** The submitted code, report and results are unchanged; `main` holds the project exactly as submitted. This branch does the following:
> - fixes an evaluation side effect that overwrote the shipped gesture model;
> - makes the webcam source tolerate dropped frames;
> - makes the project an installable package with an `air-canvas` command;
> - adds linting and CI;
> - adds a **browser demo** (`web/`) that runs the MediaPipe tracker, the gesture rules and the One Euro filter without any install.
>
> See [docs/REPORT.md](docs/REPORT.md) for the review.

### Results at a glance

Full analysis: [report/air_canvas_report.pdf](report/air_canvas_report.pdf).

| | MediaPipe (deep) | Colour marker | Skin + convex hull |
|---|---|---|---|
| Detection time per frame | 11.0 ms | 1.3 ms | 2.9 ms |
| Median fingertip error, synthetic video | out of domain | **0.95 px** | 4.9 px |
| Gesture accuracy, real webcam video | **82.9 %** | n/a (no gestures) | 6.1 % (29.0 % with MOG2) |

The live app runs at the camera's 30 fps on a laptop CPU.

## Features

| Feature | Details | Status |
|---------|---------|--------|
| Trackers | MediaPipe HandLandmarker (21 landmarks), HSV colour marker, YCrCb skin + convex hull + convexity defects (optional MOG2), synthetic oracle for the demo | ✅ |
| Gestures | Distance-ratio rules (rotation- and handedness-invariant) or a learned MLP/SVM/kNN on normalised landmarks; 4-frame debounce | ✅ |
| Smoothing | None, EMA, One Euro, constant-velocity Kalman | ✅ |
| Optical flow | `--detect-every N`: pyramidal Lucas–Kanade with a forward–backward check between detections | ✅ |
| Real-surface mode | Homography from an ArUco sheet, a sheet of paper or four clicked corners; rectified board view | ✅ |
| Whiteboard | 6 colours, 3 brush sizes, eraser, undo/redo, clear, PNG export, camera or board view, dwell-to-click toolbar, in-app help | ✅ |
| Evaluation | `evaluate.py`: latency, jitter/lag, accuracy, flow trade-off, gesture accuracy, robustness (low light, clutter, CLAHE) | ✅ |
| Synthetic benchmark | Kinematic hand model and renderer with exact ground truth (`record.py --synthetic`) | ✅ |
| Browser demo | `web/`: MediaPipe tasks-vision in the browser, the same gesture rules and One Euro filter, no upload | ✅ new |
| Packaging and CI | `pip install -e .` gives an `air-canvas` command; Ruff, pytest, a headless demo and a browser end-to-end test run in GitHub Actions | ✅ new |

### Gestures

| Gesture | Action |
|---|---|
| ☝ index only | **Draw** (pen down) |
| ✌ index + middle | **Hover / select**: cursor only; hold 0.4 s on a toolbar button to press it |
| 🤟 index + middle + ring | **Erase** |
| 🖐 open palm, held 1 s | **Clear** (undoable) |
| ✊ fist / no hand | **Idle**: ends the current stroke |
| 👌 thumb–index pinch | Alternative pen-down mode (`--pen pinch`) |

## Tech stack

Python 3.10+ · OpenCV 5 (contrib) · MediaPipe Tasks · NumPy · scikit-learn · Matplotlib · pytest · Ruff · GitHub Actions. The browser demo uses plain ES modules, `@mediapipe/tasks-vision` 1.5.0, Canvas 2D, Node's test runner and Playwright.

## Architecture

```mermaid
flowchart LR
  SRC[sources.py<br/>webcam / video / synthetic] --> PRE[preprocess.py<br/>mirror, resize, CLAHE]
  PRE --> TRK{trackers/}
  TRK -->|21 landmarks| G[gestures/<br/>rules or MLP + debounce]
  TRK -->|fingertip| F[tracking.py<br/>EMA / One Euro / Kalman<br/>+ Lucas–Kanade flow]
  G --> APP[app.py controller]
  F --> H[surface.py<br/>homography]
  H --> APP
  APP --> CAN[canvas.py<br/>strokes, undo/redo]
  APP --> UI[ui.py + help.py<br/>toolbar, HUD, debug]
  PIPE[pipeline.py] -.shared with.-> EVAL[evaluate.py]
  subgraph web [web/: browser demo]
    MP[tasks-vision<br/>HandLandmarker] --> GJ[gestures.js] --> FJ[filters.js] --> DJ[drawing.js]
  end
```

`pipeline.py` is shared by the app and `evaluate.py`, so the measured pipeline is the one that runs live. The browser demo ports `rules.py`, `debounce.py` and the One Euro filter line by line, and a parity test checks it against the Python output.

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate     # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt && pip install -e . --no-deps
python setup_models.py                                  # MediaPipe model (7.8 MB)
air-canvas --demo                                       # no webcam needed: scripted synthetic hand
air-canvas                                              # webcam, MediaPipe, rule gestures, One Euro
```

To try it without installing anything, open the **[live browser demo](https://kathan-air-canvas.vercel.app)**. To run the demo locally instead, run `cd web && python3 scripts/serve.py` and open <http://127.0.0.1:8000>.

[SETUP.md](SETUP.md) lists every command-line option and key, and covers real-surface mode, data collection, training, evaluation and troubleshooting.

## Project structure

```
air_canvas/
  main.py            argparse entry point               app.py       controller, main loop, rendering
  config.py          every threshold and parameter      pipeline.py  swappable vision pipeline (shared with evaluate.py)
  preprocess.py      mirror, resize, blur, CLAHE        sources.py   webcam / video / synthetic sources
  trackers/          base.py, tracker_mediapipe.py, tracker_color.py, tracker_skin.py,
                     tracker_synthetic.py (demo oracle), calibrate.py (trackbars)
  gestures/          rules.py, features.py, debounce.py, model_classifier.py, collect_data.py, train.py
  tracking.py        EMA, One Euro, Kalman, Lucas–Kanade   surface.py  homography, ArUco / paper detection
  canvas.py          stroke model, undo/redo, save        ui.py, help.py  toolbar, HUD, debug views, help
  synthetic.py       kinematic hand model, renderer, scripted videos
web/                 browser demo: index.html, src/*.js, tests/, vercel.json, scripts/serve.py
report/              NeurIPS-format project report (LaTeX, PDF, figures), as submitted
results/             synthetic/ (exact ground truth) and real/ (reference = MediaPipe) evaluations
data/eval/           per-frame labels of the benchmark videos
docs/                REPORT.md (engineering review), screenshots/
tests/               86 pytest tests
evaluate.py  record.py  setup_models.py  pyproject.toml  requirements*.txt  ruff.toml
```

## Testing

```bash
pip install -r requirements-dev.txt
ruff check . && ruff format --check .
pytest                                   # 86 tests, no webcam needed
air-canvas --demo --headless --max-frames 120
cd web && npm test                       # gesture parity (600 cases), One Euro, stroke model
cd web && npm ci && npx playwright install chromium && npm run e2e    # browser end to end
```

The Python tests cover:

- the fingers-up rules for left and right hands, normalisation and the debouncer;
- the EMA, One Euro and Kalman filters, optical flow, homography and ArUco detection;
- convexity-defect finger counting, the colour tracker, the stroke model and the controller;
- the help overlay and the full `--demo` loop.

The browser end-to-end test runs in headless Chromium with a fake camera and the production Content Security Policy. It loads the MediaPipe runtime, then feeds landmark sets through the tracker code path to check drawing, dwell selection, palm clear and undo.

![Browser demo under test](docs/screenshots/web_demo.png)

## Deployment

The desktop app needs local camera and window access, so it is not hosted. The **browser demo** is a static site that needs no build step and no backend: video frames are processed on the visitor's device and never uploaded. It is live on the Vercel Hobby (free) plan at **<https://kathan-air-canvas.vercel.app>**; `web/vercel.json` sets the CSP and `Permissions-Policy: camera=(self)` headers. The end-to-end test also runs against the live site (`E2E_URL=… npm run e2e`). See [SETUP.md](SETUP.md#deploying-the-browser-demo).

## Roadmap

- Port the learned gesture classifier to the browser (ONNX Runtime Web), and add the colour-marker tracker there.
- Two-hand mode (one hand draws, the other picks tools).
- Record more real conditions (low light, clutter, several participants) to widen the real-video evaluation.

## Documentation

- [SETUP.md](SETUP.md): install, every option and key, real-surface mode, training, evaluation, web demo, troubleshooting
- [docs/REPORT.md](docs/REPORT.md) ([PDF](docs/REPORT.pdf)): engineering review: features, issues and fixes, industry expectations, testing
- [report/air_canvas_report.pdf](report/air_canvas_report.pdf): the submitted NeurIPS-format research report

## Licence

This is a course project. No open-source licence is granted, so all rights are reserved by the authors. The real recordings and screenshots show one of the authors, who consented to their use.

## Authors

Team Wizinaries: Kathan Zula (B23CM1063) · Nikhil Upadhye (B23CM1044)
GitHub [@kathanCodes](https://github.com/kathanCodes)
