# Air Canvas: Engineering Review of a Real-Time Hand-Tracking Whiteboard

**Project report** · Kathan Zula (B23CM1063), Nikhil Upadhye (B23CM1044), Team Wizinaries · January 2027
Repository: `kathanCodes/Wizinaries_CV_Project` · Course project: Computer Vision

---

## Abstract

Air Canvas turns a webcam into a virtual whiteboard. A fingertip or a coloured marker cap is tracked in real time, a hand gesture decides whether the pen is down, and the strokes are drawn over the live video or on a clean board. The project compares three trackers:

- a deep-learning hand-landmark model (MediaPipe HandLandmarker);
- a classical HSV colour-marker tracker;
- a classical YCrCb skin-segmentation tracker with convex-hull finger counting.

It also compares rule-based and learned gesture recognition and four temporal filters. The research findings are in the submitted NeurIPS-format report (`report/air_canvas_report.pdf`), and this document does not change them.

This report records a software-engineering review carried out after submission. The review found two functional defects:

1. Running the evaluation overwrote the shipped gesture model.
2. One dropped webcam frame ended the session.

It also found gaps in packaging, linting and continuous integration. All of these were fixed, and a browser version of the application was added so the project can be tried without installing anything.

Verification:

- The 86 Python tests pass, and so do the headless demo and a MediaPipe smoke test.
- The browser demo agrees with the Python gesture rules on all 600 test landmark sets, and its filter matches to within 10⁻⁹.
- An end-to-end test in headless Chromium runs under the production security policy.
- The synthetic benchmark reproduces the submitted tracking errors exactly.

## 1. Introduction

### 1.1 Background

In-air drawing is a standard first application of hand tracking. It needs low latency (strokes must follow the finger), low jitter (a still finger must not scribble), and gesture recognition that is reliable enough for the pen to lift when the user intends. Classical colour and skin pipelines are fast but fragile under changing light and busy backgrounds. CNN landmark models are robust but cost more compute and are opaque. The course project measures this trade-off on one shared pipeline.

### 1.2 Objectives

1. Audit the submitted code: inventory the features, check that they work, and list the defects.
2. Fix the defects without changing the submitted results or report.
3. Bring the repository to the level expected of production Python: packaging, linting, CI, and documentation with one shared format.
4. Make the project usable by someone with only a browser.

### 1.3 Scope

This review covers the `air_canvas` package, the `evaluate.py`, `record.py` and `setup_models.py` scripts, the tests, and the new `web/` demo. The LaTeX report, the figures and the contents of `results/` are as submitted; §6.3 re-runs the synthetic benchmark only to confirm that they are still reproducible.

## 2. System Overview

### 2.1 Architecture

```mermaid
flowchart LR
  SRC[Source<br/>webcam · video · synthetic] --> PRE[Preprocess<br/>mirror · resize · CLAHE]
  PRE --> TRK{Tracker}
  TRK --> MP[MediaPipe<br/>21 landmarks]
  TRK --> COL[HSV colour<br/>marker centroid]
  TRK --> SKN[YCrCb skin<br/>hull + defects]
  MP --> GES[Gesture<br/>rules or MLP · debounce]
  SKN --> GES
  MP --> FIL[Filter<br/>EMA · One Euro · Kalman<br/>+ Lucas–Kanade flow]
  COL --> FIL
  SKN --> FIL
  FIL --> HOM[Homography<br/>optional]
  GES --> CTL[Controller]
  HOM --> CTL
  CTL --> CAN[Stroke model<br/>undo / redo]
  CTL --> UI[Toolbar · HUD · help · debug]
```

Each box is a class behind a small interface (`trackers/base.py`, `tracking.py`). `pipeline.py` assembles them from command-line options, and `evaluate.py` uses the same module, so the measured pipeline is the one the user runs. All thresholds live in one dataclass tree (`config.py`), and `--config file.json` can override any of them.

The browser demo (`web/`) reimplements the landmark path only:

- MediaPipe runs through `@mediapipe/tasks-vision`;
- `gestures.js` ports `rules.py` and `debounce.py`;
- `filters.js` ports the One Euro filter;
- `drawing.js` is a vector stroke model with undo and redo.

### 2.2 Technology

- Python 3.10+, OpenCV 5 (contrib, including ArUco), MediaPipe Tasks 1.2, NumPy, scikit-learn, Matplotlib.
- Tests use pytest; lint and format use Ruff; CI runs on GitHub Actions.
- The web demo uses ES modules with no framework or build step, Canvas 2D, Node's built-in test runner and Playwright.

## 3. Features and Current Status

| Area | Feature | Status after review |
|---|---|---|
| Input | Webcam (DirectShow on Windows), video file with optional real-time pacing, scripted synthetic hand | ✅ Webcam now survives transient read failures (§4, F-2) |
| Trackers | MediaPipe; HSV marker with trackbar calibration; skin with MOG2 option; synthetic oracle | ✅ |
| Gestures | Distance-ratio rules (rotation- and handedness-invariant); MLP/SVM/kNN on normalised landmarks; data collection tool | ✅ Training no longer clobbered by evaluation (F-1) |
| Filtering | None, EMA, One Euro, Kalman; Lucas–Kanade flow with forward–backward check | ✅ |
| Surface | Homography from ArUco sheet, paper contour or 4 clicks; rectified view | ✅ |
| Whiteboard | Colours, sizes, eraser, undo/redo, clear, PNG export, camera and board views, dwell toolbar, help screens | ✅ |
| Evaluation | Latency, jitter/lag, accuracy CDF, flow trade-off, gesture accuracy, robustness tables and plots | ✅ Reproduced (§6.3) |
| Packaging | `pip install -e .`, `air-canvas` command | ✅ New |
| Browser | Live demo with the same rules and filter; mouse and touch fallback | ✅ New |

## 4. Issues Identified and Resolutions

| ID | Issue | Impact | Resolution |
|---|---|---|---|
| F-1 | `evaluate.py` called the training script with its default `--save mlp`, which refit the MLP on the benchmark data and overwrote `models/gesture_clf.joblib` | Every evaluation silently replaced the shipped classifier, so `--gestures model` behaved differently after evaluation | `train.py --save none` returns before refitting; `evaluate.py` passes it. Regression test added |
| F-2 | `WebcamSource` ended the stream on the first failed `cap.read()` | USB cameras often drop frames while warming up or when another app briefly takes the device, and the app then quit | Retries up to 30 consecutive failures (about 0.3 s) before giving up. Test with a fake capture that drops frames |
| P-1 | No package metadata; scripts only ran from the repository root with `python -m` | Hard to install or reuse | `pyproject.toml` (version 1.1.0, ranged dependencies, dev extra) with an `air-canvas` console script |
| P-2 | `pytest` was listed as a runtime requirement | End users installed test tooling | Moved to `requirements-dev.txt` |
| P-3 | No linter or formatter; unused imports, assigned lambdas, implicit `zip` truncation | Style drift; silent bugs when sequences differ in length | Ruff with a documented rule set (E, F, W, I, B, UP, SIM), applied to the whole codebase |
| P-4 | No CI | Regressions would go unnoticed | GitHub Actions: lint, tests, headless demo, MediaPipe model download and tracker smoke test, web parity and end-to-end tests |
| P-5 | `.gitignore` did not cover generated videos, live recordings, calibration files or build metadata | Large binaries and personal data could be committed by accident | Ignore rules added for `media/*.mp4`, `data/live/`, `data/eval/*.mp4`, `data/*_calib.json`, egg-info and caches |
| P-6 | No way to try the project without a Python and MediaPipe install | High barrier for reviewers and recruiters | Browser demo (§5) |

No secrets were found in the repository. The real recordings and screenshots show one of the authors, who consented to their use (report, Appendix).

## 5. Industry Expectations and Improvements Implemented

| Expectation | Implementation |
|---|---|
| Reproducible install | Pinned `requirements.txt`, ranged `pyproject.toml`, `.python-version` (3.12) |
| One-command entry point | `air-canvas` console script; `python -m air_canvas.main` still works |
| Consistent style | Ruff lint and format in CI; `.editorconfig` |
| Automated verification | CI on every push and pull request (§6) |
| Side-effect-free evaluation | `evaluate.py` is read-only with respect to `models/` (F-1) |
| Fault tolerance at I/O boundaries | Webcam retry policy (F-2) |
| Accessible demo | Static browser demo, nothing to install; keyboard shortcuts, ARIA roles and labels, visible focus, `prefers-reduced-motion` |
| Privacy by design | Frames are processed in the page and never uploaded. The CSP limits network access to the model and runtime hosts; `Permissions-Policy` allows the camera on the same origin only |
| Security headers | `Content-Security-Policy` (no inline scripts, `frame-ancestors 'none'`), `Referrer-Policy: no-referrer`, `X-Content-Type-Options: nosniff` |
| Cross-language consistency | The browser gesture rules and filter are tested against fixtures generated by the Python implementation |

**Browser demo design.** The demo runs MediaPipe's HandLandmarker in VIDEO mode on the GPU delegate, falling back to the CPU. The display is mirrored like a selfie camera, which leaves the distance-based gesture rules unchanged. Each frame's index-fingertip position is smoothed by the One Euro filter with the desktop defaults (1.2 Hz minimum cutoff, β = 0.015). The toolbar is overlaid on the video, so hovering over a button for 0.4 s presses it, as in the desktop app. Holding an open palm for 1 s clears the canvas, and undo restores it. Strokes are stored as vectors, which makes undo, redo and re-rendering exact. The colour-marker and skin trackers, optical flow, the learned classifier and real-surface mode are desktop-only for now (§8).

## 6. Testing and Evaluation

### 6.1 Method

- **Unit and integration tests (pytest).** The pipeline is fed rendered synthetic hands and drawn hand masks, so no camera is needed and every assertion is deterministic.
- **System test.** `air-canvas --demo --headless` runs the complete application loop on a scripted synthetic hand.
- **Model smoke test.** The real MediaPipe model is downloaded and run on the demo video, so API changes in MediaPipe are caught.
- **Parity tests (Node).** `web/tests/make_fixtures.py` draws 600 synthetic landmark sets from the gesture-dataset generator (variation 1.1, noise 0.05). Each set is placed on a 640 × 480 canvas and labelled by the Python rules. It also records a noisy One Euro trace. The JavaScript port must match both.
- **End-to-end test (Playwright).** Headless Chromium with a fake camera loads the page from a server that sends the production headers, starts the camera and loads the MediaPipe runtime. It then drives the same `handleHand` code path as the tracker with fixture landmarks.
- **Benchmark reproduction.** `record.py` regenerated the synthetic benchmark videos into a scratch directory, and `evaluate.py --save none` was run on them.

### 6.2 Coverage

| Suite | Tests | What is covered |
|---|---|---|
| `tests/test_gestures.py` | rules, features, debounce, training | Fingers-up rules for left and right hands and rotations, normalisation, debouncer, classifier training, `--save none` |
| `tests/test_tracking.py` | filters, flow | EMA, One Euro and Kalman behaviour, Lucas–Kanade tracking and forward–backward rejection |
| `tests/test_vision.py` | trackers, surface | Convexity-defect finger counting, colour tracker, homography, ArUco detection |
| `tests/test_app.py` | controller, UI, loop | Stroke model and undo/redo, controller actions, help overlay, full demo loop with three tracker/filter combinations, dropped webcam frames |
| **Total (pytest)** | **86** | |
| `web/tests/parity.test.mjs` | 3 | 600/600 gesture labels, One Euro within 10⁻⁹, debouncer |
| `web/tests/drawing.test.mjs` | 2 | Stroke commit and jitter threshold; undo and redo over strokes and clear |
| `web/tests/e2e.mjs` | 1 scenario, 9 assertions | Mouse draw, undo, redo, model load under the CSP, hand draw, dwell colour selection, palm clear, undo of the clear, no console errors |

### 6.3 Results

| Check | Result |
|---|---|
| `ruff check .` / `ruff format --check .` | Clean (39 files) |
| `pytest` | **86 passed** (84 before the review, plus 2 regression tests) |
| Headless demo, 60 frames | 60/60 frames tracked, about 107 fps wall-clock on the build machine |
| MediaPipe smoke test | Model downloaded and tracker ran without error |
| Web parity and unit tests | 5/5 passed; gesture labels agree on 600/600 landmark sets |
| Web end-to-end | All checks passed; no console errors under the production CSP |
| Synthetic benchmark reproduction | Tracking errors identical to `results/synthetic/summary.md`; gesture metrics match |

For reference, the headline results of the submitted report are:

| Metric (from `results/`) | MediaPipe | Colour | Skin |
|---|---|---|---|
| Detection time per frame (synthetic) | 10.96 ms | 1.25 ms | 2.92 ms |
| Median fingertip error, synthetic (ground truth) | 99.1 px (out of domain) | 0.95 px | 4.88 px |
| Gesture accuracy, real webcam video | 82.9 % | n/a | 6.1 % (29.0 % with MOG2) |

On the synthetic landmark gesture set, the rules reach 100 % accuracy, against 99.9 % for the MLP. Under the distribution shift test the rules reach 97.4 %, against 90.8 % for the MLP, 92.8 % for the SVM and 95.2 % for kNN. This supports the report's choice of rules as the default.

## 7. Deployment

The desktop application needs direct access to the camera and to OS windows, so no web host can run it; it is installed locally (SETUP.md).

The browser demo is a static site of about 27 kB. The MediaPipe runtime and the 7.8 MB model are fetched from public CDNs and then cached by the browser. It needs no build step and no server-side code, so it fits the Vercel Hobby (free) plan. It is deployed at <https://air-canvas-demo-alpha.vercel.app> (project `air-canvas-demo`). After deployment, every served file was compared with the repository by SHA-1 (all identical), the security headers of §5 were confirmed on the live responses, and the end-to-end test passed against the live URL. Once the GitHub repository exists, connecting it to the Vercel project (root directory `web`) will redeploy on every push.

## 8. Limitations and Future Work

- **Real-video evaluation is narrow.** There is one participant, one condition (normal light), and MediaPipe serves as the reference for the other trackers. More participants and the low-light and clutter conditions would make the comparison stronger.
- **MediaPipe on synthetic hands is out of domain.** Its synthetic-benchmark error reflects the renderer, not the model; the real-video numbers are the ones to compare.
- **Browser feature gap.** The learned classifier could run in the browser through ONNX Runtime Web. The colour tracker is cheap to port with Canvas pixel access; the skin tracker and optical flow would need OpenCV.js.
- **No touch detection in surface mode.** The pen state still comes from the gesture; depth or shadow cues could detect contact with the surface.
- **The thresholds were tuned on the synthetic hand model.** Per-user calibration of the rule ratios would help people whose hand proportions differ.

## References

1. F. Zhang, V. Bazarevsky, A. Vakunov, et al. "MediaPipe Hands: On-device Real-time Hand Tracking." *CVPR Workshop on Computer Vision for AR/VR*, 2020.
2. G. Casiez, N. Roussel, D. Vogel. "1 € Filter: A Simple Speed-based Low-pass Filter for Noisy Input in Interactive Systems." *CHI*, 2012.
3. B. D. Lucas, T. Kanade. "An Iterative Image Registration Technique with an Application to Stereo Vision." *IJCAI*, 1981.
4. Z. Kalal, K. Mikolajczyk, J. Matas. "Forward-Backward Error: Automatic Detection of Tracking Failures." *ICPR*, 2010.
5. Z. Zivkovic. "Improved Adaptive Gaussian Mixture Model for Background Subtraction." *ICPR*, 2004.
6. S. Garrido-Jurado, R. Muñoz-Salinas, F. J. Madrid-Cuevas, M. J. Marín-Jiménez. "Automatic Generation and Detection of Highly Reliable Fiducial Markers under Occlusion." *Pattern Recognition* 47(6), 2014.
7. R. E. Kalman. "A New Approach to Linear Filtering and Prediction Problems." *Journal of Basic Engineering* 82(1), 1960.
8. Google. *MediaPipe Tasks: Hand Landmarker for Web.* https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker/web_js
9. Team Wizinaries. *Air Canvas: A Real-Time Virtual Whiteboard Using Hand Tracking — Classical versus Deep Learning Vision Pipelines.* Course report, 2026 (`report/air_canvas_report.pdf`).
