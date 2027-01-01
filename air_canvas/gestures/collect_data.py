"""Record labelled hand-landmark samples for the learned gesture classifier.

Webcam:   python -m air_canvas.gestures.collect_data --out data/gestures.csv
          keys 1..6 = start recording class (draw, hover, erase, palm, fist, pinch),
          SPACE = pause, Q = quit. Samples are appended to the CSV while a class is active.
Synthetic: python -m air_canvas.gestures.collect_data --synthetic 3000 --out data/gestures_synthetic.csv

Raw pixel landmarks (x, y, z for 21 points) are stored, *not* features, so the
normalisation can be changed later without re-recording.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from ..config import DATA_DIR, GESTURE_CLASSES, Config

HEADER = ["label", "handedness", "source"] + [f"{a}{i}" for i in range(21) for a in ("x", "y", "z")]


def append_rows(path: Path, rows: list[list]) -> None:
    new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(HEADER)
        w.writerows(rows)


def row(label: str, handedness: str, source: str, lm: np.ndarray) -> list:
    return [label, handedness, source] + [f"{v:.3f}" for v in np.asarray(lm, float)[:, :3].ravel()]


def load_dataset(paths: list[Path]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns landmarks (N, 21, 3), labels (N,), handedness (N,)."""
    import pandas as pd

    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    lm = df[[c for c in HEADER[3:]]].to_numpy(np.float64).reshape(-1, 21, 3)
    return lm, df["label"].to_numpy(str), df["handedness"].fillna("Right").to_numpy(str)


def synthesize(n: int, out: Path, variation: float = 0.8, noise: float = 0.03, seed: int = 0) -> Path:
    """Generate a balanced synthetic landmark dataset (both hands, random pose / scale)."""
    from ..synthetic import make_hand

    rng = np.random.default_rng(seed)
    rows = []
    for k in range(n):
        g = GESTURE_CLASSES[k % len(GESTURE_CLASSES)]
        hd = "Left" if rng.random() < 0.5 else "Right"
        lm = make_hand(
            g,
            rng,
            wrist=(rng.uniform(150, 490), rng.uniform(250, 420)),
            palm_px=90,
            angle_deg=rng.uniform(-30, 30),
            handedness=hd,
            variation=variation,
            noise=noise,
        )
        rows.append(row(g, hd, "synthetic", lm))
    if out.exists():
        out.unlink()
    append_rows(out, rows)
    return out


def record(args: argparse.Namespace) -> None:  # pragma: no cover - needs a camera
    import cv2

    from ..pipeline import VisionPipeline
    from ..sources import VideoSource, WebcamSource
    from ..trackers.tracker_mediapipe import draw_landmarks

    cfg = Config()
    src = VideoSource(args.video) if args.video else WebcamSource(args.camera, 640, 480, 30)
    pipe = VisionPipeline(cfg, "mediapipe", "rules", "none")
    active, buf, counts = None, [], {g: 0 for g in GESTURE_CLASSES}
    out = Path(args.out)
    for fr in src:
        res = pipe.process(fr.image, fr.t)
        vis = res.frame.copy()
        if res.obs.landmarks is not None:
            draw_landmarks(vis, res.obs.landmarks)
            if active and fr.index % args.every == 0:
                buf.append(row(active, res.obs.handedness or "Right", "webcam", res.obs.landmarks))
                counts[active] += 1
        if len(buf) >= 50:
            append_rows(out, buf)
            buf = []
        y = 24
        for i, g in enumerate(GESTURE_CLASSES):
            txt = f"{i + 1}:{g} {counts[g]}" + ("  <REC>" if g == active else "")
            cv2.putText(
                vis, txt, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255) if g == active else (0, 255, 0), 2
            )
            y += 24
        cv2.putText(
            vis, "1-6 record class, SPACE pause, Q quit", (10, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2
        )
        cv2.imshow("collect gestures", vis)
        k = cv2.waitKey(1) & 0xFF
        if k in (ord("q"), 27):
            break
        if k == ord(" "):
            active = None
        if ord("1") <= k < ord("1") + len(GESTURE_CLASSES):
            active = GESTURE_CLASSES[k - ord("1")]
    if buf:
        append_rows(out, buf)
    src.close()
    pipe.close()
    cv2.destroyAllWindows()
    print("[collect] samples per class:", counts, "->", out)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(DATA_DIR / "gestures.csv"))
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--video", default=None, help="collect from a video instead of the webcam")
    ap.add_argument("--every", type=int, default=2, help="keep every N-th frame (less correlated samples)")
    ap.add_argument("--synthetic", type=int, default=0, help="generate N synthetic samples instead of recording")
    ap.add_argument("--variation", type=float, default=0.8)
    ap.add_argument("--noise", type=float, default=0.03)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    if args.synthetic:
        p = synthesize(args.synthetic, Path(args.out), args.variation, args.noise, args.seed)
        print(f"[collect] wrote {args.synthetic} synthetic samples to {p}")
    else:
        record(args)


if __name__ == "__main__":
    main()
