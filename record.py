"""Record labelled evaluation videos for evaluate.py.

Real webcam (guided protocol, on-screen prompts):
    python record.py --condition normal      # also: lowlight, cluttered
  Writes data/eval/real_<condition>.mp4 (+ .csv with per-frame segment / gesture labels).
  Wear the coloured marker cap on your index fingertip so all trackers see the same video.

Synthetic benchmark with exact ground truth (no webcam needed):
    python record.py --synthetic
  Writes data/eval/synth_<condition>.mp4 (bare hand), synth_<condition>_marker.mp4 (marker cap)
  and synth_<condition>.csv (labels + ground-truth fingertip) for normal / lowlight / cluttered.

CSV columns: frame, t, segment, gesture, gt_x, gt_y, condition   (gt_* empty for real videos)
Segments: empty (no hand, 1-2 s), still (hold the index finger still), move_slow, move_fast, gesture_<label>.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2

from air_canvas.config import DATA_DIR, DRAW, ERASE, FIST, HOVER, NONE, PALM
from air_canvas.synthetic import SyntheticVideo, benchmark_segments

EVAL_DIR = DATA_DIR / "eval"
FIELDS = ["frame", "t", "segment", "gesture", "gt_x", "gt_y", "condition"]

# Guided protocol for real recordings: (segment, gesture label, seconds, instruction)
PROTOCOL = [
    ("empty", NONE, 2.0, "Keep your hand OUT of view (background warm-up)"),
    ("still", DRAW, 4.0, "Point with the INDEX finger and hold it STILL"),
    ("move_slow", DRAW, 5.0, "Index finger: draw slow circles"),
    ("move_fast", DRAW, 4.0, "Index finger: move FAST (zig-zag)"),
    ("gesture_draw", DRAW, 2.5, "SHOW: index finger only"),
    ("gesture_hover", HOVER, 2.5, "SHOW: index + middle (V sign)"),
    ("gesture_erase", ERASE, 2.5, "SHOW: index + middle + ring"),
    ("gesture_palm", PALM, 2.5, "SHOW: open palm (5 fingers)"),
    ("gesture_fist", FIST, 2.5, "SHOW: closed fist"),
]


def write_synthetic(out_dir: Path, conditions: list[str], fps: float = 30.0) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for cond in conditions:
        for marker in (False, True):
            vid = SyntheticVideo(benchmark_segments(), condition=cond, fps=fps, marker=marker, seed=3)
            stem = f"synth_{cond}" + ("_marker" if marker else "")
            path = out_dir / f"{stem}.mp4"
            vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, vid.size)
            rows = []
            for i in range(vid.n_frames):
                img, m = vid.frame(i)
                vw.write(img)
                rows.append(
                    [
                        i,
                        f"{m['t']:.4f}",
                        m["segment"],
                        m["gesture"],
                        *(("", "") if m["landmarks"] is None else (f"{m['tip'][0]:.2f}", f"{m['tip'][1]:.2f}")),
                        cond,
                    ]
                )
            vw.release()
            if not marker:
                with (out_dir / f"synth_{cond}.csv").open("w", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(FIELDS)
                    w.writerows(rows)
            written.append(path)
            print(f"[record] {path} ({vid.n_frames} frames)")
    return written


def draw_prompt(vis, text: str, nxt: str, progress: float) -> None:  # pragma: no cover - needs a display
    """Large instruction banner with a time bar and a preview of the next step, so the user can prepare."""
    h, w = vis.shape[:2]
    band = vis[:78]
    band[:] = (band.astype("float32") * 0.25).astype("uint8")
    cv2.putText(vis, text, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2, cv2.LINE_AA)
    cv2.rectangle(vis, (12, 46), (w - 12, 54), (90, 90, 90), -1)
    cv2.rectangle(vis, (12, 46), (12 + int((w - 24) * progress), 54), (0, 255, 255), -1)
    cv2.putText(vis, f"NEXT: {nxt}", (12, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (210, 210, 210), 1, cv2.LINE_AA)
    cv2.imshow("record", vis)


def record_webcam(args: argparse.Namespace) -> None:  # pragma: no cover - needs a camera
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    stem = args.name or f"real_{args.condition}"
    path = EVAL_DIR / f"{stem}.mp4"
    backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
    cap = cv2.VideoCapture(args.camera, backend)
    if not cap.isOpened():
        raise SystemExit(f"cannot open camera {args.camera}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    fps = args.fps
    ok, img = cap.read()
    h, w = img.shape[:2]
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    # countdown (not recorded)
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < args.countdown:
        ok, img = cap.read()
        vis = cv2.flip(img, 1)
        cv2.putText(
            vis,
            f"Recording '{args.condition}' in {int(args.countdown - (time.perf_counter() - t0)) + 1}",
            (20, 240),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 0, 255),
            3,
        )
        cv2.imshow("record", vis)
        cv2.waitKey(1)
    rows, i = [], 0
    for k, (seg, gesture, dur, text) in enumerate(PROTOCOL):
        n = int(dur * fps)
        nxt = PROTOCOL[k + 1][3] if k + 1 < len(PROTOCOL) else "done"
        for j in range(n):
            ok, img = cap.read()
            if not ok:
                break
            vw.write(img)  # raw, un-mirrored (the pipeline mirrors)
            rows.append([i, f"{i / fps:.4f}", seg, gesture, "", "", args.condition])
            draw_prompt(cv2.flip(img, 1), f"{k + 1}/{len(PROTOCOL)}  {text}", nxt, j / n)
            if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                break
            i += 1
        else:
            continue
        break
    vw.release()
    cap.release()
    cv2.destroyAllWindows()
    with (EVAL_DIR / f"{stem}.csv").open("w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(FIELDS)
        wr.writerows(rows)
    print(f"[record] wrote {path} and labels ({i} frames). NB: frame timing assumes the camera delivers {fps} fps.")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synthetic", action="store_true", help="generate the synthetic benchmark videos")
    ap.add_argument("--conditions", nargs="*", default=["normal", "lowlight", "cluttered"])
    ap.add_argument("--condition", default="normal", help="label for a webcam recording")
    ap.add_argument("--name", default=None, help="output stem for a webcam recording")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--countdown", type=float, default=3.0, help="seconds before a webcam recording starts")
    args = ap.parse_args(argv)
    if args.synthetic:
        write_synthetic(EVAL_DIR, args.conditions)
    else:
        record_webcam(args)


if __name__ == "__main__":
    main()
