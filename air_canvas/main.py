"""Command-line entry point.  Run:  python -m air_canvas.main --help"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):  # allow `python air_canvas/main.py`
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "air_canvas"

from air_canvas.config import Config  # noqa: E402


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Air Canvas - draw in the air with your finger")
    ap.add_argument("--source", choices=["webcam", "video", "demo"], default="webcam")
    ap.add_argument("--demo", action="store_true", help="shortcut for --source demo (synthetic frames, no webcam)")
    ap.add_argument("--demo-condition", choices=["normal", "lowlight", "cluttered"], default="normal")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--video", type=str, default=None)
    ap.add_argument("--loop", action="store_true", help="loop the input video")
    ap.add_argument(
        "--tracker",
        choices=["mediapipe", "color", "skin", "synthetic"],
        default=None,
        help="default: mediapipe (synthetic in --demo)",
    )
    ap.add_argument("--gestures", choices=["rules", "model"], default="rules")
    ap.add_argument("--filter", choices=["none", "ema", "oneeuro", "kalman"], default="oneeuro")
    ap.add_argument("--detect-every", type=int, default=1, help="run the detector every N frames, LK flow in between")
    ap.add_argument("--preprocess", choices=["none", "clahe"], default="none")
    ap.add_argument("--surface", action="store_true", help="homography / real-surface mode")
    ap.add_argument("--record", type=str, default=None, help="save raw input frames to this .mp4")
    ap.add_argument(
        "--record-output",
        type=str,
        default=None,
        help="save the rendered application view (UI, strokes, HUD) to this .mp4",
    )
    ap.add_argument("--pen", choices=["index", "pinch"], default=None, help="pen-down gesture")
    ap.add_argument("--view", choices=["camera", "board"], default="camera")
    ap.add_argument("--debug", action="store_true", help="start with the debug view on (toggle with D)")
    ap.add_argument("--bgsub", action="store_true", help="skin tracker: AND with MOG2 foreground mask")
    ap.add_argument("--calibrate", choices=["color", "skin"], default=None, help="open the trackbar calibration window")
    ap.add_argument("--config", type=str, default=None, help="JSON file with config overrides")
    ap.add_argument("--no-help", action="store_true", help="do not show the help overlay at start-up (toggle with H)")
    ap.add_argument("--headless", action="store_true", help="no windows (for tests / servers)")
    ap.add_argument("--max-frames", type=int, default=0, help="stop after N frames (0 = run until quit)")
    ap.add_argument("--save-last", type=str, default=None, help="write the last rendered frame to this image")
    ap.add_argument("--realtime", action="store_true", help="play video/demo input at its native fps")
    args = ap.parse_args(argv)
    if args.demo:
        args.source = "demo"
    if args.tracker is None:
        args.tracker = "synthetic" if args.source == "demo" else "mediapipe"
    return args


def build_config(args: argparse.Namespace) -> Config:
    cfg = Config()
    if args.config:
        cfg.load_overrides(args.config)
    if args.pen:
        cfg.gesture.pen_mode = args.pen
    if args.bgsub:
        cfg.skin.use_bgsub = True
    return cfg


def run_calibration(args: argparse.Namespace, cfg: Config) -> None:
    import cv2

    from air_canvas.app import build_source
    from air_canvas.preprocess import Preprocessor
    from air_canvas.trackers.calibrate import run_calibration as calib
    from air_canvas.ui import Toolbar

    src = build_source(args, cfg, Toolbar(cfg.ui, cfg.capture.width))
    pre = Preprocessor(cfg.preprocess, mirror=cfg.capture.mirror, clahe=args.preprocess == "clahe")
    frames = (f.image for f in src)
    if args.calibrate == "color":
        calib(
            frames,
            cv2.COLOR_BGR2HSV,
            ("H", "S", "V"),
            (179, 255, 255),
            cfg.color.hsv_lower,
            cfg.color.hsv_upper,
            cfg.color.calib_path,
            "colour marker (HSV)",
            pre,
        )
    else:
        calib(
            frames,
            cv2.COLOR_BGR2YCrCb,
            ("Y", "Cr", "Cb"),
            (255, 255, 255),
            cfg.skin.ycrcb_lower,
            cfg.skin.ycrcb_upper,
            cfg.skin.calib_path,
            "skin (YCrCb)",
            pre,
        )
    src.close()


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = build_config(args)
    if args.calibrate:
        run_calibration(args, cfg)
        return 0
    from air_canvas.app import AirCanvasApp

    stats = AirCanvasApp(args, cfg).run()
    print("[air-canvas] session summary:", {k: v for k, v in stats.items() if k != "actions"})
    print("[air-canvas] actions:", stats.get("actions"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
