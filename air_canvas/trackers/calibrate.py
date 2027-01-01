"""Interactive 3-channel range calibration with OpenCV trackbars (HSV or YCrCb).

Usage from the CLI:  python -m air_canvas.main --calibrate color   (or skin)
Keys inside the window: S = save to JSON, R = reset to defaults, Q/Esc = quit.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from pathlib import Path

import cv2
import numpy as np


def save_range(path: Path, lower, upper) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"lower": [int(v) for v in lower], "upper": [int(v) for v in upper]}, indent=2))


def load_range(path: Path) -> tuple[tuple[int, int, int], tuple[int, int, int]] | None:
    if not Path(path).exists():
        return None
    d = json.loads(Path(path).read_text())
    return tuple(d["lower"]), tuple(d["upper"])  # type: ignore[return-value]


def in_range_wrap(img3: np.ndarray, lower, upper, wrap_first: bool) -> np.ndarray:
    """cv2.inRange that supports a wrapped first channel (hue: lower > upper => red)."""
    lower, upper = np.array(lower, np.uint8), np.array(upper, np.uint8)
    if wrap_first and lower[0] > upper[0]:
        a = cv2.inRange(img3, lower, np.array([179, upper[1], upper[2]], np.uint8))
        b = cv2.inRange(img3, np.array([0, lower[1], lower[2]], np.uint8), upper)
        return cv2.bitwise_or(a, b)
    return cv2.inRange(img3, lower, upper)


def run_calibration(
    frames: Iterator[np.ndarray],
    convert: int,
    channel_names: tuple[str, str, str],
    channel_max: tuple[int, int, int],
    lower,
    upper,
    save_path: Path,
    title: str,
    preprocess: Callable[[np.ndarray], np.ndarray] | None = None,
) -> tuple[tuple, tuple]:
    """Show live mask while the user tunes six trackbars; returns the final range."""
    win = f"Calibrate {title}"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    defaults = (tuple(lower), tuple(upper))
    for i, n in enumerate(channel_names):
        cv2.createTrackbar(f"{n} min", win, int(lower[i]), channel_max[i], lambda _: None)
        cv2.createTrackbar(f"{n} max", win, int(upper[i]), channel_max[i], lambda _: None)
    lo, hi = tuple(lower), tuple(upper)
    for frame in frames:
        if preprocess:
            frame = preprocess(frame)
        lo = tuple(cv2.getTrackbarPos(f"{n} min", win) for n in channel_names)
        hi = tuple(cv2.getTrackbarPos(f"{n} max", win) for n in channel_names)
        conv = cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), convert)
        mask = in_range_wrap(conv, lo, hi, wrap_first=convert == cv2.COLOR_BGR2HSV)
        vis = np.hstack([frame, cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)])
        cv2.putText(vis, "S=save  R=reset  Q=quit", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow(win, vis)
        k = cv2.waitKey(1) & 0xFF
        if k in (ord("q"), 27):
            break
        if k == ord("s"):
            save_range(save_path, lo, hi)
            print(f"[calibrate] saved {lo}..{hi} to {save_path}")
        if k == ord("r"):
            for i, n in enumerate(channel_names):
                cv2.setTrackbarPos(f"{n} min", win, int(defaults[0][i]))
                cv2.setTrackbarPos(f"{n} max", win, int(defaults[1][i]))
    cv2.destroyWindow(win)
    return lo, hi
