"""Classical tracker A: coloured marker (e.g. a blue pen cap on the index finger).

Pipeline: Gaussian blur -> BGR->HSV -> inRange threshold -> morphological opening (removes
speckles) -> closing (fills holes) -> largest external contour with area > min_area ->
pen tip = contour centroid (image moments) or topmost contour point.
The pen is "down" whenever the marker is visible.
"""

from __future__ import annotations

import cv2
import numpy as np

from ..config import DRAW, NONE, ColorConfig
from .base import HandObservation, Tracker
from .calibrate import in_range_wrap, load_range


class ColorTracker(Tracker):
    name = "color"

    def __init__(self, cfg: ColorConfig) -> None:
        self.cfg = cfg
        self.lower, self.upper = cfg.hsv_lower, cfg.hsv_upper
        saved = load_range(cfg.calib_path)
        if saved:
            self.lower, self.upper = saved
        self._k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg.open_ksize, cfg.open_ksize))
        self._k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg.close_ksize, cfg.close_ksize))

    def segment(self, frame: np.ndarray) -> np.ndarray:
        """Binary marker mask (uint8 0/255)."""
        blur = cv2.GaussianBlur(frame, (5, 5), 0)
        # HSV separates chromaticity (H, S) from brightness (V), so one hue interval
        # captures the marker under varying illumination better than a BGR box.
        hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
        mask = in_range_wrap(hsv, self.lower, self.upper, wrap_first=True)
        # Opening = erosion then dilation: deletes blobs smaller than the kernel.
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._k_open)
        # Closing = dilation then erosion: fills small holes / gaps inside the marker.
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._k_close)
        return mask

    def process(self, frame: np.ndarray, timestamp_ms: int, meta: dict | None = None) -> HandObservation:
        mask = self.segment(frame)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        debug = {"hsv_mask": mask}
        if not contours:
            return HandObservation(detected=False, gesture_hint=NONE, debug=debug)
        cnt = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(cnt)
        debug["contour"] = cnt
        if area < self.cfg.min_area:  # reject noise blobs
            return HandObservation(detected=False, gesture_hint=NONE, debug=debug)
        if self.cfg.tip_mode == "top":
            tip = tuple(float(v) for v in cnt[cnt[:, :, 1].argmin()][0])
        else:
            # Centroid from spatial moments: (m10/m00, m01/m00).
            m = cv2.moments(cnt)
            tip = (m["m10"] / m["m00"], m["m01"] / m["m00"])
        return HandObservation(
            detected=True,
            fingertip=tip,
            gesture_hint=DRAW,
            finger_count=None,
            confidence=min(1.0, area / (4 * self.cfg.min_area)),
            debug=debug,
        )

    def draw_debug(self, canvas: np.ndarray, obs: HandObservation) -> None:
        cnt = obs.debug.get("contour")
        if cnt is not None:
            cv2.drawContours(canvas, [cnt], -1, (0, 255, 255), 2)
        if obs.fingertip:
            cv2.drawMarker(canvas, tuple(int(v) for v in obs.fingertip), (0, 0, 255), cv2.MARKER_CROSS, 16, 2)
