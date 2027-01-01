"""Classical tracker B: bare hand via skin colour + convex hull / convexity defects.

Pipeline
1. Skin segmentation in YCrCb: skin chroma clusters tightly in (Cr, Cb) independent of
   luminance Y, so thresholding Cr/Cb with a loose Y range is fairly illumination-robust.
2. Optional MOG2 background subtraction (Gaussian mixture per pixel) AND-ed with the skin
   mask, to suppress static skin-coloured background (wood, walls, faces held still).
3. Morphological open/close, keep the largest contour (area > min_area).
4. Palm centre = maximum of the distance transform of the hand mask (the point farthest
   from the boundary = centre of the largest inscribed circle; its value = palm radius r).
5. Convex hull + convexity defects. A defect = deepest contour point between two hull
   points; valleys between extended fingers are deep (depth > k*r) and narrow (angle < ~90 deg).
   fingers = valid_defects + 1 (or 0/1 decided by the farthest hull point when no defect).
6. Fingertip = hull point farthest from the palm centre (above the palm, to ignore the forearm).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from ..config import DRAW, ERASE, FIST, HOVER, NONE, PALM, SkinConfig
from .base import HandObservation, Tracker
from .calibrate import load_range

FINGERS_TO_GESTURE = {0: FIST, 1: DRAW, 2: HOVER, 3: ERASE, 4: PALM, 5: PALM}


@dataclass
class HullAnalysis:
    """Result of the convex-hull finger analysis on a binary hand mask."""

    found: bool = False
    contour: np.ndarray | None = None
    hull: np.ndarray | None = None  # hull points (N, 1, 2)
    defects: list[tuple[tuple[int, int], tuple[int, int], tuple[int, int], float, float]] = field(default_factory=list)
    palm_center: tuple[int, int] | None = None
    palm_radius: float = 0.0
    fingertip: tuple[float, float] | None = None
    finger_count: int = 0


def _angle(s, e, f) -> float:
    """Angle (deg) at defect point f between the two neighbouring hull points s and e (law of cosines)."""
    a = math.dist(s, e)
    b = math.dist(s, f)
    c = math.dist(e, f)
    if b * c == 0:
        return 180.0
    return math.degrees(math.acos(max(-1.0, min(1.0, (b * b + c * c - a * a) / (2 * b * c)))))


def analyse_hand_mask(mask: np.ndarray, cfg: SkinConfig) -> HullAnalysis:
    """Count extended fingers and locate the fingertip on a binary hand mask."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return HullAnalysis()
    cnt = max(contours, key=cv2.contourArea)
    if cv2.contourArea(cnt) < cfg.min_area:
        return HullAnalysis(contour=cnt)
    out = HullAnalysis(found=True, contour=cnt)

    # --- palm centre via distance transform on the filled largest contour
    hand = np.zeros_like(mask)
    cv2.drawContours(hand, [cnt], -1, 255, -1)
    dist = cv2.distanceTransform(hand, cv2.DIST_L2, 5)
    r = float(dist.max())
    # The forearm can be as wide as the palm, so among near-maximal points take the topmost.
    ys, xs = np.where(dist >= 0.85 * r)
    i = int(np.argmin(ys))
    cx, cy = int(xs[i]), int(ys[i])
    r = float(dist[cy, cx])
    out.palm_center, out.palm_radius = (cx, cy), r

    # --- convex hull and convexity defects
    out.hull = cv2.convexHull(cnt)
    try:
        hull_idx = cv2.convexHull(cnt, returnPoints=False)
        hull_idx = np.sort(hull_idx, axis=0)  # defects need monotonic hull indices
        defects = cv2.convexityDefects(cnt, hull_idx)
    except cv2.error:
        defects = None
    valid = 0
    if defects is not None:
        for s_i, e_i, f_i, depth_fp in defects.reshape(-1, 4):  # (N,1,4) in OpenCV 4, (N,4) in 5
            s, e, f = tuple(cnt[s_i][0]), tuple(cnt[e_i][0]), tuple(cnt[f_i][0])
            depth = depth_fp / 256.0  # OpenCV stores depth as fixed-point * 256
            ang = _angle(s, e, f)
            ok = (
                depth > cfg.defect_min_depth_ratio * r
                and ang < cfg.defect_max_angle_deg
                and f[1] < cy + 0.5 * r  # finger valleys lie above / at the palm centre
            )
            if ok:
                valid += 1
                out.defects.append((s, e, f, depth, ang))

    # --- fingertip: farthest hull point above the palm (ignores the forearm below)
    hp = out.hull[:, 0, :].astype(np.float32)
    cand = hp[hp[:, 1] < cy + cfg.tip_above_palm_ratio * r]
    if len(cand) == 0:
        cand = hp
    d = np.hypot(cand[:, 0] - cx, cand[:, 1] - cy)
    j = int(np.argmax(d))
    out.fingertip = (float(cand[j, 0]), float(cand[j, 1]))
    if valid > 0:
        out.finger_count = min(5, valid + 1)
    else:
        out.finger_count = 1 if d[j] > cfg.one_finger_ratio * r else 0
    return out


class SkinTracker(Tracker):
    name = "skin"

    def __init__(self, cfg: SkinConfig) -> None:
        self.cfg = cfg
        self.lower, self.upper = cfg.ycrcb_lower, cfg.ycrcb_upper
        saved = load_range(cfg.calib_path)
        if saved:
            self.lower, self.upper = saved
        self.use_bgsub = cfg.use_bgsub
        self._bg_frames = 0
        self._bgsub = cv2.createBackgroundSubtractorMOG2(cfg.bgsub_history, cfg.bgsub_var_threshold, detectShadows=True)
        self._k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg.open_ksize, cfg.open_ksize))
        self._k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg.close_ksize, cfg.close_ksize))

    def segment(self, frame: np.ndarray) -> dict[str, np.ndarray]:
        blur = cv2.GaussianBlur(frame, (5, 5), 0)
        ycrcb = cv2.cvtColor(blur, cv2.COLOR_BGR2YCrCb)
        skin = cv2.inRange(ycrcb, np.array(self.lower, np.uint8), np.array(self.upper, np.uint8))
        masks = {"skin_mask": skin}
        if self.use_bgsub:
            # MOG2 models each pixel as a mixture of Gaussians; pixels that fit no background
            # component are foreground. Fast learning during warm-up (empty scene), then slow
            # learning so a hand that stays still is not absorbed into the background.
            warm = self._bg_frames < self.cfg.bgsub_warmup_frames
            rate = self.cfg.bgsub_warmup_rate if warm else self.cfg.bgsub_learning_rate
            fg = self._bgsub.apply(blur, learningRate=rate)
            self._bg_frames += 1
            fg = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)[1]  # drop shadows (127)
            fg = cv2.dilate(fg, self._k_close, iterations=2)
            masks["fg_mask"] = fg
            skin = cv2.bitwise_and(skin, fg)
        skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, self._k_open)
        skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, self._k_close)
        masks["hand_mask"] = skin
        return masks

    def process(self, frame: np.ndarray, timestamp_ms: int, meta: dict | None = None) -> HandObservation:
        masks = self.segment(frame)
        res = analyse_hand_mask(masks["hand_mask"], self.cfg)
        debug: dict = dict(masks)
        debug["analysis"] = res
        if not res.found:
            return HandObservation(detected=False, gesture_hint=NONE, debug=debug)
        return HandObservation(
            detected=True,
            fingertip=res.fingertip,
            finger_count=res.finger_count,
            gesture_hint=FINGERS_TO_GESTURE.get(res.finger_count, NONE),
            confidence=1.0,
            debug=debug,
        )

    def draw_debug(self, canvas: np.ndarray, obs: HandObservation) -> None:
        res: HullAnalysis | None = obs.debug.get("analysis")
        if res is None or res.contour is None:
            return
        cv2.drawContours(canvas, [res.contour], -1, (0, 255, 255), 1)
        if res.hull is not None:
            cv2.drawContours(canvas, [res.hull], -1, (255, 200, 0), 2)
        for s, e, f, _, _ in res.defects:
            cv2.line(canvas, s, f, (0, 140, 255), 1)
            cv2.line(canvas, e, f, (0, 140, 255), 1)
            cv2.circle(canvas, f, 5, (0, 0, 255), -1)
        if res.palm_center:
            cv2.circle(canvas, res.palm_center, int(res.palm_radius), (255, 0, 255), 1)
            cv2.circle(canvas, res.palm_center, 3, (255, 0, 255), -1)
        if res.fingertip:
            cv2.circle(canvas, tuple(int(v) for v in res.fingertip), 7, (0, 255, 0), 2)
        cv2.putText(
            canvas,
            f"fingers={res.finger_count}",
            (res.palm_center[0] - 40, res.palm_center[1] + 20) if res.palm_center else (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 0, 255),
            2,
        )
