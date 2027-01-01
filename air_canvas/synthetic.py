"""Synthetic hands: a 2.5-D kinematic hand model, an image renderer and scripted videos.

Used for (a) ``--demo`` mode without a webcam, (b) unit-test fixtures, (c) a synthetic
gesture dataset when no real data has been collected yet and (d) a reproducible benchmark
with exact ground truth. Synthetic results are clearly labelled as such in the report;
real recordings (record.py) should be used for the final numbers.

Coordinates: palm units with the wrist at the origin, image y pointing down, right hand,
palm facing the camera in the *mirrored* (selfie) view, so the thumb is on the -x side.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import cv2
import numpy as np

from .config import DRAW, ERASE, FIST, HOVER, NONE, PALM, PINCH

# MCP position, segment lengths and spread angle (deg, + = towards pinky) per finger.
_FINGERS = {
    "index": ((-0.32, -0.95), (0.42, 0.25, 0.21), -8.0),
    "middle": ((0.00, -1.00), (0.47, 0.29, 0.22), 0.0),
    "ring": ((0.28, -0.94), (0.44, 0.27, 0.21), 7.0),
    "pinky": ((0.52, -0.82), (0.34, 0.21, 0.19), 16.0),
}
_FLEX = (75.0, 100.0, 70.0)  # joint flexion (deg) at curl = 1
_THUMB_CMC = (-0.28, -0.20)
_THUMB_LEN = (0.33, 0.30, 0.26)

# Finger curls (thumb, index, middle, ring, pinky); 0 = straight, 1 = fully curled.
GESTURE_CURLS: dict[str, tuple[float, ...]] = {
    DRAW: (1.0, 0.0, 1.0, 1.0, 1.0),
    HOVER: (1.0, 0.0, 0.0, 1.0, 1.0),
    ERASE: (1.0, 0.0, 0.0, 0.0, 1.0),
    PALM: (0.0, 0.0, 0.0, 0.0, 0.0),
    FIST: (1.0, 1.0, 1.0, 1.0, 1.0),
    PINCH: (0.0, 0.35, 0.1, 0.1, 0.1),
}

SKIN_BGR = (105, 150, 205)
MARKER_BGR = (200, 80, 20)  # blue cap -> HSV hue ~110, inside the default colour range


def _finger_chain(mcp, lengths, spread_deg, curl) -> list[tuple[float, float, float]]:
    """Forward kinematics of a planar finger that flexes towards the camera (-z)."""
    d = np.array([math.sin(math.radians(spread_deg)), -math.cos(math.radians(spread_deg))])
    pts, p, z, phi = [], np.array(mcp, float), 0.0, 0.0
    for L, flex in zip(lengths, _FLEX, strict=False):
        phi += math.radians(flex * curl)
        p = p + d * L * math.cos(phi)
        z -= L * math.sin(phi)
        pts.append((p[0], p[1], z))
    return pts


def hand_pose(curls: tuple[float, ...], pinch: bool = False) -> np.ndarray:
    """21x3 landmarks in palm units for the given finger curls."""
    lm = np.zeros((21, 3), dtype=np.float64)
    for i, name in enumerate(("index", "middle", "ring", "pinky")):
        mcp, lens, spread = _FINGERS[name]
        base = 5 + 4 * i
        lm[base] = (*mcp, 0.0)
        lm[base + 1 : base + 4] = _finger_chain(mcp, lens, spread, curls[i + 1])
    lm[1] = (*_THUMB_CMC, 0.0)
    if pinch:
        # Thumb tip meets the index tip; MCP/IP on a bulged path towards it.
        tip = lm[8, :2] + np.array([-0.03, 0.05])
        cmc = np.array(_THUMB_CMC)
        perp = np.array([-(tip - cmc)[1], (tip - cmc)[0]])
        perp = -perp / (np.linalg.norm(perp) + 1e-9)  # bulge away from the palm
        for k, t in ((2, 0.4), (3, 0.72)):
            lm[k, :2] = cmc + (tip - cmc) * t + perp * 0.18 * math.sin(math.pi * t)
            lm[k, 2] = -0.1
        lm[4] = (*tip, -0.2)
    else:
        c = curls[0]
        ang = -55.0 + 90.0 * c  # extended points out (-x, up); folded points across the palm
        flex_t = (20.0 * c, 40.0 * c, 40.0 * c)
        d = np.array([math.sin(math.radians(ang)), -math.cos(math.radians(ang))])
        p, z, phi = np.array(_THUMB_CMC), 0.0, 0.0
        for k, (L, f) in enumerate(zip(_THUMB_LEN, flex_t, strict=False)):
            phi += math.radians(f)
            p = p + d * L * math.cos(phi)
            z -= L * math.sin(phi)
            lm[2 + k] = (p[0], p[1], z)
    return lm


def make_hand(
    gesture: str,
    rng: np.random.Generator | None = None,
    *,
    tip: tuple[float, float] | None = None,
    wrist: tuple[float, float] | None = None,
    palm_px: float = 90.0,
    angle_deg: float = 0.0,
    handedness: str = "Right",
    variation: float = 0.0,
    noise: float = 0.0,
) -> np.ndarray:
    """Return 21x3 *pixel* landmarks of a hand making ``gesture``.

    ``variation`` (0..1) randomises curls, thumb, rotation, foreshortening and scale (dataset
    generation); ``noise`` adds Gaussian landmark noise in palm units.
    """
    rng = rng or np.random.default_rng()
    curls = list(GESTURE_CURLS[gesture])
    if variation > 0:
        for i in range(1, 5):
            if curls[i] <= 0.4:
                curls[i] = float(np.clip(curls[i] + rng.normal(0, 0.12 * variation), 0, 0.45))
            else:
                curls[i] = float(np.clip(curls[i] - abs(rng.normal(0, 0.18 * variation)), 0.62, 1))
        if gesture in (DRAW, HOVER, ERASE, FIST):
            curls[0] = float(rng.uniform(0.55, 1.0)) if rng.random() > 0.25 * variation else float(rng.uniform(0, 0.3))
            if gesture == FIST:
                curls[0] = float(rng.uniform(0.7, 1.0))
        elif gesture == PALM:
            curls[0] = float(rng.uniform(0, 0.25 * variation))
        angle_deg += rng.normal(0, 22 * variation)
        palm_px *= rng.uniform(1 - 0.35 * variation, 1 + 0.35 * variation)
    lm = hand_pose(tuple(curls), pinch=gesture == PINCH)
    if variation > 0:
        lm[:, 0] *= rng.uniform(1 - 0.3 * variation, 1.0)  # yaw foreshortening
    if noise > 0:
        lm += rng.normal(0, noise, lm.shape)
    if handedness == "Left":
        lm[:, 0] *= -1
    a = math.radians(angle_deg)
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    xy = (lm[:, :2] @ R.T) * palm_px
    if tip is not None:
        xy += np.asarray(tip, float) - xy[8]
    elif wrist is not None:
        xy += np.asarray(wrist, float)
    out = np.zeros((21, 3))
    out[:, :2] = xy
    out[:, 2] = lm[:, 2] * palm_px
    return out


# ----------------------------------------------------------------------------- rendering
def make_background(w: int, h: int, condition: str, seed: int = 0) -> np.ndarray:
    """Static background. ``cluttered`` contains skin-coloured distractors on purpose."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = np.dstack([175 + 20 * xx / w, 180 + 10 * yy / h, 185 - 15 * yy / h]).astype(np.float32)
    bg = base.clip(0, 255).astype(np.uint8)
    cv2.rectangle(bg, (int(0.78 * w), int(0.55 * h)), (w, h), (80, 85, 90), -1)  # a dark cabinet
    if condition == "cluttered":
        for _ in range(28):
            col = tuple(int(c) for c in rng.integers(20, 235, 3))
            if rng.random() < 0.3:  # wooden / skin-like objects (fall inside the YCrCb skin box)
                col = (int(rng.integers(50, 90)), int(rng.integers(100, 140)), int(rng.integers(160, 210)))
            x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
            if rng.random() < 0.5:
                cv2.rectangle(bg, (x, y), (x + int(rng.integers(20, 120)), y + int(rng.integers(20, 90))), col, -1)
            else:
                cv2.circle(bg, (x, y), int(rng.integers(8, 40)), col, -1)
    return bg


def render_hand(
    img: np.ndarray,
    lm: np.ndarray,
    *,
    skin: tuple[int, int, int] = SKIN_BGR,
    forearm: bool = True,
    marker: bool = False,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Paint a shaded cartoon hand defined by pixel landmarks onto ``img`` (in place)."""
    rng = rng or np.random.default_rng(0)
    h, w = img.shape[:2]
    pts = lm[:, :2]
    palm = float(np.linalg.norm(pts[9] - pts[0]))
    mask = np.zeros((h, w), np.uint8)
    if forearm:
        d = pts[0] - pts[9]
        cv2.line(mask, tuple(np.int32(pts[0])), tuple(np.int32(pts[0] + d * 2.5)), 255, int(palm * 0.62))
    cv2.fillConvexPoly(mask, cv2.convexHull(np.int32(pts[[0, 1, 2, 5, 9, 13, 17]])), 255, cv2.LINE_AA)
    widths = {1: 0.24, 5: 0.2, 9: 0.21, 13: 0.2, 17: 0.17}
    for base in (1, 5, 9, 13, 17):
        r = max(2, int(palm * widths[base] / 2))
        chain = [pts[base]] + [pts[base + k] for k in (1, 2, 3)]
        # shorten the last segment so the rounded cap ends ~2px beyond the tip landmark
        d = chain[3] - chain[2]
        n = np.linalg.norm(d) + 1e-9
        chain[3] = chain[3] - d / n * max(0.0, r - 2)
        for a, b in zip(chain[:-1], chain[1:], strict=False):
            cv2.line(mask, tuple(np.int32(a)), tuple(np.int32(b)), 255, 2 * r, cv2.LINE_AA)
    # Shading: vertical gradient + low-frequency noise so the hand is not a flat colour.
    # Only the hand's bounding box is blended (much faster than full-frame float maths).
    ys, xs = np.nonzero(mask)
    if len(xs):
        x0, x1 = max(xs.min() - 2, 0), min(xs.max() + 3, w)
        y0, y1 = max(ys.min() - 2, 0), min(ys.max() + 3, h)
        shade = _shade_field(h, w, int(rng.integers(0, 4)))[y0:y1, x0:x1, None]
        colour = np.array(skin, np.float32)[None, None] * shade
        alpha = cv2.GaussianBlur(mask[y0:y1, x0:x1], (3, 3), 0).astype(np.float32)[..., None] / 255.0
        roi = img[y0:y1, x0:x1]
        roi[:] = np.clip(roi.astype(np.float32) * (1 - alpha) + colour * alpha, 0, 255).astype(np.uint8)
    # Knuckle creases (thin darker lines) for a bit of realism.
    for base in (5, 9, 13, 17):
        cv2.line(
            img,
            tuple(np.int32(pts[base])),
            tuple(np.int32(pts[base + 1])),
            tuple(int(c * 0.9) for c in skin),
            1,
            cv2.LINE_AA,
        )
    if marker:
        cv2.circle(img, tuple(np.int32(pts[8])), max(4, int(palm * 0.12)), MARKER_BGR, -1, cv2.LINE_AA)
    return img


_SHADE_CACHE: dict = {}
_NOISE_CACHE: dict = {}


def _shade_field(h: int, w: int, k: int) -> np.ndarray:
    """Cached low-frequency shading fields (4 variants per frame size)."""
    key = (h, w, k)
    if key not in _SHADE_CACHE:
        r = np.random.default_rng(1000 + k)
        f = cv2.GaussianBlur(r.normal(0, 1, (h // 8 + 1, w // 8 + 1)).astype(np.float32), (0, 0), 2)
        _SHADE_CACHE[key] = cv2.resize(f, (w, h)) * 0.04 + 0.92 + 0.08 * (np.arange(h, dtype=np.float32) / h)[:, None]
    return _SHADE_CACHE[key]


def _noise_bank(shape: tuple[int, ...], sigma: float, n: int = 16) -> np.ndarray:
    """Pre-generated Gaussian sensor-noise frames (int16), indexed per frame."""
    key = (shape, sigma)
    if key not in _NOISE_CACHE:
        r = np.random.default_rng(int(sigma * 10))
        _NOISE_CACHE[key] = np.clip(r.normal(0, sigma, (n, *shape)), -127, 127).astype(np.int16)
    return _NOISE_CACHE[key]


_LOWLIGHT_LUT = np.clip(255.0 * (np.arange(256) / 255.0) ** 1.6 * 0.38, 0, 255).astype(np.uint8)


def apply_condition(img: np.ndarray, condition: str, rng: np.random.Generator) -> np.ndarray:
    """Sensor model: Gaussian noise; ``lowlight`` darkens (gamma 1.6, gain 0.38) and adds more noise."""
    if condition == "lowlight":
        img = cv2.LUT(img, _LOWLIGHT_LUT)
        sigma = 5.0
    else:
        sigma = 2.5
    bank = _noise_bank(img.shape, sigma)
    noise = bank[int(rng.integers(0, len(bank)))]
    # random roll so the noise pattern differs between frames
    noise = np.roll(noise, int(rng.integers(0, img.shape[1])), axis=1)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


# ----------------------------------------------------------------------------- scripted videos
PathFn = Callable[[float], tuple[float, float]]


@dataclass
class Segment:
    name: str
    gesture: str
    duration: float  # seconds
    path: PathFn  # u in [0, 1] -> fingertip position (display coords)


def lerp_path(a, b) -> PathFn:
    def f(u: float):
        s = 0.5 - 0.5 * math.cos(math.pi * u)  # ease in/out
        return (a[0] + (b[0] - a[0]) * s, a[1] + (b[1] - a[1]) * s)

    return f


def hold(p) -> PathFn:
    return lambda u: p


def circle_path(c, r, turns=1.0, phase=0.0) -> PathFn:
    return lambda u: (
        c[0] + r * math.cos(phase + 2 * math.pi * turns * u),
        c[1] + r * math.sin(phase + 2 * math.pi * turns * u),
    )


def lissajous_path(c, ax, ay, fx=2, fy=3) -> PathFn:
    return lambda u: (c[0] + ax * math.sin(2 * math.pi * fx * u), c[1] + ay * math.sin(2 * math.pi * fy * u + 0.5))


@dataclass
class SyntheticVideo:
    """Deterministic scripted hand video. ``frame(i)`` returns (raw_bgr, meta).

    Raw frames are *un-mirrored* (like a real webcam); the ground truth in ``meta`` is in
    display (mirrored) coordinates, i.e. after the pipeline's preprocessing flip.
    """

    segments: list[Segment]
    condition: str = "normal"
    size: tuple[int, int] = (640, 480)
    fps: float = 30.0
    seed: int = 0
    marker: bool = True
    palm_px: float = 88.0
    tremor_px: float = 0.4
    _bounds: list[float] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        self.bg = make_background(*self.size, self.condition, self.seed)
        t = 0.0
        self._bounds = [0.0]
        for s in self.segments:
            t += s.duration
            self._bounds.append(t)
        self.n_frames = int(round(t * self.fps))
        self._rng = np.random.default_rng(self.seed + 1)
        tremor = self._rng.normal(0, self.tremor_px, (self.n_frames, 2))
        self._tremor = np.cumsum(tremor, axis=0) * 0.3
        self._tremor -= cv2.blur(self._tremor.reshape(-1, 1, 2), (1, 31)).reshape(-1, 2)  # keep it zero-mean

    def segment_at(self, t: float) -> tuple[Segment, float]:
        for s, a, b in zip(self.segments, self._bounds[:-1], self._bounds[1:], strict=False):
            if t < b:
                return s, (t - a) / max(b - a, 1e-9)
        return self.segments[-1], 1.0

    def frame(self, i: int) -> tuple[np.ndarray, dict]:
        t = i / self.fps
        seg, u = self.segment_at(t)
        rng = np.random.default_rng(self.seed * 100003 + i)
        img = self.bg.copy()
        lm, tip_xy = None, (float("nan"), float("nan"))
        if seg.gesture != NONE:  # NONE = empty scene (lets background subtraction learn the background)
            tip = np.array(seg.path(u)) + self._tremor[min(i, self.n_frames - 1)]
            angle = 8.0 * math.sin(0.7 * t)
            lm = make_hand(seg.gesture, tip=tuple(tip), palm_px=self.palm_px, angle_deg=angle)
            render_hand(img, lm, marker=self.marker and seg.gesture != FIST, rng=rng)
            tip_xy = (float(lm[8, 0]), float(lm[8, 1]))
        img = apply_condition(img, self.condition, rng)
        meta = {
            "t": t,
            "segment": seg.name,
            "gesture": seg.gesture,
            "landmarks": lm,
            "handedness": "Right",
            "tip": tip_xy,
            "condition": self.condition,
        }
        return cv2.flip(img, 1), meta


def benchmark_segments(w: int = 640, h: int = 480) -> list[Segment]:
    """Evaluation script: still hold, slow + fast motion and a gesture sequence."""
    c = (w * 0.5, h * 0.48)
    segs = [
        Segment("empty", NONE, 1.0, hold(c)),  # no hand: background-subtraction warm-up
        Segment("still", DRAW, 3.0, hold(c)),
        Segment("move_slow", DRAW, 4.0, circle_path(c, 110, turns=1.0)),
        Segment("move_fast", DRAW, 3.0, lissajous_path(c, 150, 80, 2, 3)),
    ]
    for g in (DRAW, HOVER, ERASE, PALM, FIST, DRAW, HOVER, ERASE, PALM):
        segs.append(Segment(f"gesture_{g}", g, 0.7, hold((c[0] - 40, c[1]))))
    return segs


def demo_segments(button_center: Callable[[str], tuple[int, int]], w: int = 640, h: int = 480) -> list[Segment]:
    """A scripted user session exercising draw / toolbar / eraser / undo / clear."""
    c = (w * 0.45, h * 0.55)
    red, big, undo = button_center("color:red"), button_center("size:2"), button_center("undo")
    blue = button_center("color:blue")
    below = lambda p: (p[0], p[1] + 90)  # noqa: E731
    return [
        Segment("idle", FIST, 0.6, hold(c)),
        Segment("to_red", HOVER, 1.0, lerp_path(c, red)),
        Segment("dwell_red", HOVER, 0.8, hold(red)),
        Segment("down", HOVER, 0.8, lerp_path(red, (c[0] + 110, c[1]))),
        Segment("circle", DRAW, 2.4, circle_path(c, 110, 1.05)),
        Segment("lift", FIST, 0.4, hold((c[0] + 110, c[1]))),
        Segment("to_big", HOVER, 1.0, lerp_path((c[0] + 110, c[1]), big)),
        Segment("dwell_big", HOVER, 0.8, hold(big)),
        Segment("to_blue", HOVER, 0.8, lerp_path(big, blue)),
        Segment("dwell_blue", HOVER, 0.8, hold(blue)),
        Segment("to_zig", HOVER, 0.9, lerp_path(blue, (w * 0.18, h * 0.85))),
        Segment("zigzag", DRAW, 2.0, lissajous_path((w * 0.45, h * 0.85), 160, 25, 0.5, 4)),
        Segment("lift2", FIST, 0.4, hold((w * 0.6, h * 0.85))),
        Segment("erase", ERASE, 1.6, lerp_path((c[0] - 120, c[1] - 30), (c[0] + 60, c[1] + 30))),
        Segment("to_undo", HOVER, 1.0, lerp_path((c[0] + 60, c[1] + 30), undo)),
        Segment("dwell_undo", HOVER, 0.8, hold(undo)),
        Segment("back", HOVER, 0.8, lerp_path(undo, below(c))),
        Segment("palm_clear", PALM, 1.8, hold(below(c))),
        Segment("rest", FIST, 0.8, hold(below(c))),
    ]
