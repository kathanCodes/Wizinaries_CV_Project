"""Temporal filtering of the fingertip and Lucas-Kanade optical-flow tracking.

Every filter implements ``update(point | None, t_seconds) -> point | None`` and ``reset()``.
``None`` input means "no detection this frame".
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod

import cv2
import numpy as np

from .config import FilterConfig, FlowConfig

Point = tuple[float, float]
FILTERS = ("none", "ema", "oneeuro", "kalman")


class PointFilter(ABC):
    name = "base"

    @abstractmethod
    def update(self, p: Point | None, t: float) -> Point | None: ...

    def reset(self) -> None: ...

    @property
    def prediction(self) -> Point | None:
        """Model prediction for the current frame (Kalman only), for debug drawing."""
        return None


class NoFilter(PointFilter):
    name = "none"

    def update(self, p, t):
        return p


class EMAFilter(PointFilter):
    """Exponential moving average:  y_t = a * x_t + (1 - a) * y_{t-1}."""

    name = "ema"

    def __init__(self, alpha: float) -> None:
        self.alpha = alpha
        self.y: np.ndarray | None = None

    def update(self, p, t):
        if p is None:
            self.y = None  # a gap starts a new stroke; don't drag the old position along
            return None
        x = np.asarray(p, float)
        self.y = x if self.y is None else self.alpha * x + (1 - self.alpha) * self.y
        return float(self.y[0]), float(self.y[1])

    def reset(self):
        self.y = None


class _LowPass:
    def __init__(self) -> None:
        self.y: float | None = None

    def __call__(self, x: float, a: float) -> float:
        self.y = x if self.y is None else a * x + (1 - a) * self.y
        return self.y


class OneEuro1D:
    """One Euro filter (Casiez et al., CHI 2012) for one coordinate.

    alpha(fc) = 1 / (1 + tau/Te), tau = 1/(2*pi*fc), Te = sampling period.
    The derivative is low-passed at d_cutoff, then the adaptive cutoff is
    fc = min_cutoff + beta * |dx_hat|: slow motion -> low fc (less jitter),
    fast motion -> high fc (less lag).
    """

    def __init__(self, min_cutoff: float, beta: float, d_cutoff: float) -> None:
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x, self.dx = _LowPass(), _LowPass()
        self.t_prev: float | None = None
        self.x_prev: float | None = None

    @staticmethod
    def alpha(cutoff: float, te: float) -> float:
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / te)

    def __call__(self, x: float, t: float) -> float:
        if self.t_prev is None or self.x_prev is None:
            self.t_prev, self.x_prev = t, x
            self.dx.y = 0.0
            return self.x(x, 1.0)
        te = max(t - self.t_prev, 1e-6)
        dx = (x - self.x_prev) / te
        edx = self.dx(dx, self.alpha(self.d_cutoff, te))
        cutoff = self.min_cutoff + self.beta * abs(edx)
        y = self.x(x, self.alpha(cutoff, te))
        self.t_prev, self.x_prev = t, y
        return y


class OneEuroFilter(PointFilter):
    name = "oneeuro"

    def __init__(self, min_cutoff: float, beta: float, d_cutoff: float) -> None:
        self.args = (min_cutoff, beta, d_cutoff)
        self.reset()

    def reset(self):
        self.fx, self.fy = OneEuro1D(*self.args), OneEuro1D(*self.args)

    def update(self, p, t):
        if p is None:
            self.reset()
            return None
        return self.fx(float(p[0]), t), self.fy(float(p[1]), t)


class KalmanFilter2D(PointFilter):
    """Constant-velocity Kalman filter, state s = [x, y, vx, vy]^T.

    Predict:  s' = F s,          P' = F P F^T + Q
    Update:   K = P' H^T (H P' H^T + R)^-1,  s = s' + K (z - H s'),  P = (I - K H) P'
    F = [[1,0,dt,0],[0,1,0,dt],[0,0,1,0],[0,0,0,1]], H = [[1,0,0,0],[0,1,0,0]].
    Q models white acceleration noise sigma_a: per axis Q = sigma_a^2 [[dt^4/4, dt^3/2],[dt^3/2, dt^2]].
    When the detector misses, the filter coasts on the prediction for up to ``max_missed`` frames.
    """

    name = "kalman"

    def __init__(self, accel_std: float, meas_std: float, max_missed: int) -> None:
        self.accel_std, self.meas_std, self.max_missed = accel_std, meas_std, max_missed
        self.reset()

    def reset(self):
        self.kf = cv2.KalmanFilter(4, 2)
        self.kf.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float32)
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * self.meas_std**2
        self.initialised = False
        self.missed = 0
        self.t_prev: float | None = None
        self._pred: Point | None = None

    def _set_dt(self, dt: float) -> None:
        F = np.eye(4, dtype=np.float32)
        F[0, 2] = F[1, 3] = dt
        self.kf.transitionMatrix = F
        q = self.accel_std**2
        a, b, c = dt**4 / 4, dt**3 / 2, dt**2
        self.kf.processNoiseCov = (q * np.array([[a, 0, b, 0], [0, a, 0, b], [b, 0, c, 0], [0, b, 0, c]])).astype(
            np.float32
        )

    def update(self, p, t):
        if not self.initialised:
            if p is None:
                return None
            self.kf.statePost = np.array([[p[0]], [p[1]], [0], [0]], np.float32)
            self.kf.errorCovPost = np.diag([self.meas_std**2] * 2 + [500.0**2] * 2).astype(np.float32)
            self.initialised, self.t_prev, self.missed = True, t, 0
            self._pred = (float(p[0]), float(p[1]))
            return self._pred
        dt = max(t - (self.t_prev or t), 1e-3)
        self.t_prev = t
        self._set_dt(dt)
        pred = self.kf.predict()
        self._pred = (float(pred[0, 0]), float(pred[1, 0]))
        if p is None:
            self.missed += 1
            if self.missed > self.max_missed:
                self.reset()
                return None
            # No measurement: keep the prediction as the posterior (coasting).
            self.kf.statePost = self.kf.statePre.copy()
            self.kf.errorCovPost = self.kf.errorCovPre.copy()
            return self._pred
        self.missed = 0
        est = self.kf.correct(np.array([[p[0]], [p[1]]], np.float32))
        return float(est[0, 0]), float(est[1, 0])

    @property
    def prediction(self):
        return self._pred


def make_filter(name: str, cfg: FilterConfig) -> PointFilter:
    if name == "none":
        return NoFilter()
    if name == "ema":
        return EMAFilter(cfg.ema_alpha)
    if name == "oneeuro":
        return OneEuroFilter(cfg.oneeuro_min_cutoff, cfg.oneeuro_beta, cfg.oneeuro_d_cutoff)
    if name == "kalman":
        return KalmanFilter2D(cfg.kalman_accel_std, cfg.kalman_meas_std, cfg.kalman_max_missed)
    raise ValueError(f"unknown filter {name!r}")


class OpticalFlowTracker:
    """Pyramidal Lucas-Kanade tracking of the fingertip between detector runs.

    LK assumes brightness constancy I(x+u, t+1) = I(x, t) and solves, in a window W around
    each point, the least-squares system  [sum Ix^2  sum IxIy; sum IxIy  sum Iy^2] u = -[sum IxIt; sum IyIt].
    The image pyramid handles motions larger than the window. Support points that lie *on the
    finger* (landmarks along the index finger, or mask pixels near the tip) are tracked
    forward (t -> t+1) and backward (t+1 -> t); points whose round trip misses its start by
    more than ``fb_max_error`` px are rejected, and the median displacement of the survivors
    moves the fingertip. (A plain grid around the tip would include static background points
    that drag the median towards zero motion.)
    """

    def __init__(self, cfg: FlowConfig) -> None:
        self.cfg = cfg
        self.lk = dict(
            winSize=(cfg.win_size, cfg.win_size),
            maxLevel=cfg.max_level,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
        )
        self.prev_gray: np.ndarray | None = None
        self.tip: np.ndarray | None = None
        self.pts: np.ndarray | None = None  # (N, 1, 2) support points
        self.last_good = 0  # number of points that passed the FB check (debug)

    def init(
        self, gray: np.ndarray, tip: Point, support: np.ndarray | None = None, mask: np.ndarray | None = None
    ) -> None:
        """Start tracking from a detection. ``support``: points on the finger; ``mask``: hand/pen mask."""
        self.prev_gray, self.tip = gray, np.asarray(tip, np.float32)
        r, s = self.cfg.patch_radius, self.cfg.grid_step
        offs = np.arange(-r, r + 1, s, dtype=np.float32)
        gx, gy = np.meshgrid(offs, offs)
        grid = np.stack([gx.ravel(), gy.ravel()], 1) + self.tip
        if support is not None and len(support):
            pts = np.vstack([np.asarray(support, np.float32).reshape(-1, 2), self.tip[None]])
        elif mask is not None:
            h, w = mask.shape[:2]
            xi = np.clip(grid[:, 0].round().astype(int), 0, w - 1)
            yi = np.clip(grid[:, 1].round().astype(int), 0, h - 1)
            pts = grid[mask[yi, xi] > 0]
            if len(pts) < self.cfg.min_good_points:
                pts = grid
        else:
            pts = grid
        self.pts = pts.reshape(-1, 1, 2).astype(np.float32)

    def reset(self) -> None:
        self.prev_gray, self.tip, self.pts = None, None, None

    def track(self, gray: np.ndarray) -> Point | None:
        """Propagate the fingertip into ``gray``; returns None if tracking failed."""
        if self.prev_gray is None or self.tip is None or self.pts is None:
            return None
        p0 = self.pts
        p1, st1, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray, gray, p0, None, **self.lk)
        if p1 is None:
            self.reset()
            return None
        p0r, st2, _ = cv2.calcOpticalFlowPyrLK(gray, self.prev_gray, p1, None, **self.lk)
        fb = np.linalg.norm((p0 - p0r).reshape(-1, 2), axis=1)
        good = (st1.ravel() == 1) & (st2.ravel() == 1) & (fb < self.cfg.fb_max_error)
        self.last_good = int(good.sum())
        if self.last_good < max(self.cfg.min_good_points, self.cfg.min_good_ratio * len(p0)):
            self.reset()
            return None
        disp = np.median((p1 - p0).reshape(-1, 2)[good], axis=0)
        self.tip = self.tip + disp
        self.pts = p1[good].reshape(-1, 1, 2)
        self.prev_gray = gray
        return float(self.tip[0]), float(self.tip[1])

    @property
    def displacement_points(self) -> np.ndarray | None:
        return None if self.pts is None else self.pts.reshape(-1, 2)
