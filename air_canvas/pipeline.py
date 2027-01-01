"""The swappable vision pipeline shared by the app and evaluate.py.

preprocess -> detect (tracker, or optical flow between detections) -> gesture (+debounce)
-> temporal filter. Each stage is timed in milliseconds.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace

import cv2
import numpy as np

from .config import NONE, Config
from .gestures import GestureRecognizer
from .gestures.debounce import Debouncer
from .preprocess import Preprocessor
from .trackers import HandObservation, Tracker, make_tracker
from .tracking import OpticalFlowTracker, PointFilter, make_filter


@dataclass
class FrameResult:
    frame: np.ndarray  # preprocessed (mirrored) frame
    obs: HandObservation
    raw_tip: tuple[float, float] | None  # tracker / flow output
    tip: tuple[float, float] | None  # after temporal filter
    gesture_raw: str
    gesture: str  # debounced
    used_flow: bool = False
    prediction: tuple[float, float] | None = None  # Kalman prediction (debug)
    timings: dict[str, float] = field(default_factory=dict)


class VisionPipeline:
    def __init__(
        self,
        cfg: Config,
        tracker: str = "mediapipe",
        gestures: str = "rules",
        filt: str = "oneeuro",
        detect_every: int = 1,
        clahe: bool = False,
    ) -> None:
        self.cfg = cfg
        self.pre = Preprocessor(cfg.preprocess, mirror=cfg.capture.mirror, clahe=clahe)
        self.tracker: Tracker = make_tracker(tracker, cfg)
        self.recognizer = GestureRecognizer(cfg.gesture, gestures)
        self.filter: PointFilter = make_filter(filt, cfg.filters)
        self.debouncer = Debouncer(cfg.gesture.debounce_frames)
        self.flow = OpticalFlowTracker(cfg.flow)
        self.detect_every = max(1, detect_every)
        self._frame_idx = 0
        self._last_obs: HandObservation | None = None
        self._last_gesture = NONE

    # -------------------------------------------------------------- swapping stages at run time
    def set_tracker(self, name: str) -> None:
        self.tracker.close()
        self.tracker = make_tracker(name, self.cfg)
        self.flow.reset()
        self.filter.reset()

    def set_filter(self, name: str) -> None:
        self.filter = make_filter(name, self.cfg.filters)

    @property
    def filter_name(self) -> str:
        return self.filter.name

    # -------------------------------------------------------------- main step
    def process(self, raw: np.ndarray, t: float, meta: dict | None = None) -> FrameResult:
        tm: dict[str, float] = {}
        a = time.perf_counter()
        frame = self.pre(raw)
        tm["preprocess"] = (time.perf_counter() - a) * 1000

        a = time.perf_counter()
        use_flow = self.detect_every > 1 and self._frame_idx % self.detect_every != 0 and self._last_obs is not None
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if self.detect_every > 1 else None
        obs, used_flow = None, False
        if use_flow:
            prev_tip = self.flow.tip.copy() if self.flow.tip is not None else None
            tip = self.flow.track(gray)
            if tip is not None and prev_tip is not None:
                obs = self._shift_obs(self._last_obs, np.array(tip) - prev_tip, tip)
                self._last_obs = obs  # displacements are frame-to-frame increments
                used_flow = True
        if obs is None:  # detection frame, or the flow track was lost
            obs = self.tracker.process(frame, int(round(t * 1000)), meta)
            if self.detect_every > 1:
                if obs.detected and obs.fingertip is not None:
                    support = None
                    if obs.landmarks is not None:  # points along the index finger
                        seg = obs.landmarks[[5, 6, 7, 8], :2]
                        support = np.vstack(
                            [seg[i] + (seg[i + 1] - seg[i]) * s for i in range(3) for s in (0, 0.33, 0.66)]
                        )
                    mask = obs.debug.get("hand_mask", obs.debug.get("hsv_mask"))
                    self.flow.init(gray, obs.fingertip, support=support, mask=mask)
                    self._last_obs = obs
                else:
                    self.flow.reset()
                    self._last_obs = None
        tm["detect"] = (time.perf_counter() - a) * 1000

        a = time.perf_counter()
        g_raw = self._last_gesture if used_flow else self.recognizer(obs)
        self._last_gesture = g_raw
        g = self.debouncer.update(g_raw)
        tm["gesture"] = (time.perf_counter() - a) * 1000

        a = time.perf_counter()
        raw_tip = obs.fingertip if obs.detected else None
        tip = self.filter.update(raw_tip, t)
        tm["filter"] = (time.perf_counter() - a) * 1000

        self._frame_idx += 1
        return FrameResult(frame, obs, raw_tip, tip, g_raw, g, used_flow, self.filter.prediction, tm)

    @staticmethod
    def _shift_obs(obs: HandObservation, d: np.ndarray, tip) -> HandObservation:
        """Move a previous observation by the optical-flow displacement."""
        lm = None
        if obs.landmarks is not None:
            lm = obs.landmarks.copy()
            lm[:, :2] += d
        new = replace(obs, fingertip=(float(tip[0]), float(tip[1])), landmarks=lm, debug={})
        return new

    def close(self) -> None:
        self.tracker.close()
