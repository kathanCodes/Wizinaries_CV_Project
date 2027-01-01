"""Oracle tracker for --demo mode: returns the synthetic ground-truth landmarks plus noise.

It stands in for MediaPipe on synthetic frames (MediaPipe only partially detects the cartoon
hand), so the rule/model gesture recogniser, filters and UI can be exercised end-to-end.
Not used for any reported accuracy number.
"""

from __future__ import annotations

import numpy as np

from .base import INDEX_TIP, HandObservation, Tracker
from .tracker_mediapipe import draw_landmarks


class SyntheticTracker(Tracker):
    name = "synthetic"
    provides_landmarks = True

    def __init__(self, noise_px: float = 1.5, seed: int = 0) -> None:
        self.noise_px = noise_px
        self._rng = np.random.default_rng(seed)

    def process(self, frame: np.ndarray, timestamp_ms: int, meta: dict | None = None) -> HandObservation:
        if not meta or meta.get("landmarks") is None:
            return HandObservation(detected=False)
        lm = np.array(meta["landmarks"], dtype=np.float32).copy()
        lm[:, :2] += self._rng.normal(0, self.noise_px, (21, 2))
        h, w = frame.shape[:2]
        norm = lm.copy()
        norm[:, 0] /= w
        norm[:, 1] /= h
        norm[:, 2] /= w
        return HandObservation(
            detected=True,
            fingertip=(float(lm[INDEX_TIP, 0]), float(lm[INDEX_TIP, 1])),
            landmarks=lm,
            landmarks_norm=norm,
            handedness=meta.get("handedness", "Right"),
            confidence=1.0,
        )

    def draw_debug(self, canvas: np.ndarray, obs: HandObservation) -> None:
        draw_landmarks(canvas, obs.landmarks)
