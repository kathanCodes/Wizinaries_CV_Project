"""Deep tracker: MediaPipe Tasks HandLandmarker (BlazePalm detector + landmark regressor).

MediaPipe runs a two-stage CNN pipeline: a single-shot palm detector (BlazePalm) finds an
oriented hand box, then a landmark network regresses 21 3-D keypoints inside the crop. In
VIDEO mode the landmarks of frame t are used to crop frame t+1, so the detector only reruns
when tracking is lost.
"""

from __future__ import annotations

import cv2
import numpy as np

from ..config import MediaPipeConfig
from .base import HAND_CONNECTIONS, INDEX_TIP, HandObservation, Tracker


class MediaPipeTracker(Tracker):
    name = "mediapipe"
    provides_landmarks = True

    def __init__(self, cfg: MediaPipeConfig) -> None:
        if not cfg.model_path.exists():
            raise FileNotFoundError(f"{cfg.model_path} missing - run `python setup_models.py` first")
        # Imported lazily so the rest of the project works without MediaPipe installed.
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self._mp = mp
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(cfg.model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=cfg.num_hands,
            min_hand_detection_confidence=cfg.min_detection_conf,
            min_hand_presence_confidence=cfg.min_presence_conf,
            min_tracking_confidence=cfg.min_tracking_conf,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._last_ts = -1

    def process(self, frame: np.ndarray, timestamp_ms: int, meta: dict | None = None) -> HandObservation:
        h, w = frame.shape[:2]
        # VIDEO mode requires strictly increasing timestamps.
        ts = max(int(timestamp_ms), self._last_ts + 1)
        self._last_ts = ts
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        result = self._landmarker.detect_for_video(image, ts)
        if not result.hand_landmarks:
            return HandObservation(detected=False)
        lms = result.hand_landmarks[0]
        norm = np.array([[p.x, p.y, p.z] for p in lms], dtype=np.float32)
        px = norm.copy()
        px[:, 0] *= w
        px[:, 1] *= h
        px[:, 2] *= w  # MediaPipe z uses roughly the same scale as x
        cat = result.handedness[0][0] if result.handedness else None
        return HandObservation(
            detected=True,
            fingertip=(float(px[INDEX_TIP, 0]), float(px[INDEX_TIP, 1])),
            landmarks=px,
            landmarks_norm=norm,
            handedness=cat.category_name if cat else None,
            confidence=float(cat.score) if cat else 1.0,
        )

    def draw_debug(self, canvas: np.ndarray, obs: HandObservation) -> None:
        draw_landmarks(canvas, obs.landmarks)

    def close(self) -> None:
        self._landmarker.close()


def draw_landmarks(canvas: np.ndarray, lm: np.ndarray | None, color=(0, 255, 0)) -> None:
    """Draw the 21-point hand skeleton."""
    if lm is None:
        return
    pts = lm[:, :2].astype(int)
    for a, b in HAND_CONNECTIONS:
        cv2.line(canvas, tuple(pts[a]), tuple(pts[b]), color, 2, cv2.LINE_AA)
    for i, p in enumerate(pts):
        cv2.circle(
            canvas,
            tuple(p),
            5 if i == INDEX_TIP else 3,
            (0, 0, 255) if i % 4 == 0 and i else (255, 255, 255),
            -1,
            cv2.LINE_AA,
        )
