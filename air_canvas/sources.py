"""Stage 1: frame capture from a webcam, a video file or the synthetic demo generator."""

from __future__ import annotations

import sys
import time
from collections.abc import Iterator
from dataclasses import dataclass, field

import cv2
import numpy as np

from .synthetic import SyntheticVideo


@dataclass
class Frame:
    image: np.ndarray  # raw BGR (not mirrored)
    t: float  # seconds; webcam = wall clock, video/demo = index / fps (reproducible)
    index: int
    meta: dict = field(default_factory=dict)
    capture_ms: float = 0.0


class Source:
    fps: float = 30.0
    size: tuple[int, int] = (640, 480)
    is_live: bool = False

    def __iter__(self) -> Iterator[Frame]:  # pragma: no cover - interface
        raise NotImplementedError

    def close(self) -> None:
        pass


class WebcamSource(Source):
    is_live = True

    def __init__(self, index: int, width: int, height: int, fps: int) -> None:
        backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
        self.cap = cv2.VideoCapture(index, backend)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            raise RuntimeError(
                f"Cannot open camera {index}. Try --camera 1, close other apps using it, "
                "or run with --demo / --source video."
            )
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or fps
        self.size = (int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))

    #: Consecutive failed reads tolerated before the camera is treated as disconnected.
    #: USB webcams occasionally drop a frame; a single failure used to end the session.
    max_failed_reads = 30

    def __iter__(self):
        t0, i, failed = time.perf_counter(), 0, 0
        while True:
            a = time.perf_counter()
            ok, img = self.cap.read()
            if not ok:
                failed += 1
                if failed > self.max_failed_reads:
                    break
                time.sleep(0.01)
                continue
            failed = 0
            yield Frame(img, time.perf_counter() - t0, i, capture_ms=(time.perf_counter() - a) * 1000)
            i += 1

    def close(self):
        self.cap.release()


class VideoSource(Source):
    def __init__(self, path: str, loop: bool = False) -> None:
        self.path, self.loop = path, loop
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open video {path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.size = (int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        self.n_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))

    def __iter__(self):
        i = 0
        while True:
            a = time.perf_counter()
            ok, img = self.cap.read()
            if not ok:
                if self.loop and i > 0:
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                break
            yield Frame(img, i / self.fps, i, capture_ms=(time.perf_counter() - a) * 1000)
            i += 1

    def close(self):
        self.cap.release()


class SyntheticSource(Source):
    """Scripted synthetic hand video (``--demo``); ground truth travels in ``Frame.meta``."""

    def __init__(self, video: SyntheticVideo, loop: bool = True) -> None:
        self.video, self.loop = video, loop
        self.fps, self.size = video.fps, video.size

    def __iter__(self):
        i = 0
        while True:
            k = i % self.video.n_frames if self.loop else i
            if k >= self.video.n_frames:
                break
            a = time.perf_counter()
            img, meta = self.video.frame(k)
            yield Frame(img, i / self.fps, i, meta, capture_ms=(time.perf_counter() - a) * 1000)
            i += 1
