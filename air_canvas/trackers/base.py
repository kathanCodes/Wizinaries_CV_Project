"""Common interface for every hand / pen tracker (deep or classical)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np

Point = tuple[float, float]

# MediaPipe landmark indices (also used by the synthetic hand model).
WRIST = 0
THUMB = (1, 2, 3, 4)  # CMC, MCP, IP, TIP
INDEX = (5, 6, 7, 8)  # MCP, PIP, DIP, TIP
MIDDLE = (9, 10, 11, 12)
RING = (13, 14, 15, 16)
PINKY = (17, 18, 19, 20)
FINGERS = (THUMB, INDEX, MIDDLE, RING, PINKY)
INDEX_TIP = 8
HAND_CONNECTIONS = (
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (5, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (9, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (13, 17),
    (0, 17),
    (17, 18),
    (18, 19),
    (19, 20),
)


@dataclass
class HandObservation:
    """Output of one tracker call. Fields a tracker cannot provide stay ``None``."""

    detected: bool = False
    fingertip: Point | None = None  # pixel coordinates of the pen / index fingertip
    landmarks: np.ndarray | None = None  # (21, 3) pixel x, y and relative z
    landmarks_norm: np.ndarray | None = None  # (21, 3) normalised to [0, 1]
    handedness: str | None = None  # "Left" / "Right"
    finger_count: int | None = None
    gesture_hint: str | None = None  # gesture decided by the tracker itself (classical)
    confidence: float = 0.0
    debug: dict[str, Any] = field(default_factory=dict)  # masks, contours, hull, ...


class Tracker(ABC):
    """A tracker turns a preprocessed BGR frame into a :class:`HandObservation`."""

    name: str = "base"
    provides_landmarks: bool = False

    @abstractmethod
    def process(self, frame: np.ndarray, timestamp_ms: int, meta: dict | None = None) -> HandObservation:
        """Detect the hand / pen in ``frame`` (BGR, already preprocessed)."""

    def draw_debug(self, canvas: np.ndarray, obs: HandObservation) -> None:  # pragma: no cover - visual
        """Draw tracker-specific intermediate results on ``canvas`` (in place)."""

    def debug_masks(self, obs: HandObservation) -> dict[str, np.ndarray]:
        """Binary/intermediate images to show as thumbnails in debug view."""
        return {k: v for k, v in obs.debug.items() if isinstance(v, np.ndarray) and v.ndim == 2 and v.dtype == np.uint8}

    def close(self) -> None:
        """Release resources."""
