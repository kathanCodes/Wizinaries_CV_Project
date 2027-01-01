"""Tracker factory."""

from __future__ import annotations

from ..config import Config
from .base import HandObservation, Tracker

TRACKERS = ("mediapipe", "color", "skin")


def make_tracker(name: str, cfg: Config) -> Tracker:
    """Create a tracker by name: mediapipe | color | skin | synthetic."""
    if name == "mediapipe":
        from .tracker_mediapipe import MediaPipeTracker

        return MediaPipeTracker(cfg.mediapipe)
    if name == "color":
        from .tracker_color import ColorTracker

        return ColorTracker(cfg.color)
    if name == "skin":
        from .tracker_skin import SkinTracker

        return SkinTracker(cfg.skin)
    if name == "synthetic":
        from .tracker_synthetic import SyntheticTracker

        return SyntheticTracker()
    raise ValueError(f"unknown tracker {name!r}")


__all__ = ["HandObservation", "Tracker", "TRACKERS", "make_tracker"]
