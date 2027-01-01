"""Gesture recognition: rules, learned model, features and debouncing."""

from __future__ import annotations

import numpy as np

from ..config import NONE, GestureConfig
from ..trackers.base import HandObservation
from . import rules


class GestureRecognizer:
    """Chooses rules or a learned model for landmark trackers; classical trackers supply a hint."""

    def __init__(self, cfg: GestureConfig, mode: str = "rules") -> None:
        self.cfg = cfg
        self.mode = mode
        self.model = None
        if mode == "model":
            from .model_classifier import ModelGestureClassifier

            self.model = ModelGestureClassifier(cfg)

    def __call__(self, obs: HandObservation) -> str:
        if not obs.detected:
            return NONE
        if obs.landmarks is None:  # colour / skin trackers decide the gesture themselves
            return obs.gesture_hint or NONE
        if self.model is not None:
            label, _ = self.model.predict(obs.landmarks, obs.handedness)
            if label != "pinch" and rules.is_pinch(obs.landmarks, self.cfg) and self.cfg.pen_mode == "pinch":
                return "pinch"
            return label
        return rules.classify(np.asarray(obs.landmarks), self.cfg, obs.handedness)
