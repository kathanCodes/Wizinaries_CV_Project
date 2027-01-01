"""Learned gesture classifier wrapper (scikit-learn pipeline saved with joblib)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..config import NONE, GestureConfig
from .features import landmark_features


class ModelGestureClassifier:
    """Loads ``models/gesture_clf.joblib`` (dict with 'model', 'classes', 'rotate')."""

    def __init__(self, cfg: GestureConfig, path: Path | None = None) -> None:
        import joblib

        path = Path(path or cfg.model_path)
        if not path.exists():
            raise FileNotFoundError(f"{path} missing - run `python -m air_canvas.gestures.train` first")
        bundle = joblib.load(path)
        self.model = bundle["model"]
        self.rotate = bundle.get("rotate", cfg.rotation_normalize)
        self.min_proba = cfg.min_model_proba

    def predict(self, lm: np.ndarray, handedness: str | None = None) -> tuple[str, float]:
        x = landmark_features(lm, self.rotate, handedness)[None]
        if hasattr(self.model, "predict_proba"):
            proba = self.model.predict_proba(x)[0]
            k = int(np.argmax(proba))
            label, p = str(self.model.classes_[k]), float(proba[k])
            return (label if p >= self.min_proba else NONE), p
        return str(self.model.predict(x)[0]), 1.0
