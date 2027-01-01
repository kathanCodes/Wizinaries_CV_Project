"""Landmark normalisation -> feature vector for the learned gesture classifier.

1. Translation invariance: subtract the wrist.
2. Scale invariance: divide by palm size |wrist -> middle MCP|.
3. (optional) Rotation invariance: rotate so wrist -> middle MCP points straight up (-y).
4. (optional) Left hands are mirrored onto right hands so one model serves both.
Result: 21 x (x, y) = 42 features, plus 5 fingertip-to-wrist distances = 47 features.
"""

from __future__ import annotations

import math

import numpy as np

from ..trackers.base import MIDDLE, WRIST

N_FEATURES = 47
TIPS = (4, 8, 12, 16, 20)


def normalize_landmarks(
    lm: np.ndarray, rotate: bool = True, handedness: str | None = None, mirror_left: bool = True
) -> np.ndarray:
    """Return (21, 2) translation/scale(/rotation) normalised landmarks."""
    p = np.asarray(lm, dtype=np.float64)[:, :2].copy()
    p -= p[WRIST]
    scale = np.linalg.norm(p[MIDDLE[0]]) + 1e-9
    p /= scale
    if rotate:
        v = p[MIDDLE[0]]
        ang = math.atan2(v[0], -v[1])  # angle of v from "up" (0, -1)
        c, s = math.cos(ang), math.sin(ang)
        R = np.array([[c, s], [-s, c]])  # rotate by -ang
        p = p @ R.T
    if mirror_left and handedness == "Left":
        p[:, 0] *= -1
    return p


def landmark_features(lm: np.ndarray, rotate: bool = True, handedness: str | None = None) -> np.ndarray:
    """Flat feature vector (length N_FEATURES)."""
    p = normalize_landmarks(lm, rotate, handedness)
    dists = np.linalg.norm(p[list(TIPS)], axis=1)
    return np.concatenate([p.ravel(), dists]).astype(np.float32)
