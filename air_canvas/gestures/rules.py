"""Rule-based gesture recognition from 21 hand landmarks.

Fingers (index..pinky): a finger is "up" when its tip is farther from the wrist than its
PIP joint by a margin:  |tip - wrist| > k * |pip - wrist|. Distances (not raw y-coordinates)
make the test rotation-invariant and identical for left and right hands.

Thumb (handled separately because it moves sideways, not along the palm axis): it is "up"
when its tip is far from the pinky MCP relative to palm size, farther than the thumb IP
joint, and on the thumb side of the index MCP, i.e. it sticks out of the palm. The
``handedness`` argument is accepted for API symmetry but not needed by these tests.
"""

from __future__ import annotations

import numpy as np

from ..config import DRAW, ERASE, FIST, HOVER, NONE, PALM, PINCH, GestureConfig
from ..trackers.base import INDEX, MIDDLE, PINKY, RING, WRIST


def palm_size(lm: np.ndarray) -> float:
    """Reference length: wrist -> middle-finger MCP."""
    return float(np.linalg.norm(lm[MIDDLE[0], :2] - lm[WRIST, :2])) + 1e-6


def fingers_up(lm: np.ndarray, cfg: GestureConfig, handedness: str | None = None) -> list[bool]:
    """Return [thumb, index, middle, ring, pinky] extended flags."""
    p = lm[:, :2]
    w = p[WRIST]
    up = []
    # Thumb: tip far from pinky MCP (normalised) and farther than the IP joint.
    ps = palm_size(lm)
    d_tip = np.linalg.norm(p[4] - p[PINKY[0]])
    d_ip = np.linalg.norm(p[3] - p[PINKY[0]])
    thumb = d_tip / ps > cfg.thumb_extend_ratio and d_tip > d_ip
    # Extra check: the tip must lie on the thumb side of the index MCP, measured along the
    # index-MCP -> pinky-MCP axis. Because the axis comes from the hand itself, the test is
    # identical for left and right hands (no x-coordinate comparison that needs handedness).
    axis = p[PINKY[0]] - p[INDEX[0]]
    thumb = thumb and float(np.dot(p[4] - p[INDEX[0]], axis)) < 0.15 * float(np.dot(axis, axis))
    up.append(bool(thumb))
    for _mcp, pip, _dip, tip in (INDEX, MIDDLE, RING, PINKY):
        up.append(bool(np.linalg.norm(p[tip] - w) > cfg.finger_extend_ratio * np.linalg.norm(p[pip] - w)))
    return up


def is_pinch(lm: np.ndarray, cfg: GestureConfig) -> bool:
    """Thumb tip close to index tip, relative to hand size (scale-invariant).

    The index finger must still reach away from the wrist; otherwise a fist (thumb folded
    over the curled index) would look like a pinch.
    """
    ps = palm_size(lm)
    close = float(np.linalg.norm(lm[4, :2] - lm[8, :2])) / ps < cfg.pinch_ratio
    reach = float(np.linalg.norm(lm[8, :2] - lm[WRIST, :2])) / ps > cfg.pinch_min_index_reach
    return close and reach


def classify(lm: np.ndarray, cfg: GestureConfig, handedness: str | None = None) -> str:
    """Map landmarks to a gesture label (thumb ignored except for palm / pinch)."""
    if is_pinch(lm, cfg):
        return PINCH
    t, i, m, r, p = fingers_up(lm, cfg, handedness)
    if i and m and r and p:
        return PALM
    if i and not m and not r and not p:
        return DRAW
    if i and m and not r and not p:
        return HOVER
    if i and m and r and not p:
        return ERASE
    if not (i or m or r or p):
        return FIST
    return NONE
