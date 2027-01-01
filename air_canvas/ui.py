"""Toolbar with dwell-to-click buttons, HUD, countdown ring and debug thumbnails."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .config import UIConfig

FONT = cv2.FONT_HERSHEY_SIMPLEX


@dataclass
class Button:
    action: str  # "color:red", "size:1", "eraser", "undo", "redo", "clear", "save", "view"
    rect: tuple[int, int, int, int]  # x, y, w, h
    label: str
    color: tuple[int, int, int] | None = None

    def contains(self, p) -> bool:
        x, y, w, h = self.rect
        return p is not None and x <= p[0] < x + w and y <= p[1] < y + h

    @property
    def center(self) -> tuple[int, int]:
        x, y, w, h = self.rect
        return x + w // 2, y + h // 2


class Toolbar:
    """A row of buttons at the top of the window."""

    def __init__(self, cfg: UIConfig, width: int) -> None:
        self.cfg = cfg
        specs: list[tuple[str, str, tuple | None]] = [(f"color:{n}", n[:3], c) for n, c in cfg.colors]
        specs += [("eraser", "ERASE", None)]
        specs += [(f"size:{i}", "", None) for i in range(len(cfg.brush_sizes))]
        specs += [
            ("undo", "UNDO", None),
            ("redo", "REDO", None),
            ("clear", "CLEAR", None),
            ("save", "SAVE", None),
            ("view", "VIEW", None),
        ]
        bw = width / len(specs)
        h = cfg.toolbar_h
        self.buttons = [
            Button(a, (int(i * bw), 0, int((i + 1) * bw) - int(i * bw), h), lbl, col)
            for i, (a, lbl, col) in enumerate(specs)
        ]

    def hit(self, p) -> Button | None:
        for b in self.buttons:
            if b.contains(p):
                return b
        return None

    def in_toolbar(self, p) -> bool:
        return p is not None and p[1] < self.cfg.toolbar_h

    def center(self, action: str) -> tuple[int, int]:
        return next(b.center for b in self.buttons if b.action == action)

    def draw(self, img: np.ndarray, color_name: str, size_idx: int, eraser: bool, hovered: str | None) -> None:
        h = self.cfg.toolbar_h
        roi = img[:h]
        roi[:] = (roi.astype(np.float32) * 0.35 + 40).astype(np.uint8)  # darkened strip
        for b in self.buttons:
            x, y, w, bh = b.rect
            active = (
                (b.action == f"color:{color_name}" and not eraser)
                or (b.action == "eraser" and eraser)
                or b.action == f"size:{size_idx}"
            )
            if b.color is not None:
                cv2.circle(img, b.center, min(w, bh) // 2 - 7, b.color, -1, cv2.LINE_AA)
            elif b.action.startswith("size:"):
                r = max(2, self.cfg.brush_sizes[int(b.action[5:])] // 2 + 1)
                cv2.circle(img, b.center, r, (235, 235, 235), -1, cv2.LINE_AA)
            else:
                (tw, th), _ = cv2.getTextSize(b.label, FONT, 0.36, 1)
                cv2.putText(
                    img, b.label, (x + (w - tw) // 2, y + (bh + th) // 2), FONT, 0.36, (235, 235, 235), 1, cv2.LINE_AA
                )
            if active:
                cv2.rectangle(img, (x + 2, y + 2), (x + w - 3, y + bh - 3), (0, 255, 255), 2)
            if hovered == b.action:
                cv2.rectangle(img, (x + 1, y + 1), (x + w - 2, y + bh - 2), (255, 255, 255), 1)
            cv2.line(img, (x + w - 1, 6), (x + w - 1, bh - 6), (90, 90, 90), 1)


class DwellClicker:
    """Fires a button once after the cursor stays on it ``dwell_s`` seconds."""

    def __init__(self, dwell_s: float, cooldown_s: float) -> None:
        self.dwell_s, self.cooldown_s = dwell_s, cooldown_s
        self.current: str | None = None
        self.start = 0.0
        self.fired = False
        self.last_fire = -1e9

    def update(self, action: str | None, t: float) -> tuple[str | None, float]:
        """Returns (fired_action, progress 0..1)."""
        if action != self.current:
            self.current, self.start, self.fired = action, t, False
        if action is None or self.fired:  # must leave the button before it can fire again
            return None, 0.0
        start = max(self.start, self.last_fire + self.cooldown_s)  # no clicks during cooldown
        progress = max(0.0, (t - start) / self.dwell_s)
        if progress >= 1.0:
            self.fired, self.last_fire = True, t
            return action, 1.0
        return None, progress


def draw_progress_ring(img, center, progress: float, radius: int = 20, color=(0, 255, 255), thickness: int = 4) -> None:
    c = (int(center[0]), int(center[1]))
    cv2.circle(img, c, radius, (80, 80, 80), 1, cv2.LINE_AA)
    cv2.ellipse(img, c, (radius, radius), -90, 0, 360 * min(1.0, progress), color, thickness, cv2.LINE_AA)


def draw_cursor(img, p, mode: str, color, size: int, eraser_r: int) -> None:
    if p is None:
        return
    c = (int(p[0]), int(p[1]))
    if mode == "erase":
        cv2.circle(img, c, eraser_r, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.circle(img, c, eraser_r, (0, 0, 0), 1, cv2.LINE_AA)
    elif mode == "draw":
        cv2.circle(img, c, max(3, size // 2 + 2), color, -1, cv2.LINE_AA)
        cv2.circle(img, c, max(3, size // 2 + 2) + 2, (255, 255, 255), 1, cv2.LINE_AA)
    else:
        cv2.circle(img, c, 9, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.circle(img, c, 2, (255, 255, 255), -1, cv2.LINE_AA)


def draw_hud(img, lines: list[str], origin=(8, None)) -> None:
    """Semi-transparent multi-line text box in the bottom-left corner."""
    h = img.shape[0]
    lh = 18
    box_h = lh * len(lines) + 8
    y0 = h - box_h - 6 if origin[1] is None else origin[1]
    w = max(cv2.getTextSize(s, FONT, 0.45, 1)[0][0] for s in lines) + 14
    roi = img[y0 : y0 + box_h, origin[0] : origin[0] + w]
    roi[:] = (roi.astype(np.float32) * 0.45).astype(np.uint8)
    for i, s in enumerate(lines):
        cv2.putText(img, s, (origin[0] + 7, y0 + 18 + i * lh), FONT, 0.45, (255, 255, 255), 1, cv2.LINE_AA)


def draw_banner(img, text: str, color=(0, 255, 255)) -> None:
    (tw, th), _ = cv2.getTextSize(text, FONT, 0.9, 2)
    x, y = (img.shape[1] - tw) // 2, img.shape[0] // 2
    cv2.rectangle(img, (x - 12, y - th - 12), (x + tw + 12, y + 12), (0, 0, 0), -1)
    cv2.putText(img, text, (x, y), FONT, 0.9, color, 2, cv2.LINE_AA)


def debug_thumbnails(img: np.ndarray, masks: dict[str, np.ndarray], width: int, top: int) -> None:
    """Stack intermediate masks as labelled thumbnails along the right edge."""
    y = top
    for name, m in masks.items():
        th = int(m.shape[0] * width / m.shape[1])
        if y + th > img.shape[0]:
            break
        small = cv2.resize(m, (width, th), interpolation=cv2.INTER_NEAREST)
        if small.ndim == 2:
            small = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)
        x = img.shape[1] - width - 4
        img[y : y + th, x : x + width] = small
        cv2.rectangle(img, (x, y), (x + width - 1, y + th - 1), (0, 255, 255), 1)
        cv2.putText(img, name, (x + 4, y + 14), FONT, 0.42, (0, 255, 255), 1, cv2.LINE_AA)
        y += th + 4


def paste_preview(img: np.ndarray, preview: np.ndarray, scale: float) -> None:
    """Small camera preview in the bottom-right corner (whiteboard view)."""
    h, w = img.shape[:2]
    pw, ph = int(w * scale), int(h * scale)
    small = cv2.resize(preview, (pw, ph), interpolation=cv2.INTER_AREA)
    img[h - ph - 6 : h - 6, w - pw - 6 : w - 6] = small
    cv2.rectangle(img, (w - pw - 7, h - ph - 7), (w - 6, h - 6), (60, 60, 60), 1)
