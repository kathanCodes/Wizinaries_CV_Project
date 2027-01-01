"""Vector stroke model with undo/redo, rendering and PNG export."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

Point = tuple[float, float]


@dataclass(frozen=True)
class Stroke:
    """A finished stroke. ``kind`` is "pen" or "erase" (erasing is stored as data too)."""

    points: tuple[Point, ...]
    color: tuple[int, int, int]
    thickness: int
    kind: str = "pen"


@dataclass
class _Active:
    points: list[Point] = field(default_factory=list)
    color: tuple[int, int, int] = (0, 0, 0)
    thickness: int = 4
    kind: str = "pen"


class Canvas:
    """Strokes are vectors; rendering produces a BGR colour layer and an alpha mask.

    Undo/redo stores snapshots of the (immutable) stroke list, so every committed change -
    a new stroke, an eraser stroke or a clear - is one undo step.
    """

    def __init__(self, size: tuple[int, int], min_point_dist: float = 1.5) -> None:
        self.size = size  # (w, h)
        self.strokes: list[Stroke] = []
        self.undo_stack: list[list[Stroke]] = []
        self.redo_stack: list[list[Stroke]] = []
        self.active: _Active | None = None
        self.min_point_dist = min_point_dist
        self._cache: tuple[np.ndarray, np.ndarray] | None = None

    # ------------------------------------------------------------------ editing
    def begin_stroke(self, color, thickness: int, kind: str = "pen") -> None:
        self.end_stroke()
        self.active = _Active([], tuple(int(c) for c in color), int(thickness), kind)

    def add_point(self, p: Point) -> None:
        if self.active is None:
            return
        pts = self.active.points
        if pts and (p[0] - pts[-1][0]) ** 2 + (p[1] - pts[-1][1]) ** 2 < self.min_point_dist**2:
            return  # ignore sub-pixel repeats
        pts.append((float(p[0]), float(p[1])))

    def end_stroke(self) -> None:
        if self.active is not None and self.active.points:
            a = self.active
            self._commit(self.strokes + [Stroke(tuple(a.points), a.color, a.thickness, a.kind)])
        self.active = None

    def clear(self) -> None:
        self.end_stroke()
        if self.strokes:
            self._commit([])

    def _commit(self, new: list[Stroke]) -> None:
        self.undo_stack.append(self.strokes)
        self.redo_stack.clear()
        self.strokes = new
        self._cache = None

    def undo(self) -> bool:
        self.end_stroke()
        if not self.undo_stack:
            return False
        self.redo_stack.append(self.strokes)
        self.strokes = self.undo_stack.pop()
        self._cache = None
        return True

    def redo(self) -> bool:
        if not self.redo_stack:
            return False
        self.undo_stack.append(self.strokes)
        self.strokes = self.redo_stack.pop()
        self._cache = None
        return True

    @property
    def drawing(self) -> bool:
        return self.active is not None

    # ------------------------------------------------------------------ rendering
    @staticmethod
    def _draw(color_img: np.ndarray, alpha: np.ndarray, pts, color, thick: int, kind: str) -> None:
        ip = [(int(round(x * 4)), int(round(y * 4))) for x, y in pts]  # 2 bits sub-pixel precision
        a_val = 0 if kind == "erase" else 255
        if len(ip) == 1:
            cv2.circle(alpha, ip[0], thick * 2, a_val, -1, cv2.LINE_AA, shift=2)
            if kind != "erase":
                cv2.circle(color_img, ip[0], thick * 2 + 4, color, -1, cv2.LINE_8, shift=2)
            return
        for a, b in zip(ip[:-1], ip[1:], strict=False):
            # OpenCV draws thick lines with round caps -> round joins between segments.
            cv2.line(alpha, a, b, a_val, thick, cv2.LINE_AA, shift=2)
            if kind != "erase":
                # colour layer drawn slightly wider without AA; the AA alpha mask gives smooth edges
                cv2.line(color_img, a, b, color, thick + 2, cv2.LINE_8, shift=2)

    def render_layer(self) -> tuple[np.ndarray, np.ndarray]:
        """(colour BGR, alpha uint8) of all strokes, incl. the active one."""
        if self._cache is None:
            w, h = self.size
            col, al = np.zeros((h, w, 3), np.uint8), np.zeros((h, w), np.uint8)
            for s in self.strokes:
                self._draw(col, al, s.points, s.color, s.thickness, s.kind)
            self._cache = (col, al)
        col, al = self._cache
        if self.active is not None and self.active.points:
            col, al = col.copy(), al.copy()
            a = self.active
            self._draw(col, al, a.points, a.color, a.thickness, a.kind)
        return col, al

    def composite(self, background: np.ndarray, layer: tuple[np.ndarray, np.ndarray] | None = None) -> np.ndarray:
        """Alpha-blend the stroke layer over ``background`` (same size)."""
        col, al = layer or self.render_layer()
        # out = bg * (1 - a) + col * a, computed with saturating uint8 OpenCV ops (fast).
        a3 = cv2.merge((al, al, al))
        return cv2.add(
            cv2.multiply(background, cv2.bitwise_not(a3), scale=1 / 255.0), cv2.multiply(col, a3, scale=1 / 255.0)
        )

    def render_board(self, bg=(255, 255, 255)) -> np.ndarray:
        w, h = self.size
        return self.composite(np.full((h, w, 3), bg, np.uint8))

    def save_png(self, out_dir: Path, background: np.ndarray | None = None) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"air_canvas_{time.strftime('%Y%m%d_%H%M%S')}.png"
        img = self.composite(background) if background is not None else self.render_board()
        cv2.imwrite(str(path), img)
        return path
