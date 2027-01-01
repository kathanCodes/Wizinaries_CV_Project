"""Real-surface mode: map the fingertip from camera pixels onto a rectified board via a homography.

A plane seen by a pinhole camera is related to its fronto-parallel image by a 3x3
homography H (8 DoF):  [u', v', w']^T = H [u, v, 1]^T,  board point = (u'/w', v'/w').
Each correspondence (x, y) <-> (x', y') gives two linear equations in the 9 entries h of H:
    [-x, -y, -1,  0,  0,  0, x'x, x'y, x'] h = 0
    [ 0,  0,  0, -x, -y, -1, y'x, y'y, y'] h = 0
Four corners give 8 equations; the Direct Linear Transform takes h as the null vector
(smallest singular vector of the stacked 8x9 matrix). cv2.findHomography does this
(with point normalisation; RANSAC when >4 noisy points are given).

Corners come from mouse clicks, four ArUco markers (ids 0..3 placed TL, TR, BR, BL) or
automatic detection of the largest bright quadrilateral (a sheet of paper).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from .config import SurfaceConfig

Point = tuple[float, float]


def order_corners(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as top-left, top-right, bottom-right, bottom-left."""
    pts = np.asarray(pts, np.float32).reshape(4, 2)
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()  # x+y, y-x
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], np.float32)


class SurfaceMapper:
    def __init__(self, cfg: SurfaceConfig) -> None:
        self.cfg = cfg
        self.size = (cfg.board_w, cfg.board_h)
        self.corners: list[Point] = []
        self.H: np.ndarray | None = None
        self.H_inv: np.ndarray | None = None
        self._aruco = None

    @property
    def ready(self) -> bool:
        return self.H is not None

    def reset(self) -> None:
        self.corners, self.H, self.H_inv = [], None, None

    def add_corner(self, p: Point) -> None:
        """Mouse-click corner collection; computes H after the 4th click."""
        if len(self.corners) >= 4:
            self.reset()
        self.corners.append((float(p[0]), float(p[1])))
        if len(self.corners) == 4:
            self.set_corners(np.array(self.corners))

    def set_corners(self, pts: np.ndarray) -> None:
        src = order_corners(pts)
        w, h = self.size
        dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
        self.corners = [tuple(map(float, p)) for p in src]
        self.H, _ = cv2.findHomography(src, dst)  # exact DLT for 4 points
        self.H_inv = np.linalg.inv(self.H)

    def map_point(self, p: Point | None) -> Point | None:
        """Camera pixel -> board coordinates (None if not calibrated)."""
        if p is None or self.H is None:
            return None
        q = cv2.perspectiveTransform(np.array([[p]], np.float32), self.H)[0, 0]
        return float(q[0]), float(q[1])

    def inside(self, q: Point | None, margin: float = 0.0) -> bool:
        return q is not None and -margin <= q[0] < self.size[0] + margin and -margin <= q[1] < self.size[1] + margin

    def rectify(self, frame: np.ndarray) -> np.ndarray:
        """Bird's-eye view of the surface (warp with H)."""
        return cv2.warpPerspective(frame, self.H, self.size)

    def to_camera(self, img: np.ndarray, frame_size: tuple[int, int], interp=cv2.INTER_LINEAR) -> np.ndarray:
        """Warp a board-space image back into the camera view (warp with H^-1)."""
        return cv2.warpPerspective(img, self.H_inv, frame_size, flags=interp)

    # ------------------------------------------------------------------ auto detection
    def detect_aruco(self, frame: np.ndarray) -> bool:
        """Four ArUco markers with ids 0,1,2,3 at TL,TR,BR,BL; use each marker's outer corner."""
        if self._aruco is None:
            d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, self.cfg.aruco_dict))
            self._aruco = cv2.aruco.ArucoDetector(d, cv2.aruco.DetectorParameters())
        corners, ids, _ = self._aruco.detectMarkers(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        if ids is None:
            return False
        found = {int(i): c.reshape(4, 2) for i, c in zip(ids.ravel(), corners, strict=False)}
        if not all(k in found for k in range(4)):
            return False
        # Marker corner order is TL, TR, BR, BL of the marker itself -> take the outer one.
        pts = np.array([found[0][0], found[1][1], found[2][2], found[3][3]])
        self.set_corners(pts)
        return True

    def detect_paper(self, frame: np.ndarray) -> bool:
        """Largest convex 4-gon from Canny edges (e.g. a white sheet on a darker desk)."""
        gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        edges = cv2.dilate(cv2.Canny(gray, 50, 150), None, iterations=1)
        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        min_area = self.cfg.min_quad_area_ratio * frame.shape[0] * frame.shape[1]
        best, best_area = None, 0.0
        for c in contours:
            approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
            area = cv2.contourArea(approx)
            if len(approx) == 4 and cv2.isContourConvex(approx) and area > max(min_area, best_area):
                best, best_area = approx, area
        if best is None:
            return False
        self.set_corners(best.reshape(4, 2))
        return True

    def auto_detect(self, frame: np.ndarray) -> str | None:
        if self.detect_aruco(frame):
            return "aruco"
        if self.detect_paper(frame):
            return "paper"
        return None

    def draw(self, frame: np.ndarray) -> None:
        for p in self.corners:
            cv2.circle(frame, (int(p[0]), int(p[1])), 6, (0, 200, 255), -1)
        if len(self.corners) == 4:
            cv2.polylines(frame, [np.int32(self.corners)], True, (0, 200, 255), 2, cv2.LINE_AA)
        elif self.corners:
            cv2.putText(
                frame,
                f"click corner {len(self.corners) + 1}/4 (TL,TR,BR,BL)",
                (10, frame.shape[0] - 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 200, 255),
                2,
            )


def make_aruco_sheet(path: Path, cfg: SurfaceConfig | None = None, size=(1754, 1240), marker_px=220) -> Path:
    """Write a printable A4-landscape sheet with ArUco markers 0..3 in the corners."""
    cfg = cfg or SurfaceConfig()
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, cfg.aruco_dict))
    sheet = np.full((size[1], size[0]), 255, np.uint8)
    m = 40
    pos = [
        (m, m),
        (size[0] - m - marker_px, m),
        (size[0] - m - marker_px, size[1] - m - marker_px),
        (m, size[1] - m - marker_px),
    ]
    for i, (x, y) in enumerate(pos):
        sheet[y : y + marker_px, x : x + marker_px] = cv2.aruco.generateImageMarker(d, i, marker_px)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), sheet)
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Generate the printable ArUco board sheet")
    ap.add_argument("--out", default="output/aruco_sheet.png")
    print("wrote", make_aruco_sheet(Path(ap.parse_args().out)))
