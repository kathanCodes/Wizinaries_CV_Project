"""Stage 2 of the pipeline: frame preprocessing.

mirror -> (optional) resize -> Gaussian blur -> (optional) CLAHE on the L channel of LAB.
"""

from __future__ import annotations

import cv2
import numpy as np

from .config import PreprocessConfig


class Preprocessor:
    """Applies the configured preprocessing chain to BGR frames."""

    def __init__(self, cfg: PreprocessConfig, mirror: bool = True, clahe: bool = False) -> None:
        self.cfg = cfg
        self.mirror = mirror
        self.use_clahe = clahe
        # CLAHE = Contrast Limited Adaptive Histogram Equalisation. The image is split into
        # tiles; each tile's histogram is equalised with its counts clipped at `clipLimit`
        # (limits noise amplification), and tiles are bilinearly blended to avoid seams.
        self._clahe = cv2.createCLAHE(clipLimit=cfg.clahe_clip, tileGridSize=(cfg.clahe_tile, cfg.clahe_tile))

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        out = frame
        # 1) Mirror so the screen behaves like a mirror (selfie view).
        if self.mirror:
            out = cv2.flip(out, 1)
        # 2) Optional resize (keeps aspect ratio) to trade accuracy for speed.
        if self.cfg.resize_width and out.shape[1] != self.cfg.resize_width:
            scale = self.cfg.resize_width / out.shape[1]
            out = cv2.resize(
                out, (self.cfg.resize_width, int(round(out.shape[0] * scale))), interpolation=cv2.INTER_AREA
            )
        # 3) Optional CLAHE on lightness only, so hue/chroma (used by colour & skin
        #    segmentation) are preserved while dark images gain local contrast.
        if self.use_clahe:
            out = apply_clahe(out, self._clahe)
        return out

    def blur(self, frame: np.ndarray) -> np.ndarray:
        """Gaussian blur used before thresholding (suppresses sensor noise).

        G(x, y) = 1/(2*pi*sigma^2) * exp(-(x^2 + y^2) / (2*sigma^2)).
        Kept separate from __call__ because MediaPipe prefers the sharp image.
        """
        k = self.cfg.blur_ksize
        if k and k >= 3:
            return cv2.GaussianBlur(frame, (k | 1, k | 1), 0)
        return frame


def apply_clahe(frame: np.ndarray, clahe: cv2.CLAHE | None = None) -> np.ndarray:
    """Equalise the L channel of CIE-LAB with CLAHE and convert back to BGR."""
    clahe = clahe or cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    lab = cv2.merge((clahe.apply(l), a, b))
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
