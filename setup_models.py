"""Download the MediaPipe HandLandmarker model into models/.

Usage:  python setup_models.py [--force]
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
MODEL_PATH = Path(__file__).resolve().parent / "models" / "hand_landmarker.task"


def download(force: bool = False) -> Path:
    """Download the model once and cache it in models/."""
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    if MODEL_PATH.exists() and MODEL_PATH.stat().st_size > 1_000_000 and not force:
        print(f"[setup] model already present: {MODEL_PATH}")
        return MODEL_PATH
    print(f"[setup] downloading {MODEL_URL}")
    tmp = MODEL_PATH.with_suffix(".part")
    urllib.request.urlretrieve(MODEL_URL, tmp)
    tmp.replace(MODEL_PATH)
    digest = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()[:16]
    print(f"[setup] saved {MODEL_PATH} ({MODEL_PATH.stat().st_size / 1e6:.1f} MB, sha256 {digest}...)")
    return MODEL_PATH


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true", help="re-download even if cached")
    try:
        download(ap.parse_args().force)
    except Exception as exc:  # network errors etc.
        print(f"[setup] download failed: {exc}\nDownload manually from {MODEL_URL} into {MODEL_PATH}")
        sys.exit(1)
