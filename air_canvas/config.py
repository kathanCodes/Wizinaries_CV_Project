"""Central configuration: every threshold / tunable parameter of the project lives here.

The values are plain dataclass fields so they can be changed from code, tests or a JSON
override file (``Config.load_overrides``) without touching the algorithms.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "output"
RESULTS_DIR = ROOT / "results"

BGR = tuple[int, int, int]


@dataclass
class CaptureConfig:
    width: int = 640
    height: int = 480
    fps: int = 30
    mirror: bool = True  # selfie view: moving the hand right moves the cursor right


@dataclass
class PreprocessConfig:
    resize_width: int | None = None  # None = keep capture resolution
    blur_ksize: int = 5  # Gaussian kernel (odd); 0 disables blur
    clahe_clip: float = 2.0  # CLAHE contrast limit
    clahe_tile: int = 8  # CLAHE tile grid (tile x tile)


@dataclass
class MediaPipeConfig:
    model_path: Path = MODELS_DIR / "hand_landmarker.task"
    num_hands: int = 1
    min_detection_conf: float = 0.5
    min_presence_conf: float = 0.5
    min_tracking_conf: float = 0.5


@dataclass
class ColorConfig:
    # Default range = a blue marker cap. OpenCV hue is 0..179; if h_lower > h_upper the
    # range wraps around 180 (needed for red markers).
    hsv_lower: tuple[int, int, int] = (100, 120, 70)
    hsv_upper: tuple[int, int, int] = (130, 255, 255)
    open_ksize: int = 5
    close_ksize: int = 7
    min_area: int = 120  # px^2; smaller blobs are treated as noise
    tip_mode: str = "centroid"  # "centroid" or "top"
    calib_path: Path = DATA_DIR / "color_calib.json"


@dataclass
class SkinConfig:
    # Classic YCrCb skin box (Chai & Ngan 1999): Cr in [133,173], Cb in [77,127].
    ycrcb_lower: tuple[int, int, int] = (0, 133, 77)
    ycrcb_upper: tuple[int, int, int] = (255, 173, 127)
    open_ksize: int = 3
    close_ksize: int = 7
    min_area: int = 2500  # px^2
    use_bgsub: bool = False  # AND the skin mask with an MOG2 foreground mask
    bgsub_history: int = 300
    bgsub_var_threshold: float = 25.0
    bgsub_warmup_frames: int = 30  # learn the (empty) background quickly at start-up...
    bgsub_warmup_rate: float = 0.05
    bgsub_learning_rate: float = 0.0002  # ...then adapt very slowly so a still hand is not absorbed
    defect_min_depth_ratio: float = 1.2  # defect depth must exceed ratio * palm radius
    defect_max_angle_deg: float = 95.0  # angle between fingers at the defect point
    one_finger_ratio: float = 2.5  # tip farther than ratio*palm radius => one finger up
    tip_above_palm_ratio: float = 0.3  # fingertip candidates must satisfy y < cy + ratio*r
    calib_path: Path = DATA_DIR / "skin_calib.json"


@dataclass
class GestureConfig:
    mode: str = "rules"  # "rules" or "model"
    debounce_frames: int = 4  # gesture must be stable this many frames
    finger_extend_ratio: float = 1.05  # |tip-wrist| > ratio*|pip-wrist|  => finger up
    thumb_extend_ratio: float = 0.95  # |thumbtip-pinkyMCP| / palm > ratio => thumb up
    pinch_ratio: float = 0.30  # |thumbtip-indextip| / palm < ratio => pinch
    pinch_min_index_reach: float = 1.15  # |index tip - wrist| / palm must exceed this (not a fist)
    pen_mode: str = "index"  # "index" (index-only draws) or "pinch" (pinch draws)
    clear_hold_s: float = 1.0
    model_path: Path = MODELS_DIR / "gesture_clf.joblib"
    rotation_normalize: bool = True
    min_model_proba: float = 0.55  # below this, the model says "unknown"


@dataclass
class FilterConfig:
    ema_alpha: float = 0.45
    oneeuro_min_cutoff: float = 1.2  # Hz
    oneeuro_beta: float = 0.015  # speed coefficient (pixel units)
    oneeuro_d_cutoff: float = 1.0  # Hz
    kalman_accel_std: float = 1500.0  # px/s^2 process noise (white acceleration)
    kalman_meas_std: float = 3.0  # px measurement noise
    kalman_max_missed: int = 5  # frames to coast on prediction when detection fails


@dataclass
class FlowConfig:
    win_size: int = 21
    max_level: int = 3
    fb_max_error: float = 1.5  # px; forward-backward error threshold
    patch_radius: int = 12  # track a small grid of points around the fingertip
    grid_step: int = 4
    min_good_points: int = 4
    min_good_ratio: float = 0.4  # at least 40 % of the support points must survive the FB check


@dataclass
class SurfaceConfig:
    board_w: int = 800
    board_h: int = 566  # ~A4 aspect
    aruco_dict: str = "DICT_4X4_50"
    min_quad_area_ratio: float = 0.08  # auto paper detection: quad must cover 8% of frame


@dataclass
class UIConfig:
    toolbar_h: int = 54
    dwell_s: float = 0.4
    dwell_cooldown_s: float = 0.8
    colors: tuple[tuple[str, BGR], ...] = (
        ("black", (30, 30, 30)),
        ("red", (40, 40, 220)),
        ("green", (60, 170, 40)),
        ("blue", (220, 110, 30)),
        ("yellow", (0, 210, 240)),
        ("purple", (170, 50, 150)),
    )
    brush_sizes: tuple[int, int, int] = (3, 7, 14)
    eraser_radius: int = 26
    preview_scale: float = 0.28  # camera thumbnail in whiteboard view
    debug_thumb_w: int = 176


@dataclass
class Config:
    capture: CaptureConfig = field(default_factory=CaptureConfig)
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    mediapipe: MediaPipeConfig = field(default_factory=MediaPipeConfig)
    color: ColorConfig = field(default_factory=ColorConfig)
    skin: SkinConfig = field(default_factory=SkinConfig)
    gesture: GestureConfig = field(default_factory=GestureConfig)
    filters: FilterConfig = field(default_factory=FilterConfig)
    flow: FlowConfig = field(default_factory=FlowConfig)
    surface: SurfaceConfig = field(default_factory=SurfaceConfig)
    ui: UIConfig = field(default_factory=UIConfig)

    def load_overrides(self, path: str | Path) -> "Config":
        """Apply ``{"section": {"field": value}}`` overrides from a JSON file."""
        data = json.loads(Path(path).read_text())
        for section, values in data.items():
            target = getattr(self, section)
            for key, val in values.items():
                cur = getattr(target, key)
                if isinstance(cur, tuple):
                    val = tuple(tuple(v) if isinstance(v, list) else v for v in val)
                elif isinstance(cur, Path):
                    val = Path(val)
                setattr(target, key, val)
        return self

    def to_dict(self) -> dict:
        def conv(o):
            if is_dataclass(o):
                return {f.name: conv(getattr(o, f.name)) for f in fields(o)}
            if isinstance(o, Path):
                return str(o)
            if isinstance(o, tuple):
                return [conv(x) for x in o]
            return o

        return conv(self)


# Gesture labels shared by rules, learned model and the app.
DRAW, HOVER, ERASE, PALM, FIST, PINCH, NONE = "draw", "hover", "erase", "palm", "fist", "pinch", "none"
GESTURE_CLASSES = (DRAW, HOVER, ERASE, PALM, FIST, PINCH)
