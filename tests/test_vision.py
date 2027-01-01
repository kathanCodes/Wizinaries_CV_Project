"""Classical trackers (convexity-defect finger counting, colour marker), homography and preprocessing."""

import cv2
import numpy as np
import pytest

from air_canvas.config import DRAW, ERASE, FIST, HOVER, PALM, ColorConfig, PreprocessConfig, SkinConfig, SurfaceConfig
from air_canvas.preprocess import Preprocessor, apply_clahe
from air_canvas.surface import SurfaceMapper, make_aruco_sheet, order_corners
from air_canvas.synthetic import make_hand, render_hand
from air_canvas.trackers.tracker_color import ColorTracker
from air_canvas.trackers.tracker_skin import FINGERS_TO_GESTURE, SkinTracker, analyse_hand_mask


def hand_mask(gesture, angle=0.0, palm=90.0) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic binary hand mask (drawn hand, threshold) + its landmarks."""
    lm = make_hand(gesture, tip=None, wrist=(320, 400), palm_px=palm, angle_deg=angle)
    img = np.zeros((480, 640, 3), np.uint8)
    render_hand(img, lm, skin=(255, 255, 255))
    return (cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) > 127).astype(np.uint8) * 255, lm


@pytest.mark.parametrize("gesture,counts", [(FIST, {0}), (DRAW, {1}), (HOVER, {2}), (ERASE, {3}), (PALM, {4, 5})])
@pytest.mark.parametrize("angle", [-15, 0, 15])
def test_convexity_defect_finger_count(gesture, counts, angle):
    """Open palm may give 4: the thumb-index valley can exceed the angle limit; 4 and 5 both map to PALM."""
    mask, lm = hand_mask(gesture, angle)
    res = analyse_hand_mask(mask, SkinConfig())
    assert res.found
    assert res.finger_count in counts
    assert FINGERS_TO_GESTURE[res.finger_count] == gesture


def test_fingertip_is_farthest_hull_point_near_index_tip():
    mask, lm = hand_mask(DRAW)
    res = analyse_hand_mask(mask, SkinConfig())
    assert np.hypot(res.fingertip[0] - lm[8, 0], res.fingertip[1] - lm[8, 1]) < 6


def test_small_blobs_rejected():
    mask = np.zeros((240, 320), np.uint8)
    cv2.circle(mask, (100, 100), 10, 255, -1)
    assert not analyse_hand_mask(mask, SkinConfig()).found


def test_skin_tracker_on_rendered_hand():
    lm = make_hand(HOVER, wrist=(320, 420), palm_px=90)
    img = np.full((480, 640, 3), (180, 185, 190), np.uint8)
    render_hand(img, lm)
    obs = SkinTracker(SkinConfig(calib_path=SkinConfig().calib_path.with_name("_none.json"))).process(img, 0)
    assert obs.detected and obs.finger_count == 2 and obs.gesture_hint == HOVER


def test_color_tracker_centroid_and_noise_rejection():
    cfg = ColorConfig(calib_path=ColorConfig().calib_path.with_name("_none.json"))
    img = np.full((240, 320, 3), 200, np.uint8)
    cv2.circle(img, (210, 80), 12, (200, 80, 20), -1)  # blue marker
    cv2.circle(img, (40, 40), 2, (200, 80, 20), -1)  # tiny blue speck (noise)
    obs = ColorTracker(cfg).process(img, 0)
    assert obs.detected and obs.gesture_hint == DRAW
    assert abs(obs.fingertip[0] - 210) < 1.5 and abs(obs.fingertip[1] - 80) < 1.5
    assert not ColorTracker(cfg).process(np.full((240, 320, 3), 200, np.uint8), 0).detected


def test_homography_maps_known_points():
    m = SurfaceMapper(SurfaceConfig(board_w=400, board_h=300))
    corners = np.array([[100, 50], [500, 80], [560, 420], [60, 400]], np.float32)
    m.set_corners(corners[[2, 0, 3, 1]])  # any order is accepted
    for c, b in zip(corners, [(0, 0), (399, 0), (399, 299), (0, 299)]):
        q = m.map_point(tuple(c))
        assert np.allclose(q, b, atol=1e-3)
    # a projective map sends the intersection of the quad's diagonals to the board centre
    p1, p2, p3, p4 = corners
    d1, d2 = p3 - p1, p4 - p2
    s = np.linalg.solve(np.array([d1, -d2]).T, p2 - p1)[0]
    centre = p1 + s * d1
    assert np.allclose(m.map_point(tuple(centre)), (199.5, 149.5), atol=1e-2)
    assert m.inside(m.map_point(tuple(centre))) and not m.inside(m.map_point((5.0, 5.0)))


def test_order_corners():
    pts = np.array([[10, 90], [90, 10], [10, 10], [90, 90]], np.float32)
    assert np.allclose(order_corners(pts), [[10, 10], [90, 10], [90, 90], [10, 90]])


def test_aruco_auto_detection(tmp_path):
    sheet = cv2.imread(str(make_aruco_sheet(tmp_path / "sheet.png")), cv2.IMREAD_GRAYSCALE)
    h, w = sheet.shape
    dst = np.array([[120, 90], [520, 70], [580, 420], [80, 400]], np.float32)
    H = cv2.getPerspectiveTransform(np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32), dst)
    frame = cv2.warpPerspective(sheet, H, (640, 480), borderValue=90)
    m = SurfaceMapper(SurfaceConfig())
    assert m.auto_detect(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)) == "aruco"
    # outer corners of the markers are close to the warped sheet corners (40 px margin on the sheet)
    expected = cv2.perspectiveTransform(
        np.array([[[40, 40], [w - 40, 40], [w - 40, h - 40], [40, h - 40]]], np.float32), H
    )[0]
    assert np.abs(np.array(m.corners) - expected).max() < 3


def test_preprocess_mirror_and_clahe():
    img = np.zeros((10, 20, 3), np.uint8)
    img[:, :5] = 255
    out = Preprocessor(PreprocessConfig(), mirror=True)(img)
    assert out[:, -5:].min() == 255 and out[:, :5].max() == 0
    dark = (np.random.default_rng(0).random((120, 160, 3)) * 40).astype(np.uint8)
    assert apply_clahe(dark).std() > dark.std()  # contrast increased
