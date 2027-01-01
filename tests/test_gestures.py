"""Rule-based fingers-up logic, landmark normalisation, debouncing and the learned classifier."""

import math

import numpy as np
import pytest

from air_canvas.config import DRAW, ERASE, FIST, GESTURE_CLASSES, HOVER, PALM, PINCH, GestureConfig
from air_canvas.gestures import GestureRecognizer, rules
from air_canvas.gestures.debounce import Debouncer
from air_canvas.gestures.features import landmark_features, normalize_landmarks
from air_canvas.synthetic import make_hand
from air_canvas.trackers.base import HandObservation

CFG = GestureConfig()
EXPECTED_UP = {
    DRAW: [False, True, False, False, False],
    HOVER: [False, True, True, False, False],
    ERASE: [False, True, True, True, False],
    PALM: [True, True, True, True, True],
    FIST: [False, False, False, False, False],
}


def hand_made_right_point() -> np.ndarray:
    """A hand-typed (not generated) right hand, index finger pointing up, image coords."""
    pts = [
        (320, 400),  # 0 wrist
        (285, 380),
        (265, 350),
        (285, 330),
        (305, 325),  # thumb folded over palm
        (295, 320),
        (292, 270),
        (290, 240),
        (289, 215),  # index extended
        (320, 315),
        (322, 300),
        (320, 330),
        (318, 340),  # middle curled
        (343, 320),
        (345, 305),
        (342, 333),
        (340, 342),  # ring curled
        (362, 330),
        (364, 318),
        (361, 340),
        (358, 348),  # pinky curled
    ]
    return np.array([(x, y, 0.0) for x, y in pts], float)


def mirror(lm: np.ndarray) -> np.ndarray:
    out = lm.copy()
    out[:, 0] = 640 - out[:, 0]
    return out


def test_hand_made_fixture_right_and_left():
    lm = hand_made_right_point()
    assert rules.fingers_up(lm, CFG, "Right") == EXPECTED_UP[DRAW]
    assert rules.classify(lm, CFG, "Right") == DRAW
    left = mirror(lm)  # a left hand is the mirror image of a right hand
    assert rules.fingers_up(left, CFG, "Left") == EXPECTED_UP[DRAW]
    assert rules.classify(left, CFG, "Left") == DRAW


@pytest.mark.parametrize("gesture", list(EXPECTED_UP))
@pytest.mark.parametrize("hand", ["Left", "Right"])
@pytest.mark.parametrize("angle", [-35, 0, 40])
def test_fingers_up_both_hands_rotated(gesture, hand, angle):
    lm = make_hand(gesture, wrist=(320, 360), palm_px=90, angle_deg=angle, handedness=hand)
    assert rules.fingers_up(lm, CFG, hand) == EXPECTED_UP[gesture]
    assert rules.classify(lm, CFG, hand) == gesture


def test_pinch_and_fist_are_distinct():
    pinch = make_hand(PINCH, wrist=(300, 300), palm_px=80)
    fist = make_hand(FIST, wrist=(300, 300), palm_px=80)
    assert rules.is_pinch(pinch, CFG)
    assert not rules.is_pinch(fist, CFG)
    assert rules.classify(pinch, CFG) == PINCH


def test_rules_scale_invariant():
    small = make_hand(HOVER, wrist=(300, 300), palm_px=40)
    big = make_hand(HOVER, wrist=(300, 300), palm_px=200)
    assert rules.classify(small, CFG) == rules.classify(big, CFG) == HOVER


def test_normalization_translation_scale_rotation_invariant():
    a = make_hand(ERASE, wrist=(100, 200), palm_px=60, angle_deg=0)
    b = make_hand(ERASE, wrist=(400, 300), palm_px=150, angle_deg=50)
    na, nb = normalize_landmarks(a, rotate=True), normalize_landmarks(b, rotate=True)
    assert np.allclose(na, nb, atol=1e-6)
    assert np.allclose(na[0], 0)  # wrist at origin
    assert math.isclose(np.linalg.norm(na[9]), 1.0, abs_tol=1e-9)  # palm size = 1
    assert na[9, 1] < 0 and abs(na[9, 0]) < 1e-9  # wrist->middle MCP points up
    # without rotation normalisation the rotated hand differs
    assert not np.allclose(normalize_landmarks(a, rotate=False), normalize_landmarks(b, rotate=False), atol=1e-3)


def test_left_hand_mirrored_onto_right():
    r = make_hand(DRAW, wrist=(300, 300), handedness="Right")
    l_ = make_hand(DRAW, wrist=(300, 300), handedness="Left")
    assert np.allclose(landmark_features(r, True, "Right"), landmark_features(l_, True, "Left"), atol=1e-5)


def test_debounce_requires_n_stable_frames():
    d = Debouncer(3, initial="none")
    assert [d.update(x) for x in ["draw", "draw", "hover", "draw", "draw", "draw", "draw"]] == [
        "none",
        "none",
        "none",
        "none",
        "none",
        "draw",
        "draw",
    ]
    # a single-frame glitch never switches the state
    assert [d.update(x) for x in ["fist", "draw", "draw"]] == ["draw", "draw", "draw"]


def test_recognizer_uses_hint_for_classical_trackers():
    rec = GestureRecognizer(CFG, "rules")
    assert rec(HandObservation(detected=True, fingertip=(1, 1), gesture_hint=ERASE)) == ERASE
    assert rec(HandObservation(detected=False)) == "none"


def test_model_classifier_on_synthetic_data(tmp_path):
    """Small end-to-end train + predict with an MLP on normalised features."""
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(0)
    X, y = [], []
    for k in range(600):
        g = GESTURE_CLASSES[k % len(GESTURE_CLASSES)]
        lm = make_hand(g, rng, wrist=(300, 300), variation=0.6, noise=0.02, handedness="Right" if k % 2 else "Left")
        X.append(landmark_features(lm, True, "Right" if k % 2 else "Left"))
        y.append(g)
    X, y = np.array(X), np.array(y)
    clf = make_pipeline(StandardScaler(), MLPClassifier((32,), max_iter=800, random_state=0)).fit(X[:450], y[:450])
    assert (clf.predict(X[450:]) == y[450:]).mean() > 0.9


def test_train_save_none_leaves_the_deployed_model_untouched(tmp_path, monkeypatch):
    """Evaluation runs training with --save none; it must not write models/gesture_clf.joblib."""
    from air_canvas.gestures import train
    from air_canvas.gestures.collect_data import synthesize

    data = tmp_path / "g.csv"
    synthesize(300, data)
    written = []
    monkeypatch.setattr("joblib.dump", lambda *a, **k: written.append(a))
    rows = train.main(["--data", str(data), "--save", "none", "--out", str(tmp_path)])
    assert {r["method"] for r in rows} == {"rules", "mlp", "svm", "knn"}
    assert written == [] and (tmp_path / "gesture_metrics.csv").exists()
