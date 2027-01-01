"""EMA / One Euro / Kalman behaviour and Lucas-Kanade optical flow."""

import cv2
import numpy as np

from air_canvas.config import FilterConfig, FlowConfig
from air_canvas.tracking import EMAFilter, KalmanFilter2D, NoFilter, OneEuroFilter, OpticalFlowTracker, make_filter

FPS = 30.0


def run(f, pts, missing=()):
    out = []
    for i, p in enumerate(pts):
        out.append(f.update(None if i in missing else tuple(p), i / FPS))
    return out


def noisy_still(n=200, sigma=3.0, seed=0):
    return np.array([100.0, 200.0]) + np.random.default_rng(seed).normal(0, sigma, (n, 2))


def jitter(out, skip=30):
    a = np.array([o for o in out[skip:] if o is not None])
    return float(np.sqrt(np.mean(np.sum((a - a.mean(0)) ** 2, 1))))


def test_ema_formula_and_constant_input():
    f = EMAFilter(0.5)
    assert f.update((0, 0), 0) == (0, 0)
    assert f.update((10, 20), 0.033) == (5, 10)  # y = a*x + (1-a)*y_prev
    g = EMAFilter(0.3)
    out = run(g, [(7, 9)] * 20)
    assert np.allclose(out[-1], (7, 9))


def test_all_filters_reduce_jitter_on_still_hand():
    pts = noisy_still()
    cfg = FilterConfig()
    raw = jitter(run(NoFilter(), pts))
    for name in ("ema", "oneeuro", "kalman"):
        assert jitter(run(make_filter(name, cfg), pts)) < 0.8 * raw, name


def test_one_euro_adapts_to_speed():
    """Slow motion is smoothed strongly; fast motion follows with little lag (beta > 0)."""
    t = np.arange(120) / FPS
    fast = np.stack([100 + 1500 * t, np.full_like(t, 200)], 1)  # 1500 px/s
    f_adaptive = OneEuroFilter(1.0, 0.05, 1.0)
    f_static = OneEuroFilter(1.0, 0.0, 1.0)
    lag_adaptive = fast[-1, 0] - run(f_adaptive, fast)[-1][0]
    lag_static = fast[-1, 0] - run(f_static, fast)[-1][0]
    assert lag_adaptive < 0.25 * lag_static


def test_kalman_tracks_constant_velocity_and_predicts_on_miss():
    t = np.arange(60) / FPS
    path = np.stack([50 + 300 * t, 100 + 150 * t], 1)
    kf = KalmanFilter2D(accel_std=500, meas_std=1.0, max_missed=5)
    out = run(kf, path, missing={50, 51, 52})
    # after convergence the estimate is close to the true path
    assert np.linalg.norm(np.array(out[45]) - path[45]) < 2.0
    # during missed detections the filter extrapolates along the velocity
    for i in (50, 51, 52):
        assert out[i] is not None
        assert np.linalg.norm(np.array(out[i]) - path[i]) < 3.0


def test_kalman_gives_up_after_max_missed():
    kf = KalmanFilter2D(500, 1.0, max_missed=2)
    run(kf, [(10, 10)] * 5)
    assert kf.update(None, 0.2) is not None
    assert kf.update(None, 0.233) is not None
    assert kf.update(None, 0.266) is None  # third miss > max_missed -> reset


def test_optical_flow_follows_translation_and_rejects_bad_tracks():
    rng = np.random.default_rng(0)
    img = cv2.GaussianBlur((rng.random((240, 320)) * 255).astype(np.uint8), (5, 5), 0)
    flow = OpticalFlowTracker(FlowConfig())
    flow.init(img, (160.0, 120.0))
    shifted = np.roll(np.roll(img, 4, axis=1), -3, axis=0)  # move +4 px x, -3 px y
    tip = flow.track(shifted)
    assert tip is not None
    assert abs(tip[0] - 164) < 0.5 and abs(tip[1] - 117) < 0.5
    # a completely different image breaks forward-backward consistency -> track lost
    noise = (rng.random((240, 320)) * 255).astype(np.uint8)
    assert flow.track(noise) is None
