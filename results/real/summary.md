# Evaluation summary

Generated 2026-11-12 17:41 on Linux 7.0.0-42-generic, x86_64, Python 3.12.3, OpenCV 5.0.0.

Primary recording: `real_normal` (reference = MediaPipe). Recordings: `real_normal`

## 1. Performance

| tracker | capture_ms | preprocess_ms | detect_ms | gesture_ms | filter_ms | render_ms | total_ms | fps_end_to_end | fps_vision_only |
|---|---|---|---|---|---|---|---|---|---|
| mediapipe | 0.30 | 0.20 | 10.08 | 0.05 | 0.01 | 1.24 | 11.89 | 84.13 | 96.72 |
| color | 0.40 | 0.23 | 1.46 | 0.00 | 0.01 | 2.79 | 4.90 | 204.17 | 584.43 |
| skin | 0.36 | 0.28 | 4.53 | 0.00 | 0.01 | 1.24 | 6.41 | 155.89 | 207.54 |

![latency](perf_latency.png)

## 2-3. Jitter and lag per filter

| tracker | filter | jitter_px | lag_ms | move_err_mean_px | valid |
|---|---|---|---|---|---|
| mediapipe | none | 17.70 | 0.00 | 0.00 | True |
| mediapipe | ema | 15.68 | 35.02 | 18.64 | True |
| mediapipe | oneeuro | 14.07 | 16.08 | 12.09 | True |
| mediapipe | kalman | 16.28 | 12.63 | 6.59 | True |
| color | none | 119.78 | 0.00 | 271.56 | True |
| color | ema | 105.98 | 18.12 | 257.41 | True |
| color | oneeuro | 112.74 | 4.57 | 268.73 | True |
| color | kalman | 117.71 | 9.56 | 274.48 | True |
| skin | none | 116.40 | 0.00 | 202.67 | True |
| skin | ema | 115.28 | 11.38 | 190.62 | True |
| skin | oneeuro | 115.90 | 5.16 | 196.67 | True |
| skin | kalman | 116.76 | 8.07 | 202.59 | True |

![jitter and lag](jitter_lag.png)

## 4. Tracking accuracy

| tracker | detected_pct | mean_err_px | median_err_px | p90_err_px | pct_within_10px | reference |
|---|---|---|---|---|---|---|
| color | 100.00 | 277.14 | 265.59 | 326.37 | 0.00 | MediaPipe |
| skin | 100.00 | 203.94 | 208.80 | 269.94 | 0.00 | MediaPipe |

![error cdf](error_cdf.png)

## 5. Optical-flow trade-off

| tracker | detect_every | fps_vision | flow_frames_pct | detected_pct | mean_err_px | median_err_px |
|---|---|---|---|---|---|---|
| mediapipe | 1 | 59.65 | 0.00 | 75.48 | 0.00 | 0.00 |
| mediapipe | 2 | 86.78 | 36.48 | 76.13 | 3.36 | 1.31 |
| mediapipe | 3 | 99.29 | 48.48 | 76.13 | 7.05 | 1.59 |
| mediapipe | 5 | 144.08 | 58.06 | 75.48 | 10.16 | 2.18 |
| color | 1 | 403.72 | 0.00 | 100.00 | 277.14 | 265.59 |
| color | 2 | 476.86 | 49.45 | 100.00 | 277.65 | 265.24 |
| color | 3 | 477.49 | 65.70 | 100.00 | 276.35 | 264.85 |
| color | 5 | 490.43 | 78.91 | 100.00 | 273.68 | 265.55 |
| skin | 1 | 176.35 | 0.00 | 100.00 | 203.94 | 208.80 |
| skin | 2 | 306.11 | 49.58 | 100.00 | 203.27 | 208.80 |
| skin | 3 | 356.50 | 66.55 | 100.00 | 202.45 | 207.25 |
| skin | 5 | 410.02 | 79.76 | 100.00 | 199.61 | 200.16 |

![flow](flow_tradeoff.png)

## 7. Robustness

| video | condition | tracker | clahe | detected_pct | median_err_px | gesture_acc_pct |
|---|---|---|---|---|---|---|
| real_normal | normal | mediapipe | False | 75.48 | 0.00 | 82.90 |
| real_normal | normal | mediapipe | True | 76.34 | 1.63 | 82.90 |
| real_normal | normal | color | False | 100.00 | 265.59 | - |
| real_normal | normal | color | True | 98.92 | 275.77 | - |
| real_normal | normal | skin | False | 100.00 | 208.80 | 6.09 |
| real_normal | normal | skin | True | 100.00 | 210.64 | 4.35 |
| real_normal | normal | skin_bgsub | False | 100.00 | 96.14 | 28.99 |
| real_normal | normal | skin_bgsub | True | 100.00 | 164.24 | 8.70 |

![robustness](robustness.png)
