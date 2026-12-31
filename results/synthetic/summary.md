# Evaluation summary

Generated 2026-11-12 17:22 on Linux 7.0.0-42-generic, x86_64, Python 3.12.3, OpenCV 5.0.0.

Primary recording: `synth_normal` (reference = ground truth). Recordings: `synth_cluttered`, `synth_lowlight`, `synth_normal`

## 1. Performance

| tracker | capture_ms | preprocess_ms | detect_ms | gesture_ms | filter_ms | render_ms | total_ms | fps_end_to_end | fps_vision_only |
|---|---|---|---|---|---|---|---|---|---|
| mediapipe | 0.29 | 0.19 | 10.96 | 0.04 | 0.01 | 1.18 | 12.66 | 78.98 | 89.34 |
| color | 0.27 | 0.19 | 1.25 | 0.00 | 0.01 | 1.63 | 3.35 | 298.76 | 689.77 |
| skin | 0.32 | 0.21 | 2.92 | 0.00 | 0.01 | 1.40 | 4.86 | 205.81 | 318.64 |

![latency](perf_latency.png)

## 2-3. Jitter and lag per filter

| tracker | filter | jitter_px | lag_ms | move_err_mean_px | valid |
|---|---|---|---|---|---|
| mediapipe | none | 18.94 | 0.00 | 91.12 | False |
| mediapipe | ema | 11.77 | 19.42 | 91.51 | False |
| mediapipe | oneeuro | 11.54 | 12.97 | 91.24 | False |
| mediapipe | kalman | 14.61 | 7.10 | 92.33 | False |
| color | none | 0.49 | 0.00 | 0.92 | True |
| color | ema | 0.38 | 38.07 | 13.63 | True |
| color | oneeuro | 0.29 | 21.34 | 8.98 | True |
| color | kalman | 0.46 | 4.33 | 2.85 | True |
| skin | none | 1.13 | 0.00 | 5.05 | True |
| skin | ema | 0.85 | 38.09 | 14.33 | True |
| skin | oneeuro | 0.69 | 21.24 | 10.06 | True |
| skin | kalman | 1.03 | 4.30 | 6.08 | True |
| (true motion) | - | 0.26 | 0.00 | 0.00 | True |

![jitter and lag](jitter_lag.png)

## 4. Tracking accuracy

| tracker | detected_pct | mean_err_px | median_err_px | p90_err_px | pct_within_10px | reference |
|---|---|---|---|---|---|---|
| mediapipe | 95.91 | 95.65 | 99.13 | 116.09 | 1.22 | ground truth |
| color | 100.00 | 0.91 | 0.95 | 1.24 | 100.00 | ground truth |
| skin | 100.00 | 4.98 | 4.88 | 5.94 | 100.00 | ground truth |

![error cdf](error_cdf.png)

## 5. Optical-flow trade-off

| tracker | detect_every | fps_vision | flow_frames_pct | detected_pct | mean_err_px | median_err_px |
|---|---|---|---|---|---|---|
| mediapipe | 1 | 84.28 | 0.00 | 95.91 | 95.65 | 99.13 |
| mediapipe | 2 | 118.96 | 38.15 | 92.40 | 93.98 | 96.49 |
| mediapipe | 3 | 152.45 | 54.53 | 91.52 | 92.78 | 98.45 |
| mediapipe | 5 | 169.82 | 65.51 | 90.94 | 88.99 | 103.46 |
| color | 1 | 640.95 | 0.00 | 100.00 | 0.91 | 0.95 |
| color | 2 | 606.06 | 44.89 | 100.00 | 0.91 | 0.94 |
| color | 3 | 604.79 | 60.12 | 100.00 | 0.90 | 0.94 |
| color | 5 | 625.15 | 72.06 | 100.00 | 0.91 | 0.93 |
| skin | 1 | 299.32 | 0.00 | 100.00 | 4.98 | 4.88 |
| skin | 2 | 374.94 | 47.01 | 100.00 | 4.98 | 4.83 |
| skin | 3 | 460.33 | 62.81 | 100.00 | 4.92 | 4.82 |
| skin | 5 | 522.05 | 75.34 | 100.00 | 4.89 | 4.80 |

![flow](flow_tradeoff.png)

## 7. Robustness

| video | condition | tracker | clahe | detected_pct | median_err_px | gesture_acc_pct |
|---|---|---|---|---|---|---|
| synth_cluttered | cluttered | mediapipe | False | 79.53 | 110.50 | 23.70 |
| synth_cluttered | cluttered | mediapipe | True | 54.97 | 96.88 | 22.22 |
| synth_cluttered | cluttered | color | False | 100.00 | 188.51 | - |
| synth_cluttered | cluttered | color | True | 100.00 | 188.48 | - |
| synth_cluttered | cluttered | skin | False | 100.00 | 6.34 | 22.22 |
| synth_cluttered | cluttered | skin | True | 100.00 | 6.34 | 22.22 |
| synth_cluttered | cluttered | skin_bgsub | False | 100.00 | 4.94 | 33.33 |
| synth_cluttered | cluttered | skin_bgsub | True | 100.00 | 4.95 | 25.93 |
| synth_lowlight | lowlight | mediapipe | False | 41.81 | 72.30 | 22.96 |
| synth_lowlight | lowlight | mediapipe | True | 33.92 | 76.76 | 27.41 |
| synth_lowlight | lowlight | color | False | 0.00 | - | - |
| synth_lowlight | lowlight | color | True | 0.00 | - | - |
| synth_lowlight | lowlight | skin | False | 100.00 | 4.19 | 100.00 |
| synth_lowlight | lowlight | skin | True | 100.00 | 4.26 | 100.00 |
| synth_lowlight | lowlight | skin_bgsub | False | 100.00 | 4.19 | 100.00 |
| synth_lowlight | lowlight | skin_bgsub | True | 100.00 | 4.26 | 100.00 |
| synth_normal | normal | mediapipe | False | 95.91 | 99.13 | 29.63 |
| synth_normal | normal | mediapipe | True | 66.08 | 84.96 | 28.15 |
| synth_normal | normal | color | False | 100.00 | 0.95 | - |
| synth_normal | normal | color | True | 100.00 | 0.88 | - |
| synth_normal | normal | skin | False | 100.00 | 4.88 | 100.00 |
| synth_normal | normal | skin | True | 100.00 | 4.94 | 100.00 |
| synth_normal | normal | skin_bgsub | False | 100.00 | 4.88 | 100.00 |
| synth_normal | normal | skin_bgsub | True | 100.00 | 4.94 | 100.00 |

![robustness](robustness.png)

## 6. Gesture recognition (landmark dataset)

| method | accuracy | macro_f1 | cv_acc_mean | cv_acc_std | train_s | infer_ms | shift_accuracy | shift_macro_f1 |
|---|---|---|---|---|---|---|---|---|
| rules | 1.000 | 1.000 | - | - | 0.000 | 0.040 | 0.974 | 0.982 |
| mlp | 0.999 | 0.999 | 0.998 | 0.003 | 0.180 | 0.011 | 0.908 | 0.908 |
| svm | 1.000 | 1.000 | 1.000 | 0.000 | 0.059 | 0.033 | 0.927 | 0.929 |
| knn | 0.997 | 0.997 | 1.000 | 0.000 | 0.003 | 0.007 | 0.952 | 0.952 |

Confusion matrices: ![rules](confusion_rules.png), ![mlp](confusion_mlp.png), ![svm](confusion_svm.png), ![knn](confusion_knn.png)
