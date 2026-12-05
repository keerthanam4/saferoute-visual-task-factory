# SafeRoute Track 2 Visual AI Evaluation Report

## 1. Experiment Metadata
- **Run ID**: `20261204T094412Z_sample_road_hazards_test_opencv_heuristic_ffa66a`
- **Timestamp (UTC)**: `2026-12-04T09:44:12.635768+00:00`
- **Status**: `completed`
- **Dataset**: `SafeRoute Synthetic Road-Hazard Sample Fixture` (`sample_road_hazards`, v`1.0.0-sample`, license: `MIT (Repository Synthetic Sample Fixture)`)
- **Synthetic Sample Fixture**: `True`
- **Split Evaluated**: `test` (6 images)
- **Model**: `OpenCV Classical Heuristic Baseline` (`opencv_heuristic`, type=`classical_cv_baseline`, trained=`False`)
- **Weights Path**: `N/A (classical CV)`
- **Weights SHA-256**: `N/A`
- **Thresholds**: IoU >= `0.5`, Confidence >= `0.35`
- **Hardware**: `Windows-11-10.0.26200-SP0` | CPUs: `12` | CUDA: `False`

## 2. Dataset Summary
- **Total Images**: 18 (train=8, val=4, test=6)
- **Total Ground-Truth Boxes**: 16
- **Annotations per Class**: `{"pothole": 10, "road_crack": 6}`

## 3. Overall Detection Metrics
- **Precision**: 0.6
- **Recall**: 0.5
- **F1-score**: 0.5455
- **mAP@0.5**: 0.5
- **mAP@0.5:0.95**: 0.2917
- **Mean Matched IoU**: 0.7696
- **False Positives / False Negatives**: 2 / 3
- **Inference Latency / Throughput**: 13.485 ms/img (74.16 img/s)

> Matching rule: Greedy 1-to-1 class-aware IoU matching at IoU >= 0.5 and confidence >= 0.35. Predictions are sorted by descending confidence; each ground-truth box can match at most one prediction so duplicate detections on the same object count as false positives.

## 4. Per-Class Results
| Class | GT | TP | FP | FN | Precision | Recall | F1 | AP@0.5 | AP@0.5:0.95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pothole` | 3 | 3 | 0 | 0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.5834 |
| `road_crack` | 3 | 0 | 2 | 3 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

## 5. Model Comparison
| Model | Type | Status | Precision | Recall | F1 | mAP@0.5 | ms/img |
|---|---|---|---:|---:|---:|---:|---:|
| `yolo_road_hazard` | `trained_object_detector` | `unavailable` | None | None | None | None | None |
| `opencv_heuristic` | `classical_cv_baseline` | `completed` | 0.6 | 0.5 | 0.5455 | 0.5 | 13.485 |
