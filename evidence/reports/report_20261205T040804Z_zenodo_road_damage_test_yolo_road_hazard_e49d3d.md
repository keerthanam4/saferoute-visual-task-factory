# SafeRoute Track 2 Visual AI Evaluation Report

## 1. Experiment Metadata
- **Run ID**: `20261205T040804Z_zenodo_road_damage_test_yolo_road_hazard_e49d3d`
- **Timestamp (UTC)**: `2026-12-05T04:08:37.782611+00:00`
- **Status**: `completed`
- **Dataset**: `Road Damage Dataset (Rome/Sacrofano, Zenodo)` (`zenodo_road_damage`, v`1.0.0`, license: `CC-BY-4.0`)
- **Synthetic Sample Fixture**: `False`
- **Split Evaluated**: `test` (302 images)
- **Model**: `YOLOv8 Road-Hazard Detector` (`yolo_road_hazard`, type=`trained_object_detector`, trained=`True`)
- **Weights Path**: `C:\Users\mkeer\OneDrive\Desktop\saferoute\evidence\models\best.pt`
- **Weights SHA-256**: `5270a8928fdd8979398773a1db38f9e19817eea3d2aa3de7bd12f113685c813e`
- **Thresholds**: IoU >= `0.5`, Confidence >= `0.25`
- **Hardware**: `Windows-11-10.0.26200-SP0` | CPUs: `12` | CUDA: `False`

## 2. Dataset Summary
- **Total Images**: 2009 (train=1406, val=301, test=302)
- **Total Ground-Truth Boxes**: 3779
- **Annotations per Class**: `{"pothole": 1261, "road_crack": 2518}`

## 3. Overall Detection Metrics
- **Precision**: 0.6066
- **Recall**: 0.083
- **F1-score**: 0.146
- **mAP@0.5**: 0.0709
- **mAP@0.5:0.95**: 0.0219
- **Mean Matched IoU**: 0.6776
- **False Positives / False Negatives**: 24 / 409
- **Inference Latency / Throughput**: 105.833 ms/img (9.45 img/s)

> Matching rule: Greedy 1-to-1 class-aware IoU matching at IoU >= 0.5 and confidence >= 0.25. Predictions are sorted by descending confidence; each ground-truth box can match at most one prediction so duplicate detections on the same object count as false positives.

## 4. Per-Class Results
| Class | GT | TP | FP | FN | Precision | Recall | F1 | AP@0.5 | AP@0.5:0.95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pothole` | 161 | 18 | 18 | 143 | 0.5 | 0.1118 | 0.1827 | 0.0873 | 0.0281 |
| `road_crack` | 286 | 19 | 6 | 266 | 0.76 | 0.0667 | 0.1226 | 0.0545 | 0.0156 |

## 5. Model Comparison
| Model | Type | Status | Precision | Recall | F1 | mAP@0.5 | ms/img |
|---|---|---|---:|---:|---:|---:|---:|
| `yolo_road_hazard` | `trained_object_detector` | `completed` | 0.6066 | 0.083 | 0.146 | 0.0709 | 105.833 |
| `opencv_heuristic` | `classical_cv_baseline` | `completed` | 0.0 | 0.0 | 0.0 | 0.0 | 6.135 |
| `yolo_road_hazard` | `trained_object_detector` | `unavailable` | None | None | None | None | None |
| `opencv_heuristic` | `classical_cv_baseline` | `completed` | 0.0 | 0.0 | 0.0 | 0.0 | 19.466 |
| `yolo_road_hazard` | `trained_object_detector` | `unavailable` | None | None | None | None | None |
| `opencv_heuristic` | `classical_cv_baseline` | `completed` | 0.0 | 0.0 | 0.0 | 0.0 | 19.437 |
| `opencv_heuristic` | `classical_cv_baseline` | `completed` | 0.0 | 0.0 | 0.0 | 0.0 | 9.665 |
| `yolo_road_hazard` | `trained_object_detector` | `unavailable` | None | None | None | None | None |
| `opencv_heuristic` | `classical_cv_baseline` | `completed` | 0.6 | 0.5 | 0.5455 | 0.5 | 13.485 |
