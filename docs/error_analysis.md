# Error & Robustness Analysis

## 1. Condition Stratification Design (`backend/app/vision/analysis.py`)

SafeRoute evaluates model behaviour across measurable image conditions derived deterministically from image pixels and ground-truth boxes, while refusing to invent unavailable semantic labels:

| Condition Dimension | Method | Categories |
|---|---|---|
| Lighting | Mean grayscale luminance | `low_light` (< 75), `daylight_normal` (75–185), `bright` (> 185) |
| Blur | Laplacian variance | `blurry` (< 60), `sharp` (>= 60) |
| Contrast | Grayscale std-dev | `high_contrast` (> 58), `normal_contrast` (<= 58) |
| Resolution | `min(width, height)` | `low_res` (< 360 px), `standard_res` (360–719 px), `high_res` (>= 720 px) |
| Hazard size | GT box pixel area | `small` (< 32^2), `medium` (32^2–96^2), `large` (>= 96^2) |
| Occlusion | Explicit annotation metadata only | `unavailable` unless annotated (e.g., VOC `<occluded>`) |
| Camera viewpoint | Explicit annotation metadata only | `unavailable` unless annotated in manifest |

---

## 2. Observed Results on Sample Fixture (`sample_road_hazards`, `test` split)

From actual run `20261204T094412Z_sample_road_hazards_test_opencv_heuristic_ffa66a` (`IoU >= 0.50`, `conf >= 0.35`, 6 test images, 6 GT objects):

- **True Positives**: 3 (`pothole`: 3/3, `road_crack`: 0/3)
- **False Positives**: 2 (both `road_crack` background FPs where predicted box did not reach IoU 0.50)
- **False Negatives**: 3 (all 3 `road_crack` GT boxes missed at IoU >= 0.50)
- **Incorrect Class Predictions**: 0
- **Low-Confidence Predictions (< 0.60)**: 2 images
- **Condition Slices**:
  - `daylight_normal` / `sharp` / `normal_contrast` / `standard_res`: GT=6, TP=3, FN=3, Recall=0.50, Precision=0.60
  - `medium` hazard size: GT=1, TP=1, Recall=1.00
  - `large` hazard size: GT=5, TP=2, FN=3, Recall=0.40
  - `occlusion` and `viewpoint`: explicitly reported as `unavailable` (no ground-truth condition tags in fixture).

---

## 3. Observed Results on Real-World Dataset (`zenodo_road_damage`, `test` split)

From actual comparison runs on 302 real test images (447 GT boxes: 161 `pothole`, 286 `road_crack`):

### A. OpenCV Classical Baseline (`20261205T040753Z_zenodo_road_damage_test_opencv_heuristic_41c609`)
- **True Positives**: 0 | **False Positives**: 77 (`70` pothole, `7` road_crack) | **False Negatives**: 447
- **Precision / Recall / mAP@0.5**: `0.000` / `0.000` / `0.000`
- **Root Cause**: Real asphalt shadows, road markings, and manholes trigger dark-blob rules (70 false potholes), while localized crack boxes never reach `IoU >= 0.50` against the heuristic's fixed lower-frame box.

### B. Trained YOLOv8n (`20261205T040804Z_zenodo_road_damage_test_yolo_road_hazard_e49d3d`, 8 CPU epochs, `conf >= 0.25`)
- **True Positives**: 37 (`pothole`: 18, `road_crack`: 19) | **False Positives**: 24 (`18` pothole, `6` road_crack) | **False Negatives**: 409
- **Incorrect Class Predictions**: 1 image | **Low-Confidence Predictions (< 0.60)**: 57 images
- **Precision / Recall / F1 / mAP@0.5**: `0.6066` / `0.0830` / `0.1460` / `0.0709` (mean matched IoU `0.6776`)
- **Condition Slices**:
  - `daylight_normal`: GT=441, TP=36, FN=404, Precision=`0.6429`, Recall=`0.0818`
  - `low_light`: GT=6, TP=1, FN=5, Precision=`0.2000`, Recall=`0.1667`
  - `high_contrast`: GT=413, TP=36, FN=376, Precision=`0.6207`, Recall=`0.0874`
  - `normal_contrast`: GT=34, TP=1, FN=33, Precision=`0.3333`, Recall=`0.0294`
  - `hazard_size`: `small` (GT=152, TP=13, Recall=`0.0855`), `medium` (GT=247, TP=15, Recall=`0.0607`), `large` (GT=48, TP=9, Recall=`0.1875`)
  - `occlusion` and `viewpoint`: `unavailable` (not annotated in Zenodo source).

---

## 4. Root-Cause Diagnosis of Failure Modes

1. **Classical Crack-Box Geometry Mismatch**:
   In `backend/app/detector.py`, `_detect_heuristic` outputs `[0, int(h * 0.3), w, h]` (the entire lower 70% of the image) whenever Canny/Hough edge thresholds trigger. Against localized ground-truth crack boxes, this yields IoU < 0.50, simultaneously producing a False Positive and a False Negative!
2. **Mutually Exclusive Suppression Bug in Baseline**:
   Line 132 (`if n_lines >= 18 and density > 0.045 and not out:`) suppresses crack detection whenever *any* pothole blob was detected in the same frame, causing missed crack detections on multi-hazard images (e.g., `loc_03_a.jpg`).
3. **Shadow & Illumination Sensitivity**:
   The pothole heuristic thresholds the bottom 12th percentile of grayscale pixels in the lower ROI. Sharp shadows, dark asphalt patches, and wet reflections satisfy dark-region rules, whereas low-light frames compress contrast below `0.12`.
4. **Class Imbalance & Dataset Scope**:
   Public datasets like RDD2022 exhibit strong class imbalance (longitudinal/alligator cracks outnumbering potholes) and vehicle-mounted camera viewpoints that differ from pedestrian smartphone angles.
5. **CPU Training Budget & Recall vs. Precision Trade-off**:
   YOLOv8n was fine-tuned for 8 epochs at `imgsz=416` on CPU (`train=1,406`, `val=301`). At the `conf >= 0.25` operating threshold, it achieves high precision (`60.7%` overall, `76.0%` on `road_crack`) with few false alarms (`24` FPs vs. `77` for OpenCV), but low recall (`8.3%`)—especially on small/medium distant cracks (`6.1%–8.6%`). Longer training (30–50 epochs on GPU) and higher resolution (`640`) are expected to substantially improve recall.
