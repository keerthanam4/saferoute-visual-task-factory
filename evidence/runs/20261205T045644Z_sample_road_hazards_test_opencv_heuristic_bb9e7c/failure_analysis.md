# Failure & Robustness Analysis — OpenCV Classical Heuristic Baseline

- **Dataset**: `SafeRoute Synthetic Road-Hazard Sample Fixture` (`sample_road_hazards`, v`1.0.0-sample`)
- **Synthetic/Sample Fixture**: `True`
- **Model Type**: `classical_cv_baseline` (trained=`False`)
- **Thresholds**: IoU >= `0.5`, Confidence >= `0.35`

## 1. Error Summary
- **True Positives**: 3
- **False Positives**: 2
- **False Negatives (Missed)**: 3
- **Incorrect Class Predictions**: 0 image(s)
- **Low-Confidence Predictions (< 0.60)**: 2 image(s)

## 2. Performance by Image Condition
### Lighting
- `daylight_normal`: GT=6, TP=3, FN=3, Recall=0.5, Precision=0.6

### Blur
- `sharp`: GT=6, TP=3, FN=3, Recall=0.5, Precision=0.6

### Contrast
- `normal_contrast`: GT=6, TP=3, FN=3, Recall=0.5, Precision=0.6

### Resolution
- `standard_res`: GT=6, TP=3, FN=3, Recall=0.5, Precision=0.6

### Occlusion
- Status: **unavailable** (no ground-truth condition labels in dataset).
### Viewpoint
- Status: **unavailable** (no ground-truth condition labels in dataset).
### Hazard Size
- `small`: GT=0, TP=0, FN=0, Recall=None, Precision=n/a
- `medium`: GT=1, TP=1, FN=0, Recall=1.0, Precision=n/a
- `large`: GT=5, TP=2, FN=3, Recall=0.4, Precision=n/a

## 3. Incomplete Condition Analyses
- **occlusion**: No 'occlusion' labels exist in the dataset metadata or annotations. Documented method: annotate 'occlusion' per image or object in dataset_manifest.json (or Pascal VOC <occluded> tags) before re-running.
- **viewpoint**: No 'viewpoint' labels exist in the dataset metadata or annotations. Documented method: annotate 'viewpoint' per image or object in dataset_manifest.json (or Pascal VOC <occluded> tags) before re-running.

## 4. Root-Cause Explanations
- **Dataset & sample limitations**: Synthetic fixtures lack real asphalt weathering, tire marks, water puddles, and pedestrian occlusion; real-world road-damage benchmarks (e.g., RDD2022) often exhibit country-specific camera mounts and class imbalance (cracks vastly outnumbering potholes).
- **Lighting & shadows**: Low-light frames compress dynamic range, hiding crack edges, while sharp shadows create dark high-contrast regions that classical dark-blob heuristics misclassify as potholes.
- **Background similarity & geometry**: Heuristic crack detection relies on global Canny/Hough line density and outputs a whole-lower-frame box `[0, 0.3h, w, h]`, yielding low IoU against localized ground-truth crack boxes.
- **Occlusion & viewpoint**: Vehicle shadows, pedestrians, and oblique dashcam viewpoints distort hazard aspect ratios; datasets without explicit occlusion/viewpoint tags cannot quantify this slice without additional annotation.

## 5. Model-Specific Limitations
- Classical computer vision heuristic only; not a trained neural network or learned detector.
- Pothole rule uses 12th-percentile dark blob circularity/contrast in lower 70% of frame; shadows, oil stains, and dark puddles cause false positives.
- Crack rule uses global Canny + Hough line density and emits a fixed full-lower-frame box [0, 0.3*h, w, h] rather than localized crack bounding boxes.
- Cannot distinguish crack subtypes (longitudinal, transverse, alligator) or non-surface hazards (open drains, streetlights, obstructions).
- Confidence values are heuristic scores, not calibrated probabilities.
