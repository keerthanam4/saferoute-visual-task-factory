# Failure & Robustness Analysis — YOLOv8 Road-Hazard Detector

- **Dataset**: `Road Damage Dataset (Rome/Sacrofano, Zenodo)` (`zenodo_road_damage`, v`1.0.0`)
- **Synthetic/Sample Fixture**: `False`
- **Model Type**: `trained_object_detector` (trained=`True`)
- **Thresholds**: IoU >= `0.5`, Confidence >= `0.25`

## 1. Error Summary
- **True Positives**: 37
- **False Positives**: 24
- **False Negatives (Missed)**: 409
- **Incorrect Class Predictions**: 1 image(s)
- **Low-Confidence Predictions (< 0.60)**: 57 image(s)

## 2. Performance by Image Condition
### Lighting
- `daylight_normal`: GT=441, TP=36, FN=404, Recall=0.0818, Precision=0.6429
- `low_light`: GT=6, TP=1, FN=5, Recall=0.1667, Precision=0.2

### Blur
- `sharp`: GT=447, TP=37, FN=409, Recall=0.083, Precision=0.6066

### Contrast
- `high_contrast`: GT=413, TP=36, FN=376, Recall=0.0874, Precision=0.6207
- `normal_contrast`: GT=34, TP=1, FN=33, Recall=0.0294, Precision=0.3333

### Resolution
- `standard_res`: GT=447, TP=37, FN=409, Recall=0.083, Precision=0.6066

### Occlusion
- Status: **unavailable** (no ground-truth condition labels in dataset).
### Viewpoint
- Status: **unavailable** (no ground-truth condition labels in dataset).
### Hazard Size
- `small`: GT=152, TP=13, FN=139, Recall=0.0855, Precision=n/a
- `medium`: GT=247, TP=15, FN=232, Recall=0.0607, Precision=n/a
- `large`: GT=48, TP=9, FN=39, Recall=0.1875, Precision=n/a

## 3. Incomplete Condition Analyses
- **occlusion**: No 'occlusion' labels exist in the dataset metadata or annotations. Documented method: annotate 'occlusion' per image or object in dataset_manifest.json (or Pascal VOC <occluded> tags) before re-running.
- **viewpoint**: No 'viewpoint' labels exist in the dataset metadata or annotations. Documented method: annotate 'viewpoint' per image or object in dataset_manifest.json (or Pascal VOC <occluded> tags) before re-running.

## 4. Root-Cause Explanations
- **Dataset & sample limitations**: Synthetic fixtures lack real asphalt weathering, tire marks, water puddles, and pedestrian occlusion; real-world road-damage benchmarks (e.g., RDD2022) often exhibit country-specific camera mounts and class imbalance (cracks vastly outnumbering potholes).
- **Lighting & shadows**: Low-light frames compress dynamic range, hiding crack edges, while sharp shadows create dark high-contrast regions that classical dark-blob heuristics misclassify as potholes.
- **Background similarity & geometry**: Heuristic crack detection relies on global Canny/Hough line density and outputs a whole-lower-frame box `[0, 0.3h, w, h]`, yielding low IoU against localized ground-truth crack boxes.
- **Occlusion & viewpoint**: Vehicle shadows, pedestrians, and oblique dashcam viewpoints distort hazard aspect ratios; datasets without explicit occlusion/viewpoint tags cannot quantify this slice without additional annotation.

## 5. Model-Specific Limitations
- Requires domain-trained weights on annotated road-surface damage datasets (e.g., RDD2022); general COCO weights are not accepted.
- CPU inference latency increases with larger input sizes or deeper backbones.
