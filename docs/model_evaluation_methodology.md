# Model Evaluation Methodology

## 1. Unified Detector Interface (`backend/app/vision/models.py`)

All detectors implement `BaseHazardDetector` (`metadata()`, `predict_bgr()`, `predict_image_path()`, `predict_dataset()`):
1. **OpenCV Classical Heuristic Baseline (`opencv_heuristic`)**:
   - Wraps `detector._detect_heuristic` (12th-percentile dark blob contour filtering in the lower 70% of the frame for `pothole`, plus Canny + HoughLinesP density for `broken_footpath`, mapped to `road_crack` in benchmark mode).
   - Explicitly tagged `model_type="classical_cv_baseline"`, `is_trained_model=False`.
2. **Trained Object Detector (`yolo_road_hazard`)**:
   - Wraps `ultralytics.YOLO` with configurable `--weights` / `YOLO_WEIGHTS`, SHA-256 checksum recording, CPU-compatible inference (`device="cpu"`), configurable `input_size`, and class mapping (`D00`, `D10`, `D20`, `D40`, `pothole`, `road_crack`).
   - If `ultralytics` is not installed or compatible road-hazard weights are missing, it reports `status="unavailable"` with explicit setup instructions and **never** substitutes unrelated COCO-pretrained weights or fabricates scores.

---

## 2. Prediction-to-Ground-Truth Matching (`backend/app/vision/metrics.py`)

1. Predictions below `confidence_threshold` are discarded.
2. Remaining predictions in each image are sorted by descending `confidence`.
3. **Strict 1-to-1 Class-Aware Greedy IoU Matching**:
   - Each prediction of class `c` matches at most one unmatched ground-truth box of class `c` with the highest `IoU >= iou_threshold` (default `0.50`).
   - Once a ground-truth box is matched, it is locked so **one ground-truth object can never be counted as correctly detected multiple times**. Additional overlapping predictions on an already-matched GT box are counted as false positives (`duplicate_detection`).
4. **Confusion Matrix Accounting**:
   - Remaining unmatched FPs are checked against remaining unmatched GTs of *other* classes (`IoU >= iou_threshold`) to record cross-class confusion `(GT=c_gt, Pred=c_pred)`.
   - Still-unmatched predictions are counted in row `background` (`background_fp`).
   - Still-unmatched ground-truth boxes are counted in column `missed_fn`.

---

## 3. Reported Metrics

- **Precision**: `TP / (TP + FP)`
- **Recall**: `TP / (TP + FN)`
- **F1-score**: `2 * Precision * Recall / (Precision + Recall)`
- **Average Precision (AP) per class**: All-point interpolated area under the precision-recall curve (COCO/VOC-2010+ envelope) at `IoU >= 0.50` (`ap@0.5`) and averaged across `IoU = 0.50:0.05:0.95` (`ap@0.5:0.95`). Classes with zero GT instances in a split report `None` (`Unavailable`).
- **mAP@0.5 & mAP@0.5:0.95**: Mean of per-class APs across classes present in ground truth.
- **Mean IoU**: Average IoU across matched TP pairs.
- **Latency & Throughput**: Average inference time per image (ms/img) and throughput (images/sec) measured around `predict_bgr`.

---

## 4. Experiment Tracking & Reproducibility (`backend/app/vision/experiments.py`)

Every run writes a self-contained directory under `evidence/runs/<run_id>/`:
- `run_result.json`: `run_id`, UTC timestamp, dataset version/license/split, model metadata & SHA-256 weights checksum, thresholds, hardware specs (`os`, `cpu_count`, `python_version`, `cuda_available`), overall/per-class metrics, confusion matrix, stratified conditions, and failure counts.
- `metrics_summary.csv`: Tabular `OVERALL` and per-class rows.
- `predictions.json`: Raw per-image predictions and 1-to-1 match outcomes.
- `failure_analysis.md`: Automated failure report.
- `visualizations/*.jpg`: Ground-truth vs. prediction comparison renders.
