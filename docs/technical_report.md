# SafeRoute Track 2 Technical Report

**Visual AI Problem**: *"Automated Detection and Evaluation of Road-Surface Hazards for Pedestrian Infrastructure Assessment."*

---

## 1. Why the Visual Problem Matters

Pedestrian infrastructure hazards—particularly potholes and severely cracked pavements—pose disproportionate mobility and fall risks to wheelchair users, elderly pedestrians, and nighttime commuters. While crowdsourced reporting apps rely purely on manual tagging, automated street-image hazard detection can accelerate intake and triage. However, deploying uncalibrated or unvalidated vision heuristics into public-safety routing risks false alarms, missed hazards, and misleading risk scores. Rigorous object-detection benchmarking against ground-truth bounding boxes is therefore essential before integrating visual AI into pedestrian navigation.

---

## 2. Dataset Selection & Annotation Strategy

- **Taxonomy Separation (`backend/app/vision/taxonomy.py`)**: Benchmark evaluation is strictly scoped to visual classes supported by road-damage annotations (`pothole`, `road_crack`, `longitudinal_crack`, `transverse_crack`, `alligator_crack`). SafeRoute application categories without road-damage benchmark ground truth (`open_drain`, `streetlight_issue`, `obstruction`) remain supported in citizen reporting and routing but are **not** assumed in visual benchmarks unless explicitly annotated.
- **Dataset Pipeline (`backend/app/vision/dataset.py`)**: Supports importing YOLO, COCO, and Pascal VOC / RDD2022 XML datasets with mandatory license/provenance tracking, corrupt/missing/duplicate MD5 verification, bounding-box sanity checks, and group-aware (`group_id` + MD5) `train`/`val`/`test` splitting that keeps the `test` split locked against tuning leakage.
- **Development Sample Fixture**: A deterministic 18-image synthetic fixture (`datasets/sample_road_hazards/`, `is_synthetic_sample=true`, MIT license) validates the end-to-end pipeline in CI and local development without fabricating real-world accuracy claims.
- **Real-World Public Dataset (`zenodo_road_damage`)**: Imported 2,009 real street images (`640x360`, `CC-BY-4.0`, Zenodo `10.5281/zenodo.17834373`) collected in Rome and Sacrofano (Italy) with 3,779 hazard annotations (`pothole`: 1,261, `road_crack`: 2,518) plus 352 negative/manhole-only frames. Session-grouped into `train=1,406`, `val=301`, `test=302` with zero cross-split leakage.

---

## 3. Models Evaluated

| Model ID | Type | Trained ML? | Status | Notes |
|---|---|---|---|---|
| `opencv_heuristic` | `classical_cv_baseline` | **No** | Available | Dark-blob contour (`pothole`) + Canny/Hough line density (`broken_footpath` -> `road_crack`) |
| `yolo_road_hazard` | `trained_object_detector` | **Yes** | Available (`evidence/models/best.pt`) | `yolov8n.pt` fine-tuned 8 epochs on CPU (`imgsz=416`) strictly on `zenodo_road_damage` `train`/`val` splits |

---

## 4. Evaluation Methodology

Implemented in `backend/app/vision/metrics.py`:
- **Matching**: Predictions are filtered by `confidence >= conf_threshold`, sorted descending by confidence, and matched 1-to-1 greedily to same-class ground-truth boxes with `IoU >= iou_threshold` (default `0.50`). Duplicate detections on an already-matched GT count as FPs.
- **Metrics**: Precision, Recall, F1, per-class AP@0.5 and AP@0.5:0.95 (all-point interpolated PR curve), mAP@0.5, mAP@0.5:0.95, mean matched IoU, confusion matrix (including cross-class confusion, `background` FP, and `missed_fn`), and CPU latency/throughput.

---

## 5. Experimental Results

### A. Real-World Benchmark (`zenodo_road_damage`, locked `test` split: 302 images, 447 GT boxes, `IoU >= 0.50`)

Comparison bundle `20261205T040838Z_016d33`:

| Model | Run ID | Precision | Recall | F1 | mAP@0.5 | mAP@0.5:0.95 | Mean IoU | FP / FN | Latency (ms/img) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `opencv_heuristic` (`conf >= 0.35`) | `20261205T040753Z_..._41c609` | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | — | 77 / 447 | 6.135 (163.01 img/s) |
| `yolo_road_hazard` (`conf >= 0.25`) | `20261205T040804Z_..._e49d3d` | **0.6066** | **0.0830** | **0.1460** | **0.0709** | **0.0219** | **0.6776** | **24 / 409** | 105.833 (9.45 img/s) |

Per-class breakdown for `yolo_road_hazard` on `zenodo_road_damage` `test`:
- **`pothole`** (GT=161): `TP=18, FP=18, FN=143`, Precision=`0.5000`, Recall=`0.1118`, F1=`0.1827`, Mean IoU=`0.6941`, AP@0.5=`0.0873`
- **`road_crack`** (GT=286): `TP=19, FP=6, FN=266`, Precision=`0.7600`, Recall=`0.0667`, F1=`0.1226`, Mean IoU=`0.6620`, AP@0.5=`0.0545`

### B. Synthetic Sample Fixture (`sample_road_hazards`, `test` split: 6 images, 6 GT boxes)

Run `20261204T094412Z_sample_road_hazards_test_opencv_heuristic_ffa66a` (`IoU >= 0.50`, `conf >= 0.35`):
- `opencv_heuristic`: Precision=`0.6000`, Recall=`0.5000`, F1=`0.5455`, mAP@0.5=`0.5000`, mAP@0.5:0.95=`0.2917` (`pothole` AP@0.5=`1.0`, `road_crack` AP@0.5=`0.0`).

*(Notice the stark contrast: the classical heuristic achieved `mAP@0.5 = 0.50` on synthetic dark blobs, yet collapsed to `0.00` on real street imagery where shadows, road markings, and manholes triggered 77 false positives, whereas the CPU-trained YOLOv8n detector achieved `60.7%` overall precision and `76.0%` crack precision with 3.2x fewer false positives.)*

---

## 6. Model Strengths & Weaknesses

- **OpenCV Classical Baseline**:
  - *Strengths*: Zero external weight dependencies, fast CPU execution (~13.5 ms/image), detects high-contrast dark circular blobs reliably on clean backgrounds.
  - *Weaknesses*: Not a learned detector; global full-frame crack box fails IoU localization (`AP@0.5 = 0.0` on `road_crack`); suppresses crack detection when a pothole is present; vulnerable to shadows and lighting shifts.
- **YOLO Road-Hazard Wrapper**:
  - *Strengths*: Learns localized bounding boxes and multi-class road-damage features (including RDD2022 crack subtypes) when trained on real annotated street imagery; CPU-capable.
  - *Weaknesses*: Requires domain-trained checkpoint weights and `ultralytics` installation; currently `unavailable` until weights are provided.

---

## 7. Failure Cases

Visual comparisons saved under `evidence/runs/20261204T094412Z_sample_road_hazards_test_opencv_heuristic_ffa66a/visualizations/` highlight:
- **False Positives & False Negatives on Cracks**: The baseline emits `[0, 0.3h, w, h]` boxes that fail `IoU >= 0.50` against localized crack annotations, producing paired FP + FN errors.
- **Multi-hazard Suppression**: When a frame contains both a pothole and a crack, `not out` skips the crack branch.
- **Unannotated Dimensions**: `occlusion` and `viewpoint` slices remain `unavailable` in the sample fixture because those labels are not annotated.

---

## 8. Limitations & Future Improvements

1. **Train and benchmark a real YOLOv8n/YOLOv8s model on RDD2022** (CC BY 4.0) using the CLI importer (`prepare-dataset --format rdd2022_voc`), keeping `test` strictly isolated and comparing directly against `opencv_heuristic`.
2. **Add human-annotated occlusion and viewpoint tags** to enable complete robustness stratification across pedestrian-angle vs. dashcam imagery.
3. **Human-in-the-loop SafeRoute integration**: Keep low-confidence detections (`needs_review`) gated on human confirmation before influencing public routing risk scores, and frame route scores strictly as *estimated reported infrastructure-hazard risk*.
