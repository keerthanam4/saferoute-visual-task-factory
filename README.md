# SafeRoute – Visual AI Hazard Evaluation & Pedestrian Safety Intelligence

> **Track 2 Research Problem**: *"Automated Detection and Evaluation of Road-Surface Hazards for Pedestrian Infrastructure Assessment."*

SafeRoute combines a pedestrian hazard-mapping and safer-routing application with a reproducible **Visual AI Dataset, Benchmarking, and Error-Analysis Platform**.

---

## 1. Track 2 Objective

1. Define a rigorous visual AI problem scoped to ground-truth road-damage annotations (`pothole`, `road_crack`, `longitudinal_crack`, `transverse_crack`, `alligator_crack`) while keeping application-only categories (`open_drain`, `streetlight_issue`, `obstruction`) distinct.
2. Validate datasets, detect corrupt/missing/duplicate images, and enforce leakage-free `train`/`val`/`test` splits grouped by source/location.
3. Evaluate both a **classical OpenCV baseline** (explicitly non-ML) and a configurable **trained YOLO object detector** through one modular interface.
4. Report strict 1-to-1 IoU-matched metrics (`Precision`, `Recall`, `F1`, per-class `AP`, `mAP@0.5`, `mAP@0.5:0.95`, confusion matrix, latency/throughput), condition breakdowns, visual GT-vs-Pred comparisons, and reproducible experiment logs.
5. Connect visual detection to SafeRoute's map, civic dashboard, and walking-route risk scoring with human-in-the-loop review for low-confidence predictions.

---

## 2. System Architecture

| Layer | Modules & Tech |
|---|---|
| **Frontend** | React 18, Tailwind CSS, Vite, Leaflet + `leaflet.heat` (`Safe route`, `Report hazard`, `Authority dashboard`, `AI Model Evaluation`) |
| **Backend API** | Python 3.12, FastAPI, SQLAlchemy (`backend/app/main.py`, `backend/app/eval_routes.py`) |
| **Visual AI Pipeline** | `backend/app/vision/` — `taxonomy.py`, `dataset.py`, `models.py`, `metrics.py`, `analysis.py`, `task_factory.py`, `experiments.py`, `cli.py` |
| **Detectors** | Classical OpenCV heuristic baseline (`opencv_heuristic`) + optional CPU/GPU `ultralytics` YOLO (`yolo_road_hazard`) |
| **Database** | SQLite by default (`saferoute.db`); PostgreSQL + PostGIS via `docker-compose.yml` |
| **Maps & Routing** | OpenStreetMap tiles, OSRM walking routes with offline approximate fallback |
| **Evidence & Docs** | `evidence/runs/`, `evidence/comparisons/`, `evidence/reports/`, `docs/` |

---

## 3. Dataset Details & License

- **Common Schema**: `dataset_manifest.json` supporting imports from `yolo`, `coco`, `pascal_voc`, and `rdd2022_voc` (`D00`, `D10`, `D20`, `D40`). Datasets without explicit, documented licenses are rejected.
- **Bundled Sample Fixture (`datasets/sample_road_hazards/`)**:
  - **License**: `MIT (Repository Synthetic Sample Fixture)` (`is_synthetic_sample=true`)
  - **Purpose**: Deterministic 18-image software test & pipeline demonstration fixture (`train=8`, `val=4`, `test=6`, 16 boxes: 10 `pothole`, 6 `road_crack`). **Not** real-world accuracy evidence.
- **Public Real-World Dataset (`datasets/zenodo_road_damage/`)**:
  - **Source**: Road Damage Dataset (Rome/Sacrofano, Italy) — Zenodo DOI `10.5281/zenodo.17834373` (`https://zenodo.org/records/17834373`)
  - **License**: `CC-BY-4.0`
  - **Stats**: 2,009 images (`640x360`), 3,779 hazard boxes (`pothole=1,261`, `road_crack=2,518`), session-grouped splits (`train=1,406`, `val=301`, `test=302`).
- **Additional Public Datasets**: Supports importing **RDD2022** (`CC-BY-4.0`) or custom YOLO/COCO/VOC road-damage datasets with group-aware splitting (`group_id` + MD5 deduplication) and locked `test` sets. See [docs/dataset_documentation.md](docs/dataset_documentation.md).

---

## 4. Model Descriptions

1. **`opencv_heuristic` (Classical Computer Vision Baseline — Not a Trained ML Model)**
   - Detects dark compact blobs in the lower 70% of the frame (`pothole`) and dense Canny/Hough line segments (`broken_footpath`, mapped to `road_crack` in benchmark mode).
   - Limitations: Sensitive to shadows and lighting; crack detector emits a full-lower-frame box `[0, 0.3h, w, h]` and is suppressed when a pothole is present.
2. **`yolo_road_hazard` (Trained Object Detector — Optional Weights)**
   - Configurable `ultralytics.YOLO` wrapper supporting CPU inference (`device="cpu"`), SHA-256 weight checksums, custom `input_size`, and class mapping.
   - If `YOLO_WEIGHTS` is unset or weights/ultralytics are missing, it reports `status="unavailable"` with setup instructions rather than substituting unrelated COCO weights.

---

## 5. Evaluation Methodology

- **1-to-1 Greedy IoU Matching**: Predictions are filtered at `confidence >= conf_threshold`, sorted descending by confidence, and matched 1-to-1 to unmatched ground-truth boxes of the same class (`IoU >= iou_threshold`, default `0.50`). Duplicate detections on an already-matched GT count as false positives.
- **Metrics**: Precision, Recall, F1, all-point interpolated per-class AP, `mAP@0.5`, `mAP@0.5:0.95`, mean IoU, confusion matrix (including cross-class confusion, `background` FPs, and `missed_fn`), and latency/throughput. See [docs/model_evaluation_methodology.md](docs/model_evaluation_methodology.md).

---

## 6. Installation & Execution

### Backend + Built Frontend (SQLite, CPU)
```bash
cd backend
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --port 8000
```
Open http://localhost:8000 (API docs at http://localhost:8000/docs).

### Frontend Development
```bash
cd frontend
npm install
npm run dev    # http://localhost:5173 (proxies /api and /uploads to :8000)
npm run build  # rebuilds frontend/dist served by FastAPI
```

### Optional YOLO Weights
```bash
pip install -r backend/requirements-yolo.txt
export YOLO_WEIGHTS=/path/to/road_hazard_weights.pt
```

### CLI Commands (Reproducibility & Experiment Pipeline)
Run from `backend/`:
1. **Prepare sample or import external dataset**:
   ```bash
   python -m app.vision.cli prepare-dataset --sample
   # Or import RDD2022 / VOC / YOLO / COCO:
   python -m app.vision.cli prepare-dataset --dataset-id my_rdd --source-dir /path/to/data --format rdd2022_voc --license CC-BY-4.0 --permitted-use "Research"
   ```
2. **Validate dataset**:
   ```bash
   python -m app.vision.cli validate-dataset --dataset-id sample_road_hazards
   ```
3. **Run inference**:
   ```bash
   python -m app.vision.cli infer --model opencv_heuristic --dataset-id sample_road_hazards --split test
   ```
4. **Evaluate model**:
   ```bash
   python -m app.vision.cli evaluate --model opencv_heuristic --dataset-id sample_road_hazards --split test --iou 0.5 --conf 0.35
   ```
5. **Compare models**:
   ```bash
   python -m app.vision.cli compare --models opencv_heuristic yolo_road_hazard --dataset-id sample_road_hazards --split test
   ```
6. **Generate final Markdown report**:
   ```bash
   python -m app.vision.cli report --run-id <RUN_ID>
   ```
7. **Visual Task Factory (generate & evaluate Visual QA tasks)**:
   ```bash
   python -m app.vision.cli generate-tasks --dataset-id zenodo_road_damage --split test
   python -m app.vision.cli eval-vqa --dataset-id zenodo_road_damage --split test --evaluator yolo_road_hazard
   ```

---

## 7. Hardware Requirements

- **Baseline & Evaluation Platform**: Standard x86_64/ARM64 CPU (tested on Windows 11, 12-core CPU, 8+ GB RAM recommended). No GPU required.
- **YOLO Inference/Training**: CPU supported (`device="cpu"`); CUDA GPU optional for faster batch inference or fine-tuning.

---

## 8. Actual Results

### Real-World Benchmark (`zenodo_road_damage`, locked `test` split: 302 images, 447 GT boxes, `IoU >= 0.50`)

Recorded in `evidence/comparisons/comparison_20261205T040838Z_016d33.json`:

| Model | Type | Precision | Recall | F1 | mAP@0.5 | mAP@0.5:0.95 | FP / FN | Latency |
|---|---|---|---|---|---|---|---|---|
| `opencv_heuristic` (`conf >= 0.35`) | `classical_cv_baseline` | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 77 / 447 | 6.135 ms/img (163.01 img/s) |
| `yolo_road_hazard` (`conf >= 0.25`) | `trained_object_detector` | **0.6066** | **0.0830** | **0.1460** | **0.0709** | **0.0219** | **24 / 409** | 105.833 ms/img (9.45 img/s) |

- **`yolo_road_hazard`** (`yolov8n.pt` fine-tuned 8 epochs on CPU, `evidence/models/best.pt`): `pothole` AP@0.5=`0.0873` (`P=0.500`, `R=0.112`), `road_crack` AP@0.5=`0.0545` (`P=0.760`, `R=0.067`), mean matched IoU=`0.6776`.
- **`opencv_heuristic`**: Failed completely on real street scenes (0 TP, 77 FPs from shadows/markings/manholes), illustrating why synthetic fixture scores cannot be extrapolated to deployment.

### Synthetic Sample Fixture (`sample_road_hazards`, `test` split: 6 images, 6 GT boxes)

Recorded in `evidence/runs/20261204T094412Z_sample_road_hazards_test_opencv_heuristic_ffa66a/`:
- `opencv_heuristic`: Precision=`0.6000`, Recall=`0.5000`, F1=`0.5455`, mAP@0.5=`0.5000`, mAP@0.5:0.95=`0.2917` (`pothole` AP@0.5=`1.0`, `road_crack` AP@0.5=`0.0`).

---

## 9. Tests

```bash
cd backend
pytest -v   # 21 tests: geo, routing fallback, detector, dataset validation, parsers, IoU/AP/CM, evaluation API
```

---

## 10. Documentation & Evidence

- [docs/technical_report.md](docs/technical_report.md)
- [docs/dataset_documentation.md](docs/dataset_documentation.md)
- [docs/model_evaluation_methodology.md](docs/model_evaluation_methodology.md)
- [docs/error_analysis.md](docs/error_analysis.md)
- `evidence/` (experiment JSON/CSV outputs, failure reports, visualizations)

---

## 11. Known Limitations

- Bundled `sample_road_hazards` is a synthetic development fixture; real-world accuracy requires importing an annotated street dataset (e.g., RDD2022) and supplying trained YOLO weights.
- `occlusion` and `viewpoint` robustness slices are marked `unavailable` unless explicitly annotated in dataset metadata.
- Walking route scores estimate **reported infrastructure-hazard risk only** — not crime risk or personal safety guarantees.
- Authority dashboard status/review actions have no authentication layer yet; add auth before public deployment.
