# Innodata AI Hackathon (Track 2: Visual Task Factory) — Submission Kit

> **Submission Deadline**: Sunday, Dec 06, 2026 · **11:55 PM IST**
> **Track**: `Visual Task Factory`

---

## 1. Ready-to-Paste Hack2skill Form Fields

### Field 1: Challenges \*
Select: **`Visual Task Factory`**

### Field 2: Prototype Brief \* *(within 1,024-character limit)*
> Copy everything inside the code block below:

```text
SafeRoute is a visual AI task factory, model evaluation platform, and pedestrian hazard-aware routing system built around Automated Detection and Evaluation of Road-Surface Hazards for Pedestrian Infrastructure Assessment.

Our pipeline programmatically generates synthetic road-hazard scenes (varying lighting, blur, resolution, shadow contrast, and hazard scale) and converts both synthetic and real annotated datasets (Zenodo Road Damage, 2,009 images, CC-BY-4.0) into verifiable Visual QA tasks (presence, counting, dominant hazard, spatial quadrant) with ground-truth bounding boxes derived independently of evaluated models.

Evaluating across 302 locked test images (1,088 VQA tasks), a classical OpenCV baseline collapsed from 0.500 mAP@0.5 on synthetic scenes to 0.000 mAP@0.5 (29.2% VQA) on real streets, while CPU-trained YOLOv8n achieved 60.7% precision (37.1% VQA, 5x spatial accuracy) and gates low-confidence detections with human review before affecting SafeRoute walking scores.
```

### Field 3: Technology Stack being used \* *(within 1,024-character limit)*
> Copy everything inside the code block below:

```text
Python 3.12, FastAPI, SQLAlchemy, SQLite/PostGIS, OpenCV (opencv-python-headless), Pillow, NumPy, PyTorch (CPU), Ultralytics YOLOv8n, httpx (Gemini/OpenAI-compatible VLM adapters), Pytest (21 automated tests), React 18, Tailwind CSS, Vite, Leaflet, leaflet.heat, OpenStreetMap, OSRM walking router.
```

### Field 4: GitHub Public Repository Link \*
Push `C:\Users\mkeer\OneDrive\Desktop\saferoute` to a **public** GitHub repository (`.gitignore` already excludes `.venv/`, `node_modules/`, `backend/runs_train/`, `backend/yolov8n.pt`, `*.db`, and `backend/uploads/`) and paste the `https://github.com/<your-username>/saferoute` URL.

### Field 5: Demo Video Link \*
Record a 2–3 minute screen capture (see Section 3 below), upload as **Unlisted YouTube** / **Loom** / **Google Drive (Anyone with link)**, and paste the URL.

### Field 6: Solution Deck (PDF, max 5 MB) \*
Open the official Google Slides template from the Hack2skill Resources page, populate the slides in Section 2 below, and export as **PDF (< 5 MB)**.

---

## 2. Solution Deck Slide-by-Slide Content

- **Slide 1 — Title & Team**:
  - *SafeRoute: Visual Task Factory & Model Evaluation for Pedestrian Road-Hazard Intelligence*
  - Track 2: Visual Task Factory | Team Name: **QUAD** | Team Leader: **Bhavya Sri**
- **Slide 2 — Why This Visual Problem Matters**:
  - Potholes and cracked surfaces create severe safety and accessibility hazards for pedestrians, wheelchair users, and the elderly.
  - Deploying unverified vision detectors directly into civic routing causes false alarms (shadows/manholes) and missed hazards.
- **Slide 3 — Visual Task Factory & Independent Verification**:
  - **Parametric Synthetic Generator** (`sample_road_hazards`): controls lighting, blur, resolution, shadows, and object scale with exact pixel-level ground truth.
  - **Real-World Import & Anti-Leakage Splits**: `zenodo_road_damage` (2,009 images, 3,779 boxes, `CC-BY-4.0`) grouped by 66 capture sessions (`train=1,406`, `val=301`, `test=302`).
  - **Automated VQA Task Generation**: 4 verifiable task families (`hazard_presence`, `hazard_counting`, `dominant_hazard_type`, `spatial_quadrant`) — 1,088 test tasks derived strictly from GT boxes, independent of any model.
- **Slide 4 — System Architecture**:
  - Backend: FastAPI + modular `backend/app/vision/` (`taxonomy.py`, `dataset.py`, `models.py`, `metrics.py`, `analysis.py`, `task_factory.py`, `experiments.py`, `cli.py`).
  - Frontend: React + Leaflet + **AI Model Evaluation** dashboard (Dataset Overview, Model Performance, Model Comparison, Prediction Explorer, Failure Analysis, Export, Visual Task Factory).
- **Slide 5 — Real Evaluation Results (Synthetic vs. Real-World)**:
  - **Object Detection (302 real test images, 447 GT boxes, `IoU >= 0.50`)**:
    - OpenCV Baseline: `0.500` mAP@0.5 on synthetic -> **`0.000`** mAP@0.5 (`77` FPs) on real streets.
    - CPU-Trained YOLOv8n (8 epochs): **`60.7%` precision**, `0.0709` mAP@0.5, `0.6776` mean matched IoU, **3.2x fewer FPs** (`24` vs. `77`).
  - **Visual Task Factory VQA (1,088 real test tasks)**:
    - OpenCV VQA Adapter: **`29.2%`** (`3.2%` spatial quadrant).
    - YOLOv8n VQA Adapter: **`37.1%`** (`63.6%` counting, `16.1%` spatial quadrant).
    - Frontier VLM Adapters (`Gemini` / `OpenAI`): plug-and-play via API key (honestly marked `unavailable` when unconfigured).
- **Slide 6 — Error Analysis & Engineering Insights**:
  - Why classical CV fails: shadow dark-blob FPs, full-lower-frame crack box mismatch, multi-hazard suppression.
  - Why 8-epoch CPU YOLO misses small cracks (`8.3%` recall, `105.8 ms/img`): low-resolution budget & small-object scale (`8.5%` small vs `18.8%` large recall).
  - Unannotated slices (`occlusion`, `viewpoint`) transparently reported as `unavailable`.
- **Slide 7 — Real-World SafeRoute Integration & Responsible AI**:
  - Low-confidence detections (`needs_review`) require human confirmation before entering public civic routing.
  - Walking route scores explicitly framed as *estimated reported infrastructure-hazard risk*, never crime risk or safety guarantees.
- **Slide 8 — Reproducibility, Tests & Roadmap**:
  - 21 deterministic `pytest` tests passing; reproducible JSON/CSV/Markdown evidence in `evidence/`.
  - Next: full GPU training on RDD2022 (`CC-BY-4.0`) + frontier Gemini VLM benchmarking with Hack2skill credits.

---

## 3. 2.5-Minute Demo Video Script

1. **0:00–0:30 (SafeRoute App)**: Open `http://localhost:8000` -> show **Safe route** comparison (Wheelchair profile, infrastructure-hazard risk disclaimer) and **Report hazard** (upload `sample_images/synthetic_pothole.jpg`, point out human-verification gate).
2. **0:30–1:15 (Dataset & Detection Benchmark)**: Switch to **AI Model Evaluation** -> select **`zenodo_road_damage`** -> show **A. Dataset Overview** (2,009 images, capture-session split, `CC-BY-4.0`) and **C. Model Comparison** (OpenCV `0.000` mAP vs. YOLOv8n `60.7%` precision).
3. **1:15–2:00 (Prediction Explorer & Failure Analysis)**: Open **D. Prediction Explorer** on a real test image (Green GT vs. Orange/Red Predictions + IoU) -> open **E. Failure Analysis** (condition slices + `occlusion`/`viewpoint` unavailable transparency).
4. **2:00–2:30 (Visual Task Factory & Export)**: Open **G. Visual Task Factory (VQA)** -> show generated questions, independent GT reference answers, and `37.1%` vs. `29.2%` VQA accuracy -> finish on **F. Export** (JSON/CSV/Markdown report).
