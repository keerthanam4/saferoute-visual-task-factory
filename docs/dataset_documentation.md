# SafeRoute Dataset Documentation

## 1. Visual Problem & Class Taxonomy

**Research Problem**: *"Automated Detection and Evaluation of Road-Surface Hazards for Pedestrian Infrastructure Assessment."*

SafeRoute strictly separates **benchmark visual classes** (classes verified by object-detection dataset annotations) from **application hazard categories** (used in civic reporting, map pins, and pedestrian routing):

| Canonical Benchmark Class | Common Dataset Aliases (e.g., RDD2022) | Mapped SafeRoute App Category | Notes |
|---|---|---|---|
| `pothole` | `pothole`, `D40` | `pothole` | Supported directly by road-damage datasets |
| `road_crack` | `crack`, `road_crack`, `broken_footpath` | `broken_footpath` | Coarse crack class / proxy for damaged pavement |
| `longitudinal_crack` | `D00`, `longitudinal_crack` | `broken_footpath` | Fine-grained RDD2022 crack subtype |
| `transverse_crack` | `D10`, `transverse_crack` | `broken_footpath` | Fine-grained RDD2022 crack subtype |
| `alligator_crack` | `D20`, `alligator_crack` | `broken_footpath` | Fine-grained RDD2022 crack subtype |

Application-only categories (`open_drain`, `streetlight_issue`, `obstruction`) are **not assumed** to be supported by road-damage benchmarks unless an imported dataset's annotations explicitly establish them.

---

## 2. Supported Import Formats & Common Schema

Implemented in `backend/app/vision/dataset.py`:
- **Formats**: `yolo` (`classes.txt` + `.txt`), `coco` (`annotations.json`), `pascal_voc` / `rdd2022_voc` (`.xml` including RDD2022 codes `D00`, `D10`, `D20`, `D40`), and SafeRoute's canonical `dataset_manifest.json`.
- **Required Provenance & License Policy**:
  Every dataset manifest records `dataset_id`, `name`, `version`, `source_url`, `license`, `permitted_use`, `download_date`, `annotation_format`, `classes`, and `is_synthetic_sample`. Importing or validating a dataset with missing or unclear (`unknown`, `unclear`, `none`) license metadata is rejected.
- **Automated Integrity Checks (`validate_manifest`)**:
  - Missing image files
  - Corrupt or undecodable images (PIL `verify()` + OpenCV `imread`)
  - Exact duplicate images via MD5 checksum
  - Bounding-box coordinate bounds (`0 <= x1 < x2 <= width`, `0 <= y1 < y2 <= height`) and finite values
  - Class name validation against declared benchmark classes
  - Cross-split `group_id` and MD5 leakage checks

---

## 3. Leakage-Free Reproducible Splitting

`assign_group_splits()` groups related frames by `group_id` (from an optional `--group-csv`, subdirectory name, or filename sequence prefix such as `loc_01_a.jpg` / `India_0001_a.jpg`) and merges identical MD5 checksums into the same group. Greedy deterministic bin-packing (`seed=42` by default) assigns whole groups to `train`, `val`, or `test`. Once `test` is assigned, `preserve_locked_test=True` keeps test image IDs isolated from subsequent re-splitting or threshold tuning.

---

## 4. Bundled Development Fixture (`sample_road_hazards`)

- **Location**: `datasets/sample_road_hazards/`
- **License**: `MIT (Repository Synthetic Sample Fixture)`
- **Flag**: `is_synthetic_sample = true`
- **Important Notice**: This dataset is **synthetic** and exists exclusively for software testing, CI verification, and pipeline demonstration. It must **never** be cited as evidence of real-world model accuracy.
- **Current Statistics** (verified via `python -m app.vision.cli validate-dataset`):
  - **Total images**: 18 (3 clean negatives, 15 hazard images)
  - **Total ground-truth boxes**: 16 (`pothole`: 10 across 10 images; `road_crack`: 6 across 6 images)
  - **Splits**: `train=8`, `val=4`, `test=6` (0 leakage groups, 0 corrupt/missing/duplicate files)
  - **Dimensions**: Width 320–640 px (median 640 px), Height 240–480 px (median 480 px)
  - **Derived Image Conditions**: `daylight_normal`: 16, `low_light`: 2; `sharp`: 16, `blurry`: 2; `standard_res`: 16, `low_res`: 2; `occlusion` and `viewpoint`: marked `unavailable_unless_annotated`.

---

## 5. Imported Real-World Public Dataset (`zenodo_road_damage`)

- **Dataset**: Road Damage Dataset (Rome/Sacrofano, Italy)
- **Source**: `https://zenodo.org/records/17834373` (DOI `10.5281/zenodo.17834373`)
- **License**: `CC-BY-4.0`
- **Permitted Use**: Academic, research, and hackathon evaluation (with attribution)
- **Format**: YOLO polygon bounding-box annotations converted to canonical axis-aligned `xyxy` (`pothole`, `road_crack`; distractor `manhole` annotations excluded from hazard ground truth so false alarms on manholes are penalized)
- **Leakage Prevention**: Grouped into 66 capture-session groups (`gopro_*`, `seq_*`, `phone_*`) via `groups.csv` + MD5 checksum deduplication before splitting
- **Verified Statistics** (`python -m app.vision.cli validate-dataset --dataset-id zenodo_road_damage`):
  - **Total images**: 2,009 (`640x360`, 352 negative/manhole-only frames, `is_synthetic_sample = false`)
  - **Total hazard boxes**: 3,779 (`pothole`: 1,261 across 795 images; `road_crack`: 2,518 across 1,375 images)
  - **Splits**: `train = 1,406`, `val = 301`, `test = 302` (0 leakage groups, 0 cross-split MD5 duplicates; 5 exact duplicate pairs flagged inside raw source)
  - **Derived Conditions**: `daylight_normal`: 1,916, `low_light`: 93; `high_contrast`: 1,594, `normal_contrast`: 415; `hazard_size`: `small=1,059`, `medium=2,234`, `large=486`; `occlusion` and `viewpoint`: `unavailable_unless_annotated`

---

## 6. Importing Additional Public Road-Damage Datasets (e.g., RDD2022)

SafeRoute never silently downloads datasets with unclear licenses. To evaluate on a public road-damage dataset such as **RDD2022** (CC BY 4.0, Arya et al.) after downloading it from its official repository:

```bash
cd backend
python -m app.vision.cli prepare-dataset \
  --dataset-id rdd2022_subset \
  --source-dir /path/to/RDD2022_subset \
  --format rdd2022_voc \
  --name "RDD2022 Pedestrian Road Damage Subset" \
  --version "2022" \
  --source-url "https://github.com/sekilab/RoadDamageDetector" \
  --license "CC-BY-4.0" \
  --permitted-use "Academic and hackathon research evaluation" \
  --download-date "2026-12-04"
```
