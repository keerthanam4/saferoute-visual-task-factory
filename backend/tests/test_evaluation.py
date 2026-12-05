import json
import os
import tempfile
from pathlib import Path

_tmp = tempfile.mkdtemp()
os.environ.setdefault("DATABASE_URL", f"sqlite:///{_tmp}/test_eval.db")
os.environ.setdefault("UPLOAD_DIR", f"{_tmp}/uploads")
os.environ["DATASETS_DIR"] = f"{_tmp}/datasets"
os.environ["EVIDENCE_DIR"] = f"{_tmp}/evidence"

from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

from app.main import app  # noqa: E402
from app.vision.dataset import (  # noqa: E402
    DatasetMetadata,
    assign_group_splits,
    coco_to_xyxy,
    compute_dataset_stats,
    create_sample_dataset,
    import_external_dataset,
    load_manifest,
    validate_bbox_xyxy,
    validate_manifest,
    xyxy_to_yolo,
    yolo_to_xyxy,
)
from app.vision.experiments import compare_models_on_dataset, run_evaluation  # noqa: E402
from app.vision.metrics import (  # noqa: E402
    compute_ap,
    compute_iou,
    evaluate_predictions,
    match_image_predictions,
)
from app.vision.models import OpenCVHeuristicBaseline, YOLOHazardDetector  # noqa: E402
from app.vision.train_yolo import export_train_val_to_yolo  # noqa: E402


# ------------------------------------------------------------ bbox & conversions
def test_bbox_conversions_roundtrip():
    xyxy = yolo_to_xyxy(0.5, 0.5, 0.25, 0.5, 400, 200)
    assert xyxy == [150.0, 50.0, 250.0, 150.0]
    yolo = xyxy_to_yolo(xyxy, 400, 200)
    assert yolo == [0.5, 0.5, 0.25, 0.5]
    assert coco_to_xyxy(10, 20, 30, 40) == [10.0, 20.0, 40.0, 60.0]
    assert validate_bbox_xyxy([0, 0, 100, 100], 400, 200)[0] is True
    assert validate_bbox_xyxy([0, 0, 500, 100], 400, 200)[0] is False
    assert validate_bbox_xyxy([50, 50, 50, 80], 400, 200)[0] is False


# ------------------------------------------------------------ dataset & parsers
def test_sample_dataset_creation_validation_and_split_integrity(tmp_path):
    ds_dir = tmp_path / "sample_ds"
    manifest = create_sample_dataset(ds_dir, seed=7)
    val = validate_manifest(manifest, ds_dir)
    assert val["valid"] is True, val
    assert val["leakage_groups"] == []
    assert val["leakage_md5s"] == []

    stats = compute_dataset_stats(manifest)
    assert stats["is_synthetic_sample"] is True
    assert stats["total_images"] == 18
    assert sum(stats["split_sizes"].values()) == 18
    assert stats["split_sizes"]["test"] > 0

    # Ensure locked test set stays intact on re-splitting
    old_test_ids = {r["image_id"] for r in manifest["images"] if r["split"] == "test"}
    assign_group_splits(manifest["images"], seed=999, preserve_locked_test=True)
    new_test_ids = {r["image_id"] for r in manifest["images"] if r["split"] == "test"}
    assert old_test_ids == new_test_ids


def test_dataset_validation_catches_missing_corrupt_duplicate_and_bad_license(tmp_path):
    ds_dir = tmp_path / "bad_ds"
    manifest = create_sample_dataset(ds_dir, seed=11)

    # Corrupt one image, delete another, duplicate one, and set unclear license
    img_paths = sorted((ds_dir / "images").glob("*.jpg"))
    img_paths[0].write_bytes(b"corrupt-bytes")
    img_paths[1].unlink()
    img_paths[2].write_bytes(img_paths[3].read_bytes())
    manifest["metadata"]["license"] = "unknown"

    val = validate_manifest(manifest, ds_dir)
    assert val["valid"] is False
    assert len(val["corrupt_files"]) == 1
    assert len(val["missing_files"]) == 1
    assert len(val["duplicate_groups"]) >= 1
    assert any("license" in e.lower() for e in val["errors"])


def test_import_yolo_and_voc_rdd2022_annotations(tmp_path):
    # 1) YOLO fixture (including both 5-token bbox and 9-token polygon lines)
    yolo_src = tmp_path / "yolo_src"
    (yolo_src / "images").mkdir(parents=True)
    (yolo_src / "labels").mkdir(parents=True)
    Image.new("RGB", (200, 100), (120, 120, 120)).save(yolo_src / "images" / "loc_1_a.jpg")
    (yolo_src / "labels" / "loc_1_a.txt").write_text(
        "0 0.5 0.5 0.4 0.5\n1 0.1 0.2 0.3 0.2 0.3 0.6 0.1 0.6\n",
        encoding="utf-8",
    )

    yolo_meta = DatasetMetadata(
        dataset_id="yolo_test",
        name="YOLO Fixture",
        version="1.0",
        source_url="local://yolo",
        license="CC-BY-4.0",
        permitted_use="Research test",
        download_date="2026-12-04",
        annotation_format="yolo",
        classes=["pothole", "road_crack"],
    )
    m_yolo = import_external_dataset(
        yolo_src, tmp_path / "yolo_out", "yolo", yolo_meta, yolo_classes=["pothole", "road_crack"]
    )
    assert m_yolo["images"][0]["annotations"][0]["bbox_xyxy"] == [60.0, 25.0, 140.0, 75.0]
    assert m_yolo["images"][0]["annotations"][1]["bbox_xyxy"] == [20.0, 20.0, 60.0, 60.0]

    # Verify export_train_val_to_yolo excludes test split
    ds_exp = tmp_path / "sample_export_ds"
    create_sample_dataset(ds_exp, seed=42)
    exp_info = export_train_val_to_yolo(ds_exp, tmp_path / "yolo_train_export")
    assert exp_info["counts"]["excluded_test"] > 0
    assert (tmp_path / "yolo_train_export" / "data.yaml").exists()

    # 2) RDD2022 Pascal VOC XML fixture
    voc_src = tmp_path / "voc_src"
    (voc_src / "images").mkdir(parents=True)
    (voc_src / "annotations" / "xmls").mkdir(parents=True)
    Image.new("RGB", (300, 300), (100, 100, 100)).save(voc_src / "images" / "India_0001_a.jpg")
    (voc_src / "annotations" / "xmls" / "India_0001_a.xml").write_text(
        "<annotation><object><name>D40</name><bndbox><xmin>10</xmin><ymin>20</ymin>"
        "<xmax>110</xmax><ymax>120</ymax></bndbox></object>"
        "<object><name>D00</name><bndbox><xmin>150</xmin><ymin>50</ymin>"
        "<xmax>200</xmax><ymax>250</ymax></bndbox></object></annotation>",
        encoding="utf-8",
    )
    voc_meta = DatasetMetadata(
        dataset_id="rdd_sample",
        name="RDD VOC Fixture",
        version="1.0",
        source_url="https://example.org/rdd2022",
        license="CC-BY-4.0",
        permitted_use="Research",
        download_date="2026-12-04",
        annotation_format="rdd2022_voc",
        classes=["pothole", "longitudinal_crack"],
    )
    m_voc = import_external_dataset(voc_src, tmp_path / "voc_out", "rdd2022_voc", voc_meta)
    cls_names = [a["class_name"] for a in m_voc["images"][0]["annotations"]]
    assert cls_names == ["pothole", "longitudinal_crack"]


# ------------------------------------------------------------ metrics & matching
def test_iou_and_one_to_one_matching_prevents_double_counting():
    assert round(compute_iou([0, 0, 10, 10], [0, 0, 10, 10]), 4) == 1.0
    assert compute_iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0
    assert round(compute_iou([0, 0, 10, 10], [5, 0, 15, 10]), 4) == round(50 / 150, 4)

    gts = [{"class_name": "pothole", "bbox_xyxy": [10, 10, 110, 110]}]
    # Two overlapping predictions for the same GT box: only highest confidence can be TP
    preds = [
        {"class_name": "pothole", "bbox_xyxy": [12, 12, 108, 108], "confidence": 0.9},
        {"class_name": "pothole", "bbox_xyxy": [15, 15, 105, 105], "confidence": 0.8},
    ]
    m = match_image_predictions(preds, gts, iou_threshold=0.5, conf_threshold=0.25)
    assert len(m["matched_pairs"]) == 1
    assert m["matched_pairs"][0]["pred"]["confidence"] == 0.9
    assert len(m["false_positives"]) == 1
    assert m["false_positives"][0]["reason"] == "duplicate_detection"
    assert len(m["false_negatives"]) == 0


def test_precision_recall_ap_and_confusion_matrix():
    records = [
        {
            "image_id": "img1",
            "annotations": [
                {"class_name": "pothole", "bbox_xyxy": [0, 0, 50, 50]},
                {"class_name": "road_crack", "bbox_xyxy": [60, 60, 120, 120]},
            ],
        },
        {
            "image_id": "img2",
            "annotations": [
                {"class_name": "pothole", "bbox_xyxy": [10, 10, 60, 60]},
            ],
        },
    ]
    preds = {
        "img1": [
            {"class_name": "pothole", "bbox_xyxy": [0, 0, 50, 50], "confidence": 0.9},  # TP
            {"class_name": "pothole", "bbox_xyxy": [60, 60, 120, 120], "confidence": 0.7},  # wrong_class FP on road_crack
        ],
        "img2": [
            {"class_name": "road_crack", "bbox_xyxy": [200, 200, 240, 240], "confidence": 0.6},  # background FP
        ],
    }
    res = evaluate_predictions(records, preds, classes=["pothole", "road_crack"], iou_threshold=0.5, conf_threshold=0.25)
    assert res["total_tp"] == 1
    assert res["false_positive_count"] == 2
    assert res["false_negative_count"] == 1  # img2 pothole missed (img1 road_crack counted in wrong_class)
    assert res["confusion_matrix"]["matrix"]["pothole"]["pothole"] == 1
    assert res["confusion_matrix"]["matrix"]["road_crack"]["pothole"] == 1
    assert res["confusion_matrix"]["matrix"]["background"]["road_crack"] == 1
    assert res["confusion_matrix"]["matrix"]["pothole"]["missed_fn"] == 1
    assert 0.0 <= res["mAP@0.5"] <= 1.0
    assert compute_ap([0.5, 1.0], [1.0, 0.5]) > 0.5


# ------------------------------------------------------------ experiment & missing weights
def test_evaluation_storage_and_missing_yolo_weights(tmp_path):
    ds_dir = tmp_path / "ds"
    ev_dir = tmp_path / "ev"
    create_sample_dataset(ds_dir, seed=42)

    # 1) OpenCV baseline evaluation persists JSON, CSV, predictions, visualizations
    base_run = run_evaluation(ds_dir, ev_dir, OpenCVHeuristicBaseline(), split="test")
    assert base_run["status"] == "completed"
    assert base_run["model"]["is_trained_model"] is False
    assert Path(base_run["output_locations"]["run_json"]).exists()
    assert Path(base_run["output_locations"]["metrics_csv"]).exists()
    assert Path(base_run["output_locations"]["failure_report_md"]).exists()

    # 2) YOLO with missing weights honestly reports unavailable (no fabricated scores)
    yolo_det = YOLOHazardDetector(weights_path=str(tmp_path / "missing.pt"))
    yolo_run = run_evaluation(ds_dir, ev_dir, yolo_det, split="test")
    assert yolo_run["status"] == "unavailable"
    assert yolo_run["metrics"] is None
    assert "does not exist" in yolo_run["unavailable_reason"]

    # 3) Comparison keeps both runs and picks best strictly from completed runs
    cmp_res = compare_models_on_dataset(
        ds_dir,
        ev_dir,
        [{"model_id": "opencv_heuristic"}, {"model_id": "yolo_road_hazard"}],
        split="test",
    )
    assert cmp_res["completed_runs"] == 1
    assert cmp_res["best_model"]["model_id"] == "opencv_heuristic"


# ------------------------------------------------------------ API & dashboard integration
def test_evaluation_api_endpoints_and_report_verification():
    with TestClient(app) as client:
        ov = client.get("/api/eval/overview")
        assert ov.status_code == 200
        ov_data = ov.json()
        assert ov_data["datasets"][0]["metadata"]["dataset_id"] == "sample_road_hazards"

        ds = client.get("/api/eval/datasets/sample_road_hazards")
        assert ds.status_code == 200
        assert ds.json()["validation"]["valid"] is True
        first_test_img = next(i for i in ds.json()["images"] if i["split"] == "test")

        # Run evaluation via API
        r_run = client.post(
            "/api/eval/run",
            json={"dataset_id": "sample_road_hazards", "model_id": "opencv_heuristic", "split": "test"},
        )
        assert r_run.status_code == 200
        run_id = r_run.json()["run_id"]
        assert r_run.json()["status"] == "completed"

        # Exports
        assert client.get(f"/api/eval/runs/{run_id}/export/json").status_code == 200
        assert client.get(f"/api/eval/runs/{run_id}/export/csv").status_code == 200
        md_resp = client.get(f"/api/eval/runs/{run_id}/export/markdown")
        assert md_resp.status_code == 200 and "SafeRoute Track 2" in md_resp.text

        # Prediction Explorer
        exp = client.post(
            "/api/eval/explore",
            data={"dataset_id": "sample_road_hazards", "image_id": first_test_img["image_id"]},
        )
        assert exp.status_code == 200
        assert len(exp.json()["models"]) >= 2

        # Report review_status integration
        dash = client.get("/api/dashboard").json()
        assert "ai_detected_count" in dash and "needs_review_count" in dash

        # Visual Task Factory (VQA) endpoints
        vqa_gen = client.post("/api/eval/vqa/generate", json={"dataset_id": "sample_road_hazards", "split": "test"})
        assert vqa_gen.status_code == 200
        assert vqa_gen.json()["summary"]["total_tasks"] > 0

        vqa_run = client.post(
            "/api/eval/vqa/run",
            json={"dataset_id": "sample_road_hazards", "evaluator_id": "opencv_heuristic", "split": "test"},
        )
        assert vqa_run.status_code == 200
        assert vqa_run.json()["status"] == "completed"
        assert 0.0 <= vqa_run.json()["accuracy"] <= 1.0

        # Gemini VLM without API key reports unavailable honestly
        vqa_vlm = client.post(
            "/api/eval/vqa/run",
            json={"dataset_id": "sample_road_hazards", "evaluator_id": "vlm_gemini", "split": "test"},
        )
        assert vqa_vlm.status_code == 200
        assert vqa_vlm.json()["status"] == "unavailable"
