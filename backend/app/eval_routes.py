"""FastAPI router for Track 2 Visual AI Evaluation endpoints (/api/eval/*)."""
from __future__ import annotations

import io
from dataclasses import asdict
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse, Response
from PIL import Image
from pydantic import BaseModel, Field

from . import config
from .vision.dataset import (
    compute_dataset_stats,
    create_sample_dataset,
    load_manifest,
    validate_manifest,
)
from .vision.experiments import (
    build_research_markdown_report,
    compare_models_on_dataset,
    compare_runs,
    list_runs,
    load_run,
    load_run_predictions,
    run_evaluation,
)
from .vision.metrics import compute_iou, match_image_predictions
from .vision.models import get_detector, list_models
from .vision.task_factory import (
    generate_visual_qa_tasks,
    list_vqa_evaluators,
    list_vqa_runs,
    load_visual_qa_tasks,
    run_vqa_evaluation,
)
from .vision.taxonomy import taxonomy_summary

router = APIRouter(prefix="/api/eval", tags=["visual-ai-evaluation"])


def _ensure_default_sample_dataset() -> None:
    sample_dir = config.DATASETS_DIR / config.DEFAULT_DATASET_ID
    if (
        config.DEFAULT_DATASET_ID == "sample_road_hazards"
        and not (sample_dir / "dataset_manifest.json").exists()
    ):
        create_sample_dataset(sample_dir)


def _resolve_dataset_dir(dataset_id: str) -> Path:
    if not dataset_id or "/" in dataset_id or "\\" in dataset_id or ".." in dataset_id:
        raise HTTPException(400, "Invalid dataset_id")
    _ensure_default_sample_dataset()
    ddir = (config.DATASETS_DIR / dataset_id).resolve()
    root = config.DATASETS_DIR.resolve()
    if root not in ddir.parents and ddir != root:
        raise HTTPException(400, "Invalid dataset path")
    if not (ddir / "dataset_manifest.json").exists():
        raise HTTPException(404, f"Dataset '{dataset_id}' not found")
    return ddir


def _list_dataset_ids() -> List[str]:
    _ensure_default_sample_dataset()
    if not config.DATASETS_DIR.exists():
        return []
    return sorted(
        p.name
        for p in config.DATASETS_DIR.iterdir()
        if p.is_dir() and (p / "dataset_manifest.json").exists()
    )


@router.get("/overview")
def eval_overview():
    dataset_ids = _list_dataset_ids()
    datasets = []
    for did in dataset_ids:
        ddir = config.DATASETS_DIR / did
        manifest = load_manifest(ddir)
        datasets.append(
            {
                "metadata": manifest["metadata"],
                "statistics": compute_dataset_stats(manifest),
                "split_policy": manifest.get("split_policy", {}),
            }
        )
    runs = list_runs(config.EVIDENCE_DIR)
    comparison = compare_runs(config.EVIDENCE_DIR) if runs else {"total_runs": 0, "completed_runs": 0, "best_model": None, "runs": [], "disagreements": []}
    return {
        "taxonomy": taxonomy_summary(),
        "datasets": datasets,
        "models": list_models(),
        "runs": runs,
        "comparison": comparison,
    }


@router.get("/datasets/{dataset_id}")
def get_dataset_detail(dataset_id: str, split: Optional[str] = None):
    ddir = _resolve_dataset_dir(dataset_id)
    manifest = load_manifest(ddir)
    validation = validate_manifest(manifest, ddir)
    stats = compute_dataset_stats(manifest)
    images = manifest["images"]
    if split:
        images = [im for im in images if im.get("split") == split]
    return {
        "metadata": manifest["metadata"],
        "split_policy": manifest.get("split_policy", {}),
        "validation": validation,
        "statistics": stats,
        "images": [
            {
                "image_id": im["image_id"],
                "file_name": im["file_name"],
                "width": im["width"],
                "height": im["height"],
                "group_id": im["group_id"],
                "split": im["split"],
                "conditions": im.get("conditions", {}),
                "annotations": im.get("annotations", []),
                "image_url": f"/api/eval/datasets/{dataset_id}/image/{im['image_id']}",
            }
            for im in images
        ],
    }


@router.post("/datasets/{dataset_id}/validate")
def validate_dataset_endpoint(dataset_id: str):
    ddir = _resolve_dataset_dir(dataset_id)
    manifest = load_manifest(ddir)
    return validate_manifest(manifest, ddir)


@router.get("/datasets/{dataset_id}/image/{image_id}")
def get_dataset_image(dataset_id: str, image_id: str):
    ddir = _resolve_dataset_dir(dataset_id)
    manifest = load_manifest(ddir)
    rec = next((im for im in manifest["images"] if im["image_id"] == image_id), None)
    if not rec:
        raise HTTPException(404, "Image not found in dataset")
    img_path = (ddir / rec["rel_path"]).resolve()
    if ddir not in img_path.parents or not img_path.exists():
        raise HTTPException(404, "Image file missing")
    return FileResponse(img_path)


class EvalRunRequest(BaseModel):
    dataset_id: str = config.DEFAULT_DATASET_ID
    model_id: str = "opencv_heuristic"
    split: str = "test"
    iou_threshold: float = Field(0.5, ge=0.1, le=0.95)
    conf_threshold: Optional[float] = Field(None, ge=0.0, le=1.0)
    collapse_cracks: bool = False
    weights_path: Optional[str] = None


@router.post("/run")
def trigger_eval_run(req: EvalRunRequest):
    ddir = _resolve_dataset_dir(req.dataset_id)
    kwargs = {}
    if req.conf_threshold is not None:
        kwargs["confidence_threshold"] = req.conf_threshold
    if req.weights_path:
        kwargs["weights_path"] = req.weights_path
    try:
        det = get_detector(req.model_id, **kwargs)
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    try:
        run_data = run_evaluation(
            dataset_dir=ddir,
            evidence_dir=config.EVIDENCE_DIR,
            detector=det,
            split=req.split,
            iou_threshold=req.iou_threshold,
            conf_threshold=req.conf_threshold,
            collapse_cracks=req.collapse_cracks,
        )
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    return run_data


class CompareRequest(BaseModel):
    dataset_id: str = config.DEFAULT_DATASET_ID
    split: str = "test"
    model_ids: List[str] = Field(default_factory=lambda: ["opencv_heuristic", "yolo_road_hazard"])
    iou_threshold: float = Field(0.5, ge=0.1, le=0.95)
    collapse_cracks: bool = False
    weights_path: Optional[str] = None


@router.post("/compare")
def trigger_compare(req: CompareRequest):
    ddir = _resolve_dataset_dir(req.dataset_id)
    specs = []
    for mid in req.model_ids:
        kw = {}
        if mid == "yolo_road_hazard" and req.weights_path:
            kw["weights_path"] = req.weights_path
        specs.append({"model_id": mid, "kwargs": kw})
    try:
        return compare_models_on_dataset(
            dataset_dir=ddir,
            evidence_dir=config.EVIDENCE_DIR,
            model_specs=specs,
            split=req.split,
            iou_threshold=req.iou_threshold,
            collapse_cracks=req.collapse_cracks,
        )
    except ValueError as exc:
        raise HTTPException(422, str(exc))


@router.get("/runs")
def get_runs():
    runs = list_runs(config.EVIDENCE_DIR)
    return {
        "runs": runs,
        "comparison": compare_runs(config.EVIDENCE_DIR),
    }


@router.get("/runs/{run_id}")
def get_run_detail(run_id: str):
    try:
        return load_run(config.EVIDENCE_DIR, run_id)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc))


@router.get("/runs/{run_id}/predictions")
def get_run_preds(run_id: str):
    try:
        run_data = load_run(config.EVIDENCE_DIR, run_id)
        preds = load_run_predictions(config.EVIDENCE_DIR, run_id)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc))
    return {"run": run_data, **preds}


@router.get("/runs/{run_id}/visualizations/{file_name}")
def get_run_visualization(run_id: str, file_name: str):
    if "/" in file_name or "\\" in file_name or ".." in file_name:
        raise HTTPException(400, "Invalid file name")
    vis_path = (config.EVIDENCE_DIR / "runs" / run_id / "visualizations" / file_name).resolve()
    runs_root = (config.EVIDENCE_DIR / "runs").resolve()
    if runs_root not in vis_path.parents or not vis_path.exists():
        raise HTTPException(404, "Visualization not found")
    return FileResponse(vis_path)


@router.get("/runs/{run_id}/export/{fmt}")
def export_run(run_id: str, fmt: str):
    try:
        run_data = load_run(config.EVIDENCE_DIR, run_id)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc))
    run_dir = Path(run_data["output_locations"]["run_dir"])
    fmt_low = fmt.lower()
    if fmt_low == "json":
        return FileResponse(
            run_dir / "run_result.json",
            media_type="application/json",
            filename=f"{run_id}.json",
        )
    if fmt_low == "csv":
        return FileResponse(
            run_dir / "metrics_summary.csv",
            media_type="text/csv",
            filename=f"{run_id}_metrics.csv",
        )
    if fmt_low in {"markdown", "md"}:
        ddir = _resolve_dataset_dir(run_data["dataset"]["dataset_id"])
        manifest = load_manifest(ddir)
        stats = compute_dataset_stats(manifest)
        cmp_out = compare_runs(config.EVIDENCE_DIR, dataset_dir=ddir)
        md = build_research_markdown_report(run_data, stats, comparison=cmp_out)
        return PlainTextResponse(
            md,
            media_type="text/markdown",
            headers={"Content-Disposition": f'attachment; filename="{run_id}_report.md"'},
        )
    raise HTTPException(400, "Export format must be json, csv, or markdown")


@router.post("/explore")
async def explore_prediction(
    dataset_id: Optional[str] = Form(None),
    image_id: Optional[str] = Form(None),
    iou_threshold: float = Form(0.5),
    conf_threshold: float = Form(0.25),
    image: Optional[UploadFile] = File(None),
):
    """Run all registered detectors on a dataset image (with GT) or an uploaded test image."""
    gts = []
    width, height = 0, 0
    conditions = {}
    image_url = None

    if image is not None:
        raw = await image.read()
        try:
            pil = Image.open(io.BytesIO(raw)).convert("RGB")
            width, height = pil.size
            img_bgr = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
        except Exception:
            raise HTTPException(400, "Invalid uploaded image")
    elif dataset_id and image_id:
        ddir = _resolve_dataset_dir(dataset_id)
        manifest = load_manifest(ddir)
        rec = next((im for im in manifest["images"] if im["image_id"] == image_id), None)
        if not rec:
            raise HTTPException(404, "Image not found in dataset")
        img_path = ddir / rec["rel_path"]
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            raise HTTPException(404, "Image file unreadable")
        width, height = rec["width"], rec["height"]
        gts = rec.get("annotations", [])
        conditions = rec.get("conditions", {})
        image_url = f"/api/eval/datasets/{dataset_id}/image/{image_id}"
    else:
        raise HTTPException(422, "Provide either (dataset_id + image_id) or an uploaded image")

    model_results = []
    for minfo in list_models():
        det = get_detector(minfo["model_id"])
        meta = asdict(det.metadata())
        res = det.predict_bgr(img_bgr, conf_threshold=conf_threshold)
        preds = res.get("predictions", [])
        # Annotate each prediction with its max IoU to any GT box
        for p in preds:
            best_iou = max(
                (compute_iou(p["bbox_xyxy"], g["bbox_xyxy"]) for g in gts),
                default=None,
            )
            best_same_iou = max(
                (compute_iou(p["bbox_xyxy"], g["bbox_xyxy"]) for g in gts if g["class_name"] == p["class_name"]),
                default=None,
            )
            p["max_gt_iou"] = round(best_iou, 4) if best_iou is not None else None
            p["same_class_gt_iou"] = round(best_same_iou, 4) if best_same_iou is not None else None

        match_summary = (
            match_image_predictions(preds, gts, iou_threshold=iou_threshold, conf_threshold=conf_threshold)
            if gts
            else None
        )
        model_results.append(
            {
                "model": meta,
                "available": res.get("available", False),
                "error": res.get("error"),
                "inference_time_ms": res.get("inference_time_ms"),
                "predictions": preds,
                "match_summary": match_summary,
            }
        )

    return {
        "width": width,
        "height": height,
        "image_url": image_url,
        "conditions": conditions,
        "ground_truth": gts,
        "iou_threshold": iou_threshold,
        "conf_threshold": conf_threshold,
        "models": model_results,
    }


# ---------------------------------------------------------------- Visual Task Factory (VQA)
class VQAGenerateRequest(BaseModel):
    dataset_id: str = config.DEFAULT_DATASET_ID
    split: Optional[str] = "test"


class VQARunRequest(BaseModel):
    dataset_id: str = config.DEFAULT_DATASET_ID
    evaluator_id: str = "yolo_road_hazard"
    split: Optional[str] = "test"
    max_tasks: Optional[int] = Field(None, ge=1, le=5000)
    conf_threshold: float = Field(0.25, ge=0.0, le=1.0)


@router.get("/vqa/overview")
def vqa_overview(dataset_id: Optional[str] = None):
    did = dataset_id or config.DEFAULT_DATASET_ID
    ddir = _resolve_dataset_dir(did)
    tasks_payload = load_visual_qa_tasks(ddir)
    return {
        "evaluators": list_vqa_evaluators(),
        "tasks_summary": (
            {k: v for k, v in tasks_payload.items() if k != "tasks"}
            if tasks_payload
            else None
        ),
        "sample_tasks": (tasks_payload.get("tasks", [])[:24] if tasks_payload else []),
        "runs": list_vqa_runs(config.EVIDENCE_DIR),
    }


@router.post("/vqa/generate")
def vqa_generate(req: VQAGenerateRequest):
    ddir = _resolve_dataset_dir(req.dataset_id)
    try:
        payload = generate_visual_qa_tasks(ddir, split=req.split, save=True)
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    return {
        "summary": {k: v for k, v in payload.items() if k != "tasks"},
        "sample_tasks": payload["tasks"][:24],
    }


@router.post("/vqa/run")
def vqa_run(req: VQARunRequest):
    ddir = _resolve_dataset_dir(req.dataset_id)
    try:
        return run_vqa_evaluation(
            dataset_dir=ddir,
            evidence_dir=config.EVIDENCE_DIR,
            evaluator_id=req.evaluator_id,
            split=req.split,
            max_tasks=req.max_tasks,
            conf_threshold=req.conf_threshold,
        )
    except ValueError as exc:
        raise HTTPException(422, str(exc))
