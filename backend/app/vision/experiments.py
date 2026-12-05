"""Reproducible evaluation experiment runner, run storage, and model comparison."""
from __future__ import annotations

import csv
import json
import os
import platform
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .analysis import (
    evaluate_by_conditions,
    extract_failure_examples,
    generate_failure_analysis_markdown,
    render_comparison_image,
)
from .dataset import compute_dataset_stats, load_manifest, validate_manifest
from .metrics import evaluate_predictions
from .models import BaseHazardDetector, get_detector


def collect_hardware_info() -> Dict[str, Any]:
    cuda_available = False
    cuda_device = None
    try:
        import torch  # type: ignore

        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            cuda_device = torch.cuda.get_device_name(0)
    except Exception:
        pass
    return {
        "os": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
        "cpu_count": os.cpu_count(),
        "python_version": platform.python_version(),
        "cuda_available": cuda_available,
        "cuda_device": cuda_device,
    }


def _make_run_id(model_id: str, dataset_id: str, split: str) -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    short = uuid.uuid4().hex[:6]
    return f"{ts}_{dataset_id}_{split}_{model_id}_{short}"


def _write_metrics_csv(run_data: Dict[str, Any], csv_path: Path) -> None:
    metrics = run_data.get("metrics") or {}
    per_class = metrics.get("per_class") or {}
    rows = []
    if metrics:
        rows.append(
            {
                "run_id": run_data["run_id"],
                "model_id": run_data["model"]["model_id"],
                "dataset_id": run_data["dataset"]["dataset_id"],
                "split": run_data["split"],
                "scope": "OVERALL",
                "gt_count": metrics.get("total_ground_truth"),
                "tp": metrics.get("total_tp"),
                "fp": metrics.get("false_positive_count"),
                "fn": metrics.get("false_negative_count"),
                "precision": metrics.get("precision"),
                "recall": metrics.get("recall"),
                "f1_score": metrics.get("f1_score"),
                "mean_iou": metrics.get("mean_iou"),
                "ap_at_0_5": metrics.get("mAP@0.5"),
                "ap_at_0_5_0_95": metrics.get("mAP@0.5:0.95"),
                "avg_ms_per_image": metrics.get("avg_inference_ms_per_image"),
                "throughput_fps": metrics.get("throughput_img_per_sec"),
            }
        )
        for cls_name, cstats in per_class.items():
            rows.append(
                {
                    "run_id": run_data["run_id"],
                    "model_id": run_data["model"]["model_id"],
                    "dataset_id": run_data["dataset"]["dataset_id"],
                    "split": run_data["split"],
                    "scope": cls_name,
                    "gt_count": cstats.get("ground_truth_count"),
                    "tp": cstats.get("tp"),
                    "fp": cstats.get("fp"),
                    "fn": cstats.get("fn"),
                    "precision": cstats.get("precision"),
                    "recall": cstats.get("recall"),
                    "f1_score": cstats.get("f1_score"),
                    "mean_iou": cstats.get("mean_iou"),
                    "ap_at_0_5": cstats.get("ap@0.5"),
                    "ap_at_0_5_0_95": cstats.get("ap@0.5:0.95"),
                    "avg_ms_per_image": metrics.get("avg_inference_ms_per_image"),
                    "throughput_fps": metrics.get("throughput_img_per_sec"),
                }
            )
    else:
        rows.append(
            {
                "run_id": run_data["run_id"],
                "model_id": run_data["model"]["model_id"],
                "dataset_id": run_data["dataset"]["dataset_id"],
                "split": run_data["split"],
                "scope": "UNAVAILABLE",
                "gt_count": "",
                "tp": "",
                "fp": "",
                "fn": "",
                "precision": "",
                "recall": "",
                "f1_score": "",
                "mean_iou": "",
                "ap_at_0_5": "",
                "ap_at_0_5_0_95": "",
                "avg_ms_per_image": "",
                "throughput_fps": "",
            }
        )

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_evaluation(
    dataset_dir: Path,
    evidence_dir: Path,
    detector: BaseHazardDetector,
    split: str = "test",
    iou_threshold: float = 0.5,
    conf_threshold: Optional[float] = None,
    collapse_cracks: bool = False,
    render_visualizations: bool = True,
    max_visualizations_per_category: int = 6,
) -> Dict[str, Any]:
    """Execute a reproducible evaluation run and persist all artifacts under evidence/runs/."""
    manifest = load_manifest(dataset_dir)
    validation = validate_manifest(manifest, dataset_dir)
    if not validation["valid"]:
        raise ValueError(f"Dataset validation failed: {validation['errors']}")

    meta = manifest["metadata"]
    stats = compute_dataset_stats(manifest)
    records = [r for r in manifest["images"] if r.get("split") == split]
    if not records:
        raise ValueError(f"No images found for split '{split}' in {dataset_dir}")

    classes = list(meta.get("classes", []))
    model_meta = detector.metadata()
    eff_conf = (
        model_meta.confidence_threshold if conf_threshold is None else float(conf_threshold)
    )

    run_id = _make_run_id(model_meta.model_id, meta["dataset_id"], split)
    run_dir = Path(evidence_dir) / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    vis_dir = run_dir / "visualizations"

    inference_out = detector.predict_dataset(
        records,
        dataset_dir,
        conf_threshold=eff_conf,
        collapse_cracks=collapse_cracks,
    )

    hw = collect_hardware_info()
    created_at = datetime.now(timezone.utc).isoformat()

    if not inference_out["available"]:
        run_data = {
            "run_id": run_id,
            "created_at": created_at,
            "status": "unavailable",
            "unavailable_reason": inference_out["error"],
            "setup_instructions": inference_out.get("setup_instructions"),
            "split": split,
            "iou_threshold": iou_threshold,
            "confidence_threshold": eff_conf,
            "collapse_cracks": collapse_cracks,
            "dataset": {
                "dataset_id": meta["dataset_id"],
                "name": meta["name"],
                "version": meta["version"],
                "license": meta["license"],
                "is_synthetic_sample": bool(meta.get("is_synthetic_sample", False)),
                "classes": classes,
                "image_count_in_split": len(records),
            },
            "model": inference_out["model"],
            "hardware": hw,
            "runtime": {
                "total_inference_ms": None,
                "avg_inference_ms_per_image": None,
                "throughput_img_per_sec": None,
            },
            "metrics": None,
            "condition_analysis": None,
            "failures": None,
            "visualizations": [],
            "output_locations": {
                "run_dir": str(run_dir),
                "run_json": str(run_dir / "run_result.json"),
                "metrics_csv": str(run_dir / "metrics_summary.csv"),
            },
        }
        (run_dir / "run_result.json").write_text(json.dumps(run_data, indent=2), encoding="utf-8")
        _write_metrics_csv(run_data, run_dir / "metrics_summary.csv")
        return run_data

    preds_by_img = inference_out["predictions_by_image"]
    metrics = evaluate_predictions(
        records,
        preds_by_img,
        classes=classes,
        iou_threshold=iou_threshold,
        conf_threshold=eff_conf,
        timing_ms=inference_out["total_inference_ms"],
    )
    # Strip heavy per_image_matches before writing summary JSON, keep separate predictions file
    per_image_matches = metrics.pop("per_image_matches")

    cond_analysis = evaluate_by_conditions(
        records,
        preds_by_img,
        classes=classes,
        iou_threshold=iou_threshold,
        conf_threshold=eff_conf,
    )
    failures = extract_failure_examples(
        records,
        preds_by_img,
        classes=classes,
        iou_threshold=iou_threshold,
        conf_threshold=eff_conf,
    )

    vis_entries: List[Dict[str, str]] = []
    if render_visualizations:
        rec_by_id = {r["image_id"]: r for r in records}
        rendered_ids = set()
        for cat in (
            "false_positives",
            "false_negatives",
            "incorrect_class_predictions",
            "low_confidence_predictions",
            "correct_detections",
        ):
            for ex in failures[cat][:max_visualizations_per_category]:
                img_id = ex["image_id"]
                if (cat, img_id) in rendered_ids:
                    continue
                rendered_ids.add((cat, img_id))
                rec = rec_by_id[img_id]
                out_file = vis_dir / f"{cat}__{img_id}.jpg"
                render_comparison_image(
                    dataset_dir / rec["rel_path"],
                    rec.get("annotations", []),
                    preds_by_img.get(img_id, []),
                    out_file,
                    title=f"{cat} | {model_meta.model_id} | {img_id}",
                )
                vis_entries.append(
                    {
                        "category": cat,
                        "image_id": img_id,
                        "file_name": out_file.name,
                        "rel_url": f"/api/eval/runs/{run_id}/visualizations/{out_file.name}",
                    }
                )

    failure_md = generate_failure_analysis_markdown(
        stats, inference_out["model"], metrics, cond_analysis, failures
    )
    failure_md_path = run_dir / "failure_analysis.md"
    failure_md_path.write_text(failure_md, encoding="utf-8")

    predictions_payload = {
        "run_id": run_id,
        "model_id": model_meta.model_id,
        "dataset_id": meta["dataset_id"],
        "split": split,
        "predictions_by_image": preds_by_img,
        "per_image_matches": per_image_matches,
    }
    preds_path = run_dir / "predictions.json"
    preds_path.write_text(json.dumps(predictions_payload, indent=2), encoding="utf-8")

    csv_path = run_dir / "metrics_summary.csv"
    run_json_path = run_dir / "run_result.json"

    run_data = {
        "run_id": run_id,
        "created_at": created_at,
        "status": "completed",
        "split": split,
        "iou_threshold": iou_threshold,
        "confidence_threshold": eff_conf,
        "collapse_cracks": collapse_cracks,
        "dataset": {
            "dataset_id": meta["dataset_id"],
            "name": meta["name"],
            "version": meta["version"],
            "license": meta["license"],
            "is_synthetic_sample": bool(meta.get("is_synthetic_sample", False)),
            "classes": classes,
            "image_count_in_split": len(records),
        },
        "model": inference_out["model"],
        "hardware": hw,
        "runtime": {
            "total_inference_ms": inference_out["total_inference_ms"],
            "avg_inference_ms_per_image": inference_out["avg_inference_ms"],
            "throughput_img_per_sec": inference_out["throughput_img_per_sec"],
        },
        "metrics": metrics,
        "condition_analysis": cond_analysis,
        "failures": failures,
        "visualizations": vis_entries,
        "output_locations": {
            "run_dir": str(run_dir),
            "run_json": str(run_json_path),
            "metrics_csv": str(csv_path),
            "predictions_json": str(preds_path),
            "failure_report_md": str(failure_md_path),
            "visualizations_dir": str(vis_dir),
        },
    }
    run_json_path.write_text(json.dumps(run_data, indent=2), encoding="utf-8")
    _write_metrics_csv(run_data, csv_path)
    return run_data


def list_runs(evidence_dir: Path) -> List[Dict[str, Any]]:
    runs_root = Path(evidence_dir) / "runs"
    if not runs_root.exists():
        return []
    out = []
    for p in sorted(runs_root.glob("*/run_result.json"), reverse=True):
        try:
            out.append(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            continue
    out.sort(key=lambda r: r.get("created_at", ""), reverse=True)
    return out


def load_run(evidence_dir: Path, run_id: str) -> Dict[str, Any]:
    p = Path(evidence_dir) / "runs" / run_id / "run_result.json"
    if not p.exists():
        raise FileNotFoundError(f"Run '{run_id}' not found")
    return json.loads(p.read_text(encoding="utf-8"))


def load_run_predictions(evidence_dir: Path, run_id: str) -> Dict[str, Any]:
    p = Path(evidence_dir) / "runs" / run_id / "predictions.json"
    if not p.exists():
        raise FileNotFoundError(f"Predictions for run '{run_id}' not found")
    return json.loads(p.read_text(encoding="utf-8"))


def compare_runs(
    evidence_dir: Path,
    run_ids: Optional[Sequence[str]] = None,
    dataset_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Compare evaluation runs fairly and identify the best available model."""
    all_runs = list_runs(evidence_dir)
    selected = (
        [r for r in all_runs if r["run_id"] in set(run_ids)]
        if run_ids
        else all_runs
    )

    rows = []
    completed_runs = []
    for r in selected:
        m = r.get("metrics") or {}
        rt = r.get("runtime") or {}
        row = {
            "run_id": r["run_id"],
            "created_at": r["created_at"],
            "status": r["status"],
            "unavailable_reason": r.get("unavailable_reason"),
            "dataset_id": r["dataset"]["dataset_id"],
            "dataset_version": r["dataset"]["version"],
            "is_synthetic_sample": r["dataset"]["is_synthetic_sample"],
            "split": r["split"],
            "model_id": r["model"]["model_id"],
            "model_name": r["model"]["name"],
            "model_type": r["model"]["model_type"],
            "is_trained_model": r["model"]["is_trained_model"],
            "iou_threshold": r["iou_threshold"],
            "confidence_threshold": r["confidence_threshold"],
            "precision": m.get("precision"),
            "recall": m.get("recall"),
            "f1_score": m.get("f1_score"),
            "mAP@0.5": m.get("mAP@0.5"),
            "mAP@0.5:0.95": m.get("mAP@0.5:0.95"),
            "false_positive_count": m.get("false_positive_count"),
            "false_negative_count": m.get("false_negative_count"),
            "avg_inference_ms_per_image": rt.get("avg_inference_ms_per_image"),
            "throughput_img_per_sec": rt.get("throughput_img_per_sec"),
        }
        rows.append(row)
        if r["status"] == "completed" and m:
            completed_runs.append(r)

    best_model = None
    if completed_runs:
        best = max(
            completed_runs,
            key=lambda r: (
                r["metrics"].get("mAP@0.5") or -1.0,
                r["metrics"].get("f1_score") or -1.0,
            ),
        )
        best_model = {
            "run_id": best["run_id"],
            "model_id": best["model"]["model_id"],
            "model_name": best["model"]["name"],
            "is_trained_model": best["model"]["is_trained_model"],
            "mAP@0.5": best["metrics"].get("mAP@0.5"),
            "f1_score": best["metrics"].get("f1_score"),
            "note": (
                "Selected strictly from completed evaluation runs on the same test set. "
                + (
                    "Note: this evaluation used the synthetic sample fixture."
                    if best["dataset"]["is_synthetic_sample"]
                    else ""
                )
            ).strip(),
        }

    # Compute model disagreement examples if >= 2 completed runs on same dataset & split
    disagreements: List[Dict[str, Any]] = []
    if len(completed_runs) >= 2 and dataset_dir is not None:
        r0, r1 = completed_runs[0], completed_runs[1]
        if (
            r0["dataset"]["dataset_id"] == r1["dataset"]["dataset_id"]
            and r0["split"] == r1["split"]
        ):
            try:
                manifest = load_manifest(dataset_dir)
                recs = [im for im in manifest["images"] if im.get("split") == r0["split"]]
                p0 = load_run_predictions(evidence_dir, r0["run_id"])["predictions_by_image"]
                p1 = load_run_predictions(evidence_dir, r1["run_id"])["predictions_by_image"]
                ex = extract_failure_examples(
                    recs,
                    p0,
                    classes=r0["dataset"]["classes"],
                    iou_threshold=r0["iou_threshold"],
                    conf_threshold=r0["confidence_threshold"],
                    other_model_predictions=p1,
                )
                disagreements = ex["model_disagreements"]
            except Exception:
                disagreements = []

    return {
        "total_runs": len(rows),
        "completed_runs": len(completed_runs),
        "best_model": best_model,
        "runs": rows,
        "disagreements": disagreements,
    }


def compare_models_on_dataset(
    dataset_dir: Path,
    evidence_dir: Path,
    model_specs: Sequence[Dict[str, Any]],
    split: str = "test",
    iou_threshold: float = 0.5,
    collapse_cracks: bool = False,
) -> Dict[str, Any]:
    """Run multiple models on the exact same split and save a comparison report."""
    created_runs = []
    for spec in model_specs:
        det = get_detector(spec["model_id"], **spec.get("kwargs", {}))
        run = run_evaluation(
            dataset_dir=dataset_dir,
            evidence_dir=evidence_dir,
            detector=det,
            split=split,
            iou_threshold=iou_threshold,
            conf_threshold=spec.get("confidence_threshold"),
            collapse_cracks=collapse_cracks,
        )
        created_runs.append(run)

    comparison = compare_runs(
        evidence_dir,
        run_ids=[r["run_id"] for r in created_runs],
        dataset_dir=dataset_dir,
    )
    cmp_dir = Path(evidence_dir) / "comparisons"
    cmp_dir.mkdir(parents=True, exist_ok=True)
    cmp_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:6]
    cmp_json = cmp_dir / f"comparison_{cmp_id}.json"
    cmp_json.write_text(json.dumps(comparison, indent=2), encoding="utf-8")

    cmp_csv = cmp_dir / f"comparison_{cmp_id}.csv"
    if comparison["runs"]:
        with cmp_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(comparison["runs"][0].keys()))
            writer.writeheader()
            writer.writerows(comparison["runs"])

    comparison["comparison_id"] = cmp_id
    comparison["comparison_json"] = str(cmp_json)
    comparison["comparison_csv"] = str(cmp_csv)
    return comparison


def build_research_markdown_report(
    run_data: Dict[str, Any],
    dataset_stats: Dict[str, Any],
    comparison: Optional[Dict[str, Any]] = None,
) -> str:
    """Export a research-style Markdown evaluation report for a run or comparison."""
    m = run_data.get("metrics") or {}
    rt = run_data.get("runtime") or {}
    mod = run_data["model"]
    ds = run_data["dataset"]
    hw = run_data["hardware"]

    lines = [
        "# SafeRoute Track 2 Visual AI Evaluation Report",
        "",
        "## 1. Experiment Metadata",
        f"- **Run ID**: `{run_data['run_id']}`",
        f"- **Timestamp (UTC)**: `{run_data['created_at']}`",
        f"- **Status**: `{run_data['status']}`",
        f"- **Dataset**: `{ds['name']}` (`{ds['dataset_id']}`, v`{ds['version']}`, license: `{ds['license']}`)",
        f"- **Synthetic Sample Fixture**: `{ds['is_synthetic_sample']}`",
        f"- **Split Evaluated**: `{run_data['split']}` ({ds['image_count_in_split']} images)",
        f"- **Model**: `{mod['name']}` (`{mod['model_id']}`, type=`{mod['model_type']}`, trained=`{mod['is_trained_model']}`)",
        f"- **Weights Path**: `{mod.get('weights_path') or 'N/A (classical CV)'}`",
        f"- **Weights SHA-256**: `{mod.get('weights_checksum_sha256') or 'N/A'}`",
        f"- **Thresholds**: IoU >= `{run_data['iou_threshold']}`, Confidence >= `{run_data['confidence_threshold']}`",
        f"- **Hardware**: `{hw['os']}` | CPUs: `{hw['cpu_count']}` | CUDA: `{hw['cuda_available']}`",
        "",
        "## 2. Dataset Summary",
        f"- **Total Images**: {dataset_stats['total_images']} (train={dataset_stats['split_sizes']['train']}, val={dataset_stats['split_sizes']['val']}, test={dataset_stats['split_sizes']['test']})",
        f"- **Total Ground-Truth Boxes**: {dataset_stats['total_annotations']}",
        f"- **Annotations per Class**: `{json.dumps(dataset_stats['annotations_per_class'])}`",
        "",
    ]

    if run_data["status"] != "completed":
        lines.extend(
            [
                "## 3. Evaluation Outcome",
                f"- **Unavailable Reason**: {run_data.get('unavailable_reason')}",
                f"- **Setup Path**: {mod.get('setup_instructions')}",
            ]
        )
        return "\n".join(lines) + "\n"

    lines.extend(
        [
            "## 3. Overall Detection Metrics",
            f"- **Precision**: {m.get('precision')}",
            f"- **Recall**: {m.get('recall')}",
            f"- **F1-score**: {m.get('f1_score')}",
            f"- **mAP@0.5**: {m.get('mAP@0.5')}",
            f"- **mAP@0.5:0.95**: {m.get('mAP@0.5:0.95')}",
            f"- **Mean Matched IoU**: {m.get('mean_iou')}",
            f"- **False Positives / False Negatives**: {m.get('false_positive_count')} / {m.get('false_negative_count')}",
            f"- **Inference Latency / Throughput**: {rt.get('avg_inference_ms_per_image')} ms/img ({rt.get('throughput_img_per_sec')} img/s)",
            "",
            f"> Matching rule: {m.get('matching_protocol')}",
            "",
            "## 4. Per-Class Results",
            "| Class | GT | TP | FP | FN | Precision | Recall | F1 | AP@0.5 | AP@0.5:0.95 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for cls_name, cs in m.get("per_class", {}).items():
        lines.append(
            f"| `{cls_name}` | {cs['ground_truth_count']} | {cs['tp']} | {cs['fp']} | {cs['fn']} | "
            f"{cs['precision']} | {cs['recall']} | {cs['f1_score']} | {cs['ap@0.5']} | {cs['ap@0.5:0.95']} |"
        )

    if comparison and comparison.get("runs"):
        lines.extend(
            [
                "",
                "## 5. Model Comparison",
                "| Model | Type | Status | Precision | Recall | F1 | mAP@0.5 | ms/img |",
                "|---|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for cr in comparison["runs"]:
            lines.append(
                f"| `{cr['model_id']}` | `{cr['model_type']}` | `{cr['status']}` | "
                f"{cr['precision']} | {cr['recall']} | {cr['f1_score']} | {cr['mAP@0.5']} | {cr['avg_inference_ms_per_image']} |"
            )

    return "\n".join(lines) + "\n"
