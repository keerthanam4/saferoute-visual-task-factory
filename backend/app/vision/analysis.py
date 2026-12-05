"""Robustness stratification, failure mining, and visual comparison rendering."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import cv2
import numpy as np

from .metrics import compute_iou, evaluate_predictions, match_image_predictions


def evaluate_by_conditions(
    records: Sequence[Dict[str, Any]],
    predictions_by_image: Dict[str, List[Dict[str, Any]]],
    classes: Sequence[str],
    iou_threshold: float = 0.5,
    conf_threshold: float = 0.25,
    min_examples: int = 1,
) -> Dict[str, Any]:
    """Stratify detection metrics across image conditions and hazard size buckets.

    Conditions without ground-truth/metadata labels (e.g., occlusion, viewpoint when
    not annotated) are explicitly reported as incomplete/unavailable rather than invented.
    """
    dimensions = {
        "lighting": ("conditions", "lighting"),
        "blur": ("conditions", "blur_level"),
        "contrast": ("conditions", "contrast_level"),
        "resolution": ("conditions", "resolution_bucket"),
        "occlusion": ("conditions", "occlusion"),
        "viewpoint": ("conditions", "viewpoint"),
    }

    stratified: Dict[str, Any] = {}
    incomplete_analyses: List[Dict[str, str]] = []

    for dim_name, (parent_key, sub_key) in dimensions.items():
        buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for rec in records:
            val = rec.get(parent_key, {}).get(sub_key, "unavailable")
            buckets[str(val)].append(rec)

        real_buckets = {k: v for k, v in buckets.items() if k != "unavailable"}
        if not real_buckets:
            incomplete_analyses.append(
                {
                    "condition": dim_name,
                    "status": "incomplete",
                    "reason": (
                        f"No '{dim_name}' labels exist in the dataset metadata or annotations. "
                        f"Documented method: annotate '{dim_name}' per image or object in "
                        "dataset_manifest.json (or Pascal VOC <occluded> tags) before re-running."
                    ),
                }
            )
            stratified[dim_name] = {"status": "unavailable", "buckets": {}}
            continue

        dim_out: Dict[str, Any] = {}
        for bname, subset in sorted(real_buckets.items()):
            if len(subset) < min_examples:
                dim_out[bname] = {
                    "status": "insufficient_examples",
                    "image_count": len(subset),
                }
                continue
            m = evaluate_predictions(
                subset,
                predictions_by_image,
                classes=classes,
                iou_threshold=iou_threshold,
                conf_threshold=conf_threshold,
            )
            dim_out[bname] = {
                "status": "evaluated",
                "image_count": len(subset),
                "ground_truth_count": m["total_ground_truth"],
                "tp": m["total_tp"],
                "fp": m["false_positive_count"],
                "fn": m["false_negative_count"],
                "precision": m["precision"],
                "recall": m["recall"],
                "f1_score": m["f1_score"],
                "mAP@0.5": m["mAP@0.5"],
            }
        stratified[dim_name] = {"status": "evaluated", "buckets": dim_out}

    # Hazard size analysis (GT box size buckets: small, medium, large)
    size_stats: Dict[str, Dict[str, int]] = {
        "small": {"gt": 0, "detected_tp": 0, "missed_fn": 0},
        "medium": {"gt": 0, "detected_tp": 0, "missed_fn": 0},
        "large": {"gt": 0, "detected_tp": 0, "missed_fn": 0},
    }
    for rec in records:
        gts = [a for a in rec.get("annotations", []) if a["class_name"] in set(classes)]
        preds = [p for p in predictions_by_image.get(rec["image_id"], []) if p["class_name"] in set(classes)]
        match = match_image_predictions(
            preds, gts, iou_threshold=iou_threshold, conf_threshold=conf_threshold
        )
        matched_gt_indices = {mp["gt_index"] for mp in match["matched_pairs"]}
        for gi, gt in enumerate(gts):
            sb = gt.get("size_bucket", "medium")
            if sb not in size_stats:
                size_stats[sb] = {"gt": 0, "detected_tp": 0, "missed_fn": 0}
            size_stats[sb]["gt"] += 1
            if gi in matched_gt_indices:
                size_stats[sb]["detected_tp"] += 1
            else:
                size_stats[sb]["missed_fn"] += 1

    size_out = {}
    for sb, st in size_stats.items():
        rec_rate = round(st["detected_tp"] / st["gt"], 4) if st["gt"] > 0 else None
        size_out[sb] = {**st, "recall": rec_rate}
    stratified["hazard_size"] = {"status": "evaluated", "buckets": size_out}

    return {
        "stratified_metrics": stratified,
        "incomplete_analyses": incomplete_analyses,
    }


def extract_failure_examples(
    records: Sequence[Dict[str, Any]],
    predictions_by_image: Dict[str, List[Dict[str, Any]]],
    classes: Sequence[str],
    iou_threshold: float = 0.5,
    conf_threshold: float = 0.25,
    low_conf_threshold: float = 0.6,
    other_model_predictions: Optional[Dict[str, List[Dict[str, Any]]]] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """Categorize examples into TP, FP, FN, wrong_class, low_confidence, and disagreements."""
    categories: Dict[str, List[Dict[str, Any]]] = {
        "correct_detections": [],
        "false_positives": [],
        "false_negatives": [],
        "incorrect_class_predictions": [],
        "low_confidence_predictions": [],
        "model_disagreements": [],
    }
    cls_set = set(classes)

    for rec in records:
        img_id = rec["image_id"]
        gts = [a for a in rec.get("annotations", []) if a["class_name"] in cls_set]
        preds = [
            p for p in predictions_by_image.get(img_id, [])
            if p["class_name"] in cls_set
        ]
        m = match_image_predictions(
            preds, gts, iou_threshold=iou_threshold, conf_threshold=conf_threshold
        )

        if m["matched_pairs"] and not m["false_positives"] and not m["false_negatives"]:
            categories["correct_detections"].append(
                {
                    "image_id": img_id,
                    "rel_path": rec["rel_path"],
                    "conditions": rec.get("conditions", {}),
                    "matched_count": len(m["matched_pairs"]),
                    "best_iou": max(p["iou"] for p in m["matched_pairs"]),
                }
            )
        if m["false_positives"]:
            categories["false_positives"].append(
                {
                    "image_id": img_id,
                    "rel_path": rec["rel_path"],
                    "conditions": rec.get("conditions", {}),
                    "count": len(m["false_positives"]),
                    "items": m["false_positives"],
                }
            )
        if m["false_negatives"]:
            categories["false_negatives"].append(
                {
                    "image_id": img_id,
                    "rel_path": rec["rel_path"],
                    "conditions": rec.get("conditions", {}),
                    "count": len(m["false_negatives"]),
                    "items": m["false_negatives"],
                }
            )
        if m["wrong_class_pairs"]:
            categories["incorrect_class_predictions"].append(
                {
                    "image_id": img_id,
                    "rel_path": rec["rel_path"],
                    "conditions": rec.get("conditions", {}),
                    "items": m["wrong_class_pairs"],
                }
            )
        low_preds = [
            p for p in preds
            if conf_threshold <= float(p.get("confidence", 0.0)) < low_conf_threshold
        ]
        if low_preds:
            categories["low_confidence_predictions"].append(
                {
                    "image_id": img_id,
                    "rel_path": rec["rel_path"],
                    "conditions": rec.get("conditions", {}),
                    "items": low_preds,
                }
            )

        if other_model_predictions is not None:
            other_preds = [
                p for p in other_model_predictions.get(img_id, [])
                if p["class_name"] in cls_set and float(p.get("confidence", 0.0)) >= conf_threshold
            ]
            cur_valid = [p for p in preds if float(p.get("confidence", 0.0)) >= conf_threshold]
            cur_classes = sorted({p["class_name"] for p in cur_valid})
            oth_classes = sorted({p["class_name"] for p in other_preds})
            if cur_classes != oth_classes or len(cur_valid) != len(other_preds):
                categories["model_disagreements"].append(
                    {
                        "image_id": img_id,
                        "rel_path": rec["rel_path"],
                        "primary_classes": cur_classes,
                        "other_classes": oth_classes,
                        "primary_count": len(cur_valid),
                        "other_count": len(other_preds),
                    }
                )

    return categories


def render_comparison_image(
    image_path: Path,
    gts: Sequence[Dict[str, Any]],
    preds: Sequence[Dict[str, Any]],
    out_path: Path,
    title: str = "",
) -> Path:
    """Save a visual comparison image distinguishing GT boxes (green) and predictions (orange/red)."""
    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"Could not load image {image_path}")
    canvas = img.copy()

    # Draw ground truth in green
    for gt in gts:
        x1, y1, x2, y2 = [int(round(v)) for v in gt["bbox_xyxy"]]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (34, 197, 94), 2)
        lbl = f"GT: {gt['class_name']}"
        cv2.putText(
            canvas, lbl, (x1, max(16, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (34, 197, 94), 2
        )

    # Draw predictions in orange-red, annotating max IoU with any GT
    for pr in preds:
        x1, y1, x2, y2 = [int(round(v)) for v in pr["bbox_xyxy"]]
        best_iou = max(
            (compute_iou(pr["bbox_xyxy"], g["bbox_xyxy"]) for g in gts if g["class_name"] == pr["class_name"]),
            default=0.0,
        )
        color = (249, 115, 22) if best_iou >= 0.5 else (239, 68, 68)  # BGR: wait opencv is BGR!
        bgr = (22, 115, 249) if best_iou >= 0.5 else (68, 68, 239)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), bgr, 2)
        lbl = f"Pred: {pr['class_name']} {pr['confidence']:.2f} IoU={best_iou:.2f}"
        cv2.putText(
            canvas, lbl, (x1, min(canvas.shape[0] - 8, y2 + 16)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, bgr, 2
        )

    # Legend bar at top
    header_h = 28
    banner = np.zeros((header_h, canvas.shape[1], 3), dtype=np.uint8)
    banner[:] = (20, 24, 31)
    legend = f"{title} | Green=Ground Truth | Orange=Matched Pred | Red=FP/Low-IoU"
    cv2.putText(banner, legend[:95], (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 240, 240), 1)
    combined = np.vstack([banner, canvas])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), combined)
    return out_path


def generate_failure_analysis_markdown(
    dataset_stats: Dict[str, Any],
    model_meta: Dict[str, Any],
    eval_result: Dict[str, Any],
    condition_analysis: Dict[str, Any],
    failures: Dict[str, List[Dict[str, Any]]],
) -> str:
    """Create a grounded Markdown failure-analysis report from actual evaluation outputs."""
    lines = [
        f"# Failure & Robustness Analysis — {model_meta['name']}",
        "",
        f"- **Dataset**: `{dataset_stats.get('name')}` (`{dataset_stats.get('dataset_id')}`, v`{dataset_stats.get('version')}`)",
        f"- **Synthetic/Sample Fixture**: `{dataset_stats.get('is_synthetic_sample')}`",
        f"- **Model Type**: `{model_meta['model_type']}` (trained=`{model_meta['is_trained_model']}`)",
        f"- **Thresholds**: IoU >= `{eval_result['iou_threshold']}`, Confidence >= `{eval_result['confidence_threshold']}`",
        "",
        "## 1. Error Summary",
        f"- **True Positives**: {eval_result['total_tp']}",
        f"- **False Positives**: {eval_result['false_positive_count']}",
        f"- **False Negatives (Missed)**: {eval_result['false_negative_count']}",
        f"- **Incorrect Class Predictions**: {len(failures['incorrect_class_predictions'])} image(s)",
        f"- **Low-Confidence Predictions (< 0.60)**: {len(failures['low_confidence_predictions'])} image(s)",
        "",
        "## 2. Performance by Image Condition",
    ]

    strat = condition_analysis.get("stratified_metrics", {})
    for cond_name, info in strat.items():
        lines.append(f"### {cond_name.replace('_', ' ').title()}")
        if info.get("status") != "evaluated":
            lines.append("- Status: **unavailable** (no ground-truth condition labels in dataset).")
            continue
        for bucket, bstats in info.get("buckets", {}).items():
            if bstats.get("status") != "evaluated" and "recall" not in bstats:
                lines.append(f"- `{bucket}`: {bstats.get('status')} (n={bstats.get('image_count', 0)})")
            else:
                lines.append(
                    f"- `{bucket}`: GT={bstats.get('ground_truth_count', bstats.get('gt', 0))}, "
                    f"TP={bstats.get('tp', bstats.get('detected_tp', 0))}, "
                    f"FN={bstats.get('fn', bstats.get('missed_fn', 0))}, "
                    f"Recall={bstats.get('recall')}, Precision={bstats.get('precision', 'n/a')}"
                )
        lines.append("")

    if condition_analysis.get("incomplete_analyses"):
        lines.append("## 3. Incomplete Condition Analyses")
        for inc in condition_analysis["incomplete_analyses"]:
            lines.append(f"- **{inc['condition']}**: {inc['reason']}")
        lines.append("")

    lines.extend(
        [
            "## 4. Root-Cause Explanations",
            "- **Dataset & sample limitations**: Synthetic fixtures lack real asphalt weathering, tire marks, water puddles, and pedestrian occlusion; real-world road-damage benchmarks (e.g., RDD2022) often exhibit country-specific camera mounts and class imbalance (cracks vastly outnumbering potholes).",
            "- **Lighting & shadows**: Low-light frames compress dynamic range, hiding crack edges, while sharp shadows create dark high-contrast regions that classical dark-blob heuristics misclassify as potholes.",
            "- **Background similarity & geometry**: Heuristic crack detection relies on global Canny/Hough line density and outputs a whole-lower-frame box `[0, 0.3h, w, h]`, yielding low IoU against localized ground-truth crack boxes.",
            "- **Occlusion & viewpoint**: Vehicle shadows, pedestrians, and oblique dashcam viewpoints distort hazard aspect ratios; datasets without explicit occlusion/viewpoint tags cannot quantify this slice without additional annotation.",
            "",
            "## 5. Model-Specific Limitations",
        ]
    )
    for lim in model_meta.get("limitations", []):
        lines.append(f"- {lim}")
    return "\n".join(lines) + "\n"
