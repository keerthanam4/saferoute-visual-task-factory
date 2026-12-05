"""Object-detection evaluation metrics with strict 1-to-1 IoU matching."""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


IOU_THRESHOLDS_COCO = [round(0.5 + 0.05 * i, 2) for i in range(10)]


def compute_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Intersection over Union for two [x1, y1, x2, y2] boxes."""
    ax1, ay1, ax2, ay2 = [float(v) for v in box_a]
    bx1, by1, bx2, by2 = [float(v) for v in box_b]
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def compute_ap(recalls: Sequence[float], precisions: Sequence[float]) -> float:
    """All-point interpolated Average Precision (COCO/VOC-2010+ style)."""
    if len(recalls) == 0 or len(precisions) == 0:
        return 0.0
    mrec = np.concatenate(([0.0], np.asarray(recalls, dtype=float), [1.0]))
    mpre = np.concatenate(([0.0], np.asarray(precisions, dtype=float), [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
    return round(ap, 4)


def match_image_predictions(
    preds: Sequence[Dict[str, Any]],
    gts: Sequence[Dict[str, Any]],
    iou_threshold: float = 0.5,
    conf_threshold: float = 0.0,
) -> Dict[str, Any]:
    """Match predictions to ground-truth boxes in one image using greedy 1-to-1 IoU.

    Rules:
    - Predictions below `conf_threshold` are excluded.
    - Remaining predictions are sorted by descending confidence.
    - Same-class matching runs first: each prediction matches at most one unmatched GT
      of the same class with maximum IoU >= `iou_threshold`. One GT cannot be matched twice.
    - Unmatched predictions are checked against remaining unmatched GTs of other classes
      to identify class-confusion pairs (`wrong_class`) vs. `duplicate_same_class` vs.
      `background_fp`.
    """
    filtered = [p for p in preds if float(p.get("confidence", 0.0)) >= conf_threshold]
    sorted_preds = sorted(filtered, key=lambda p: float(p.get("confidence", 0.0)), reverse=True)

    gt_matched = [False] * len(gts)
    pred_matched = [False] * len(sorted_preds)
    matched_pairs: List[Dict[str, Any]] = []
    wrong_class_pairs: List[Dict[str, Any]] = []
    false_positives: List[Dict[str, Any]] = []

    # Pass 1: strict same-class 1-to-1 greedy matching
    for pi, pred in enumerate(sorted_preds):
        p_cls = pred["class_name"]
        best_iou = 0.0
        best_gi = -1
        for gi, gt in enumerate(gts):
            if gt_matched[gi] or gt["class_name"] != p_cls:
                continue
            iou = compute_iou(pred["bbox_xyxy"], gt["bbox_xyxy"])
            if iou >= iou_threshold and iou > best_iou:
                best_iou = iou
                best_gi = gi
        if best_gi >= 0:
            gt_matched[best_gi] = True
            pred_matched[pi] = True
            matched_pairs.append(
                {
                    "pred": pred,
                    "gt": gts[best_gi],
                    "gt_index": best_gi,
                    "iou": round(best_iou, 4),
                    "class_name": p_cls,
                }
            )

    # Pass 2: classify unmatched predictions as wrong_class, duplicate, or background_fp
    for pi, pred in enumerate(sorted_preds):
        if pred_matched[pi]:
            continue
        best_other_iou = 0.0
        best_other_gi = -1
        best_any_same_iou = 0.0
        for gi, gt in enumerate(gts):
            iou = compute_iou(pred["bbox_xyxy"], gt["bbox_xyxy"])
            if gt["class_name"] == pred["class_name"]:
                best_any_same_iou = max(best_any_same_iou, iou)
            elif not gt_matched[gi] and iou >= iou_threshold and iou > best_other_iou:
                best_other_iou = iou
                best_other_gi = gi

        if best_other_gi >= 0:
            gt_matched[best_other_gi] = True
            fp_reason = "wrong_class"
            wrong_class_pairs.append(
                {
                    "pred": pred,
                    "gt": gts[best_other_gi],
                    "gt_index": best_other_gi,
                    "iou": round(best_other_iou, 4),
                }
            )
        elif best_any_same_iou >= iou_threshold:
            fp_reason = "duplicate_detection"
        else:
            fp_reason = "background_fp"

        false_positives.append(
            {
                "pred": pred,
                "reason": fp_reason,
                "max_same_class_iou": round(best_any_same_iou, 4),
                "other_class_iou": round(best_other_iou, 4),
            }
        )

    false_negatives = [
        {"gt": gts[gi], "gt_index": gi}
        for gi, m in enumerate(gt_matched)
        if not m
    ]

    return {
        "matched_pairs": matched_pairs,
        "wrong_class_pairs": wrong_class_pairs,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
    }


def _class_ap_at_iou(
    records: Sequence[Dict[str, Any]],
    predictions_by_image: Dict[str, List[Dict[str, Any]]],
    cls_name: str,
    iou_threshold: float,
    conf_threshold: float,
) -> Optional[float]:
    total_gt = 0
    gt_by_img: Dict[str, List[Dict[str, Any]]] = {}
    det_rows: List[Tuple[float, str, List[float]]] = []

    for rec in records:
        img_id = rec["image_id"]
        gts = [a for a in rec.get("annotations", []) if a["class_name"] == cls_name]
        gt_by_img[img_id] = gts
        total_gt += len(gts)
        for p in predictions_by_image.get(img_id, []):
            if p["class_name"] == cls_name and float(p.get("confidence", 0.0)) >= conf_threshold:
                det_rows.append((float(p["confidence"]), img_id, p["bbox_xyxy"]))

    if total_gt == 0:
        return None
    if not det_rows:
        return 0.0

    det_rows.sort(key=lambda x: x[0], reverse=True)
    used = {img_id: [False] * len(gts) for img_id, gts in gt_by_img.items()}

    tp = np.zeros(len(det_rows), dtype=float)
    fp = np.zeros(len(det_rows), dtype=float)
    for i, (_conf, img_id, pbox) in enumerate(det_rows):
        gts = gt_by_img.get(img_id, [])
        best_iou = 0.0
        best_gi = -1
        for gi, gt in enumerate(gts):
            if used[img_id][gi]:
                continue
            iou = compute_iou(pbox, gt["bbox_xyxy"])
            if iou >= iou_threshold and iou > best_iou:
                best_iou = iou
                best_gi = gi
        if best_gi >= 0:
            used[img_id][best_gi] = True
            tp[i] = 1.0
        else:
            fp[i] = 1.0

    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)
    recalls = tp_cum / total_gt
    precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)
    return compute_ap(recalls, precisions)


def evaluate_predictions(
    records: Sequence[Dict[str, Any]],
    predictions_by_image: Dict[str, List[Dict[str, Any]]],
    classes: Sequence[str],
    iou_threshold: float = 0.5,
    conf_threshold: float = 0.25,
    timing_ms: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute full object-detection metrics, per-class AP, mAP, and confusion matrix."""
    cls_list = list(classes)
    per_class_counts = {
        c: {"gt": 0, "tp": 0, "fp": 0, "fn": 0, "ious": []} for c in cls_list
    }
    row_labels = cls_list + ["background"]
    col_labels = cls_list + ["missed_fn"]
    cm = {r: {c: 0 for c in col_labels} for r in row_labels}

    per_image_matches: Dict[str, Dict[str, Any]] = {}
    all_matched_ious: List[float] = []

    for rec in records:
        img_id = rec["image_id"]
        gts = [a for a in rec.get("annotations", []) if a["class_name"] in per_class_counts]
        preds = [
            p for p in predictions_by_image.get(img_id, [])
            if p["class_name"] in per_class_counts
        ]
        for gt in gts:
            per_class_counts[gt["class_name"]]["gt"] += 1

        m = match_image_predictions(
            preds, gts, iou_threshold=iou_threshold, conf_threshold=conf_threshold
        )
        per_image_matches[img_id] = m

        for mp in m["matched_pairs"]:
            c = mp["class_name"]
            per_class_counts[c]["tp"] += 1
            per_class_counts[c]["ious"].append(mp["iou"])
            all_matched_ious.append(mp["iou"])
            cm[c][c] += 1

        for wp in m["wrong_class_pairs"]:
            gt_c = wp["gt"]["class_name"]
            pr_c = wp["pred"]["class_name"]
            cm[gt_c][pr_c] += 1

        for fp_item in m["false_positives"]:
            pr_c = fp_item["pred"]["class_name"]
            per_class_counts[pr_c]["fp"] += 1
            if fp_item["reason"] != "wrong_class":
                cm["background"][pr_c] += 1

        for fn_item in m["false_negatives"]:
            gt_c = fn_item["gt"]["class_name"]
            per_class_counts[gt_c]["fn"] += 1
            cm[gt_c]["missed_fn"] += 1

    per_class_metrics: Dict[str, Dict[str, Any]] = {}
    ap50_values: List[float] = []
    ap5095_values: List[float] = []
    ap_at_iou_values: List[float] = []

    for c in cls_list:
        cnt = per_class_counts[c]
        tp, fp, fn = cnt["tp"], cnt["fp"], cnt["fn"]
        prec = (tp / (tp + fp)) if (tp + fp) > 0 else (0.0 if cnt["gt"] > 0 else None)
        rec = (tp / (tp + fn)) if (tp + fn) > 0 else None
        if prec is not None and rec is not None:
            f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        else:
            f1 = None

        ap_thr = _class_ap_at_iou(records, predictions_by_image, c, iou_threshold, conf_threshold)
        ap50 = _class_ap_at_iou(records, predictions_by_image, c, 0.5, conf_threshold)
        coco_aps = [
            _class_ap_at_iou(records, predictions_by_image, c, t, conf_threshold)
            for t in IOU_THRESHOLDS_COCO
        ]
        valid_coco = [v for v in coco_aps if v is not None]
        ap5095 = round(float(np.mean(valid_coco)), 4) if valid_coco else None

        if ap_thr is not None:
            ap_at_iou_values.append(ap_thr)
        if ap50 is not None:
            ap50_values.append(ap50)
        if ap5095 is not None:
            ap5095_values.append(ap5095)

        per_class_metrics[c] = {
            "ground_truth_count": cnt["gt"],
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(prec, 4) if prec is not None else None,
            "recall": round(rec, 4) if rec is not None else None,
            "f1_score": round(f1, 4) if f1 is not None else None,
            "mean_iou": round(float(np.mean(cnt["ious"])), 4) if cnt["ious"] else None,
            f"ap@{iou_threshold}": ap_thr,
            "ap@0.5": ap50,
            "ap@0.5:0.95": ap5095,
        }

    total_tp = sum(c["tp"] for c in per_class_counts.values())
    total_fp = sum(c["fp"] for c in per_class_counts.values())
    total_fn = sum(c["fn"] for c in per_class_counts.values())
    total_gt = sum(c["gt"] for c in per_class_counts.values())

    overall_prec = (total_tp / (total_tp + total_fp)) if (total_tp + total_fp) > 0 else 0.0
    overall_rec = (total_tp / (total_tp + total_fn)) if (total_tp + total_fn) > 0 else None
    overall_f1 = (
        (2 * overall_prec * overall_rec / (overall_prec + overall_rec))
        if (overall_rec is not None and (overall_prec + overall_rec) > 0)
        else (0.0 if overall_rec is not None else None)
    )

    n_imgs = len(records)
    avg_ms = (timing_ms / n_imgs) if (timing_ms is not None and n_imgs > 0) else None
    throughput = (1000.0 / avg_ms) if (avg_ms is not None and avg_ms > 0) else None

    return {
        "iou_threshold": iou_threshold,
        "confidence_threshold": conf_threshold,
        "image_count": n_imgs,
        "total_ground_truth": total_gt,
        "total_tp": total_tp,
        "false_positive_count": total_fp,
        "false_negative_count": total_fn,
        "precision": round(overall_prec, 4),
        "recall": round(overall_rec, 4) if overall_rec is not None else None,
        "f1_score": round(overall_f1, 4) if overall_f1 is not None else None,
        "mean_iou": round(float(np.mean(all_matched_ious)), 4) if all_matched_ious else None,
        f"mAP@{iou_threshold}": round(float(np.mean(ap_at_iou_values)), 4) if ap_at_iou_values else None,
        "mAP@0.5": round(float(np.mean(ap50_values)), 4) if ap50_values else None,
        "mAP@0.5:0.95": round(float(np.mean(ap5095_values)), 4) if ap5095_values else None,
        "avg_inference_ms_per_image": round(avg_ms, 3) if avg_ms is not None else None,
        "throughput_img_per_sec": round(throughput, 2) if throughput is not None else None,
        "per_class": per_class_metrics,
        "confusion_matrix": {
            "row_labels": row_labels,
            "col_labels": col_labels,
            "matrix": cm,
        },
        "matching_protocol": (
            f"Greedy 1-to-1 class-aware IoU matching at IoU >= {iou_threshold} and confidence >= {conf_threshold}. "
            "Predictions are sorted by descending confidence; each ground-truth box can match at most one "
            "prediction so duplicate detections on the same object count as false positives."
        ),
        "per_image_matches": per_image_matches,
    }
