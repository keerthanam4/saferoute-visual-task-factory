"""Street-image hazard detection.

Two back-ends:

1. YOLO (ultralytics) when ``YOLO_WEIGHTS`` points to a model trained on the classes in
   ``config.HAZARD_TYPES`` (or any model whose class names contain those words).
2. A classical OpenCV heuristic used as an offline fallback so the app runs with no model
   download. It is a *demo-grade* detector (dark compact blobs -> pothole, dense line/edge
   texture -> broken footpath). Low-confidence results are flagged ``needs_review`` and the
   user can always set the hazard type manually.
"""
from __future__ import annotations

import io
from dataclasses import dataclass, asdict
from typing import List, Optional

import cv2
import numpy as np
from PIL import Image

from . import config

_yolo_model = None
_yolo_tried = False


@dataclass
class Detection:
    label: str
    confidence: float
    area_ratio: float  # fraction of the image covered by the bounding box
    bbox: List[int]  # x1, y1, x2, y2
    severity: int


def severity_from_area(area_ratio: float) -> int:
    if area_ratio < 0.05:
        return 1
    if area_ratio < 0.15:
        return 2
    return 3


def _load_yolo():
    global _yolo_model, _yolo_tried
    if _yolo_tried:
        return _yolo_model
    _yolo_tried = True
    if not config.YOLO_WEIGHTS:
        return None
    try:
        from ultralytics import YOLO  # optional dependency

        _yolo_model = YOLO(config.YOLO_WEIGHTS)
    except Exception as exc:  # pragma: no cover - depends on optional install
        print(f"[detector] YOLO unavailable ({exc}); using OpenCV heuristic")
        _yolo_model = None
    return _yolo_model


def _normalise_label(name: str) -> Optional[str]:
    n = name.lower().replace(" ", "_").replace("-", "_")
    for h in config.HAZARD_TYPES:
        if h in n or n in h:
            return h
    aliases = {"crack": "broken_footpath", "damaged_footpath": "broken_footpath", "manhole": "open_drain",
               "drain": "open_drain", "streetlight": "streetlight_issue", "light": "streetlight_issue",
               "debris": "obstruction", "blocked": "obstruction"}
    for k, v in aliases.items():
        if k in n:
            return v
    return None


def _detect_yolo(img_bgr) -> List[Detection]:  # pragma: no cover - needs weights
    model = _load_yolo()
    if model is None:
        return []
    h, w = img_bgr.shape[:2]
    out: List[Detection] = []
    for r in model.predict(img_bgr, verbose=False)[0].boxes:
        label = _normalise_label(model.names[int(r.cls)])
        if not label:
            continue
        x1, y1, x2, y2 = [int(v) for v in r.xyxy[0].tolist()]
        ratio = max(0.0, (x2 - x1) * (y2 - y1) / float(w * h))
        out.append(Detection(label, float(r.conf), ratio, [x1, y1, x2, y2], severity_from_area(ratio)))
    return out


def _detect_heuristic(img_bgr) -> List[Detection]:
    h, w = img_bgr.shape[:2]
    scale = 480.0 / max(h, w)
    if scale < 1:
        img_bgr = cv2.resize(img_bgr, (int(w * scale), int(h * scale)))
        h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (7, 7), 0)
    out: List[Detection] = []

    # Pothole: dark, compact, roundish blob in the lower 70% of the frame.
    roi_top = int(h * 0.3)
    roi = blur[roi_top:, :]
    thr = max(10, int(np.percentile(roi, 12)))
    mask = (roi <= thr).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        area = cv2.contourArea(c)
        ratio = area / float(w * h)
        if not (0.004 <= ratio <= 0.4):
            continue
        per = cv2.arcLength(c, True)
        circ = 4 * np.pi * area / (per * per + 1e-6)
        contrast = float(np.median(roi) - np.mean(roi[mask > 0])) / 255.0 if np.any(mask > 0) else 0
        if circ < 0.35 or contrast < 0.12:
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        conf = float(min(0.85, 0.35 + circ * 0.3 + contrast))
        out.append(Detection("pothole", round(conf, 2), round(ratio, 4),
                             [int(x / scale if scale < 1 else x), int((y + roi_top) / scale if scale < 1 else y + roi_top),
                              int((x + bw) / scale if scale < 1 else x + bw), int((y + bh + roi_top) / scale if scale < 1 else y + bh + roi_top)],
                             severity_from_area(ratio)))

    # Broken footpath: lots of long edge segments (cracks) over a large area.
    edges = cv2.Canny(blur, 50, 140)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=40, minLineLength=int(0.12 * w), maxLineGap=6)
    n_lines = 0 if lines is None else len(lines)
    density = float(np.count_nonzero(edges)) / edges.size
    if n_lines >= 18 and density > 0.045 and not out:
        conf = float(min(0.7, 0.3 + density * 3))
        out.append(Detection("broken_footpath", round(conf, 2), round(min(1.0, density * 6), 3),
                             [0, int(h * 0.3), w, h], 2 if density < 0.09 else 3))

    out.sort(key=lambda d: d.confidence, reverse=True)
    return out[:3]


def detect(image_bytes: bytes) -> dict:
    """Run detection. Returns dict with ``detections``, ``source`` and ``needs_review``."""
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img_bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

    dets: List[Detection] = []
    source = "heuristic"
    model_id = "opencv_heuristic"
    model_name = "OpenCV Classical Heuristic Baseline"
    model_version = "1.0.0-baseline"
    is_trained_model = False
    note = (
        "Classical CV baseline (dark-blob contour + Canny/Hough heuristic), not a trained ML model. "
        "Confidence reflects heuristic rule strength, not true hazard severity."
    )

    if config.YOLO_WEIGHTS and _load_yolo() is not None:
        dets = _detect_yolo(img_bgr)
        source = "yolo"
        model_id = "yolo_road_hazard"
        model_name = "YOLOv8 Road-Hazard Detector"
        model_version = "configured"
        is_trained_model = True
        note = "Trained object-detection inference; model confidence does not measure actual hazard severity."
    if not dets and source != "yolo":
        dets = _detect_heuristic(img_bgr)
    best = dets[0] if dets else None
    return {
        "source": source,
        "model_id": model_id,
        "model_name": model_name,
        "model_version": model_version,
        "is_trained_model": is_trained_model,
        "note": note,
        "detections": [asdict(d) for d in dets],
        "needs_review": best is None or best.confidence < 0.6,
    }
