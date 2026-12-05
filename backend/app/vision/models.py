"""Modular object-detection interface for SafeRoute visual AI evaluation.

Supports:
1. OpenCVHeuristicBaseline: wraps the existing classical CV heuristic detector
   (clearly marked as a non-learned baseline with documented limitations).
2. YOLOHazardDetector: configurable ultralytics YOLO detector on CPU/GPU when
   compatible trained road-hazard weights exist; reports honest `unavailable`
   status and setup instructions when weights or ultralytics are absent.
3. Extensible registry so additional detectors can be added without rewriting
   the evaluation pipeline.
"""
from __future__ import annotations

import hashlib
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import cv2
import numpy as np

from .. import config, detector as legacy_detector
from .taxonomy import normalize_benchmark_class


@dataclass
class PredictedBox:
    class_name: str
    raw_label: str
    confidence: float
    bbox_xyxy: List[float]
    area_ratio: float = 0.0
    severity_estimate: int = 1


@dataclass
class ModelMetadata:
    model_id: str
    name: str
    version: str
    model_type: str  # "classical_cv_baseline" | "trained_object_detector"
    is_trained_model: bool
    available: bool
    unavailable_reason: Optional[str]
    weights_path: Optional[str]
    weights_checksum_sha256: Optional[str]
    device: str
    input_size: Optional[int]
    confidence_threshold: float
    supported_classes: List[str]
    class_mapping: Dict[str, str]
    limitations: List[str] = field(default_factory=list)
    setup_instructions: Optional[str] = None


def file_sha256(path: Path) -> Optional[str]:
    if not path or not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class BaseHazardDetector(ABC):
    """Common evaluation interface for all visual hazard detectors."""

    @abstractmethod
    def metadata(self) -> ModelMetadata:
        raise NotImplementedError

    @abstractmethod
    def predict_bgr(
        self,
        img_bgr: np.ndarray,
        conf_threshold: Optional[float] = None,
        collapse_cracks: bool = False,
    ) -> Dict[str, Any]:
        """Run inference on a BGR numpy image.

        Returns {"predictions": [...], "inference_time_ms": float, "available": bool, ...}.
        """
        raise NotImplementedError

    def predict_image_path(
        self,
        image_path: Path,
        conf_threshold: Optional[float] = None,
        collapse_cracks: bool = False,
    ) -> Dict[str, Any]:
        img_bgr = cv2.imread(str(image_path))
        if img_bgr is None:
            raise ValueError(f"Failed to read image: {image_path}")
        return self.predict_bgr(
            img_bgr, conf_threshold=conf_threshold, collapse_cracks=collapse_cracks
        )

    def predict_dataset(
        self,
        records: Sequence[Dict[str, Any]],
        dataset_dir: Path,
        conf_threshold: Optional[float] = None,
        collapse_cracks: bool = False,
    ) -> Dict[str, Any]:
        meta = self.metadata()
        if not meta.available:
            return {
                "model": asdict(meta),
                "available": False,
                "error": meta.unavailable_reason,
                "setup_instructions": meta.setup_instructions,
                "predictions_by_image": {},
                "total_inference_ms": 0.0,
                "avg_inference_ms": None,
                "throughput_img_per_sec": None,
            }

        preds_by_img: Dict[str, List[Dict[str, Any]]] = {}
        total_ms = 0.0
        for rec in records:
            img_path = dataset_dir / rec["rel_path"]
            res = self.predict_image_path(
                img_path,
                conf_threshold=conf_threshold,
                collapse_cracks=collapse_cracks,
            )
            preds_by_img[rec["image_id"]] = res["predictions"]
            total_ms += res["inference_time_ms"]

        n = len(records)
        avg_ms = (total_ms / n) if n else 0.0
        fps = (1000.0 / avg_ms) if avg_ms > 0 else 0.0
        return {
            "model": asdict(meta),
            "available": True,
            "predictions_by_image": preds_by_img,
            "total_images": n,
            "total_inference_ms": round(total_ms, 3),
            "avg_inference_ms": round(avg_ms, 3),
            "throughput_img_per_sec": round(fps, 2),
        }


class OpenCVHeuristicBaseline(BaseHazardDetector):
    """Wraps SafeRoute's existing OpenCV heuristic detector for benchmark evaluation.

    IMPORTANT: This is a classical computer vision baseline (dark blob contours +
    Canny/Hough edge density), NOT a trained machine-learning model.
    """

    def __init__(self, confidence_threshold: float = 0.35):
        self.confidence_threshold = float(confidence_threshold)

    def metadata(self) -> ModelMetadata:
        return ModelMetadata(
            model_id="opencv_heuristic",
            name="OpenCV Classical Heuristic Baseline",
            version="1.0.0-baseline",
            model_type="classical_cv_baseline",
            is_trained_model=False,
            available=True,
            unavailable_reason=None,
            weights_path=None,
            weights_checksum_sha256=None,
            device="cpu",
            input_size=480,
            confidence_threshold=self.confidence_threshold,
            supported_classes=["pothole", "road_crack"],
            class_mapping={
                "pothole": "pothole",
                "broken_footpath": "road_crack",
            },
            limitations=[
                "Classical computer vision heuristic only; not a trained neural network or learned detector.",
                "Pothole rule uses 12th-percentile dark blob circularity/contrast in lower 70% of frame; shadows, oil stains, and dark puddles cause false positives.",
                "Crack rule uses global Canny + Hough line density and emits a fixed full-lower-frame box [0, 0.3*h, w, h] rather than localized crack bounding boxes.",
                "Cannot distinguish crack subtypes (longitudinal, transverse, alligator) or non-surface hazards (open drains, streetlights, obstructions).",
                "Confidence values are heuristic scores, not calibrated probabilities.",
            ],
        )

    def predict_bgr(
        self,
        img_bgr: np.ndarray,
        conf_threshold: Optional[float] = None,
        collapse_cracks: bool = False,
    ) -> Dict[str, Any]:
        thr = self.confidence_threshold if conf_threshold is None else float(conf_threshold)
        t0 = time.perf_counter()
        raw_dets = legacy_detector._detect_heuristic(img_bgr)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        class_map = {"pothole": "pothole", "broken_footpath": "road_crack"}
        preds: List[Dict[str, Any]] = []
        for d in raw_dets:
            if d.confidence < thr:
                continue
            bench_cls = normalize_benchmark_class(
                d.label, custom_map=class_map, collapse_cracks=collapse_cracks
            )
            if not bench_cls:
                continue
            preds.append(
                asdict(
                    PredictedBox(
                        class_name=bench_cls,
                        raw_label=d.label,
                        confidence=round(float(d.confidence), 4),
                        bbox_xyxy=[float(v) for v in d.bbox],
                        area_ratio=round(float(d.area_ratio), 4),
                        severity_estimate=int(d.severity),
                    )
                )
            )
        return {
            "available": True,
            "inference_time_ms": round(dt_ms, 3),
            "predictions": preds,
        }


class YOLOHazardDetector(BaseHazardDetector):
    """Configurable ultralytics YOLO object-detection wrapper (CPU-capable).

    Requires explicit road-hazard trained weights; will NOT substitute unrelated
    COCO weights and claim road-hazard capability.
    """

    def __init__(
        self,
        model_id: str = "yolo_road_hazard",
        name: str = "YOLOv8 Road-Hazard Detector",
        version: str = "unconfigured",
        weights_path: Optional[str] = None,
        confidence_threshold: float = 0.25,
        input_size: int = 640,
        device: str = "cpu",
        class_mapping: Optional[Dict[str, str]] = None,
    ):
        self.model_id = model_id
        self.name = name
        self.version = version
        default_trained = config.EVIDENCE_DIR / "models" / "best.pt"
        if weights_path is not None:
            self.weights_path = weights_path
        elif config.YOLO_WEIGHTS:
            self.weights_path = config.YOLO_WEIGHTS
        elif default_trained.exists():
            self.weights_path = str(default_trained)
        else:
            self.weights_path = ""
        self.confidence_threshold = float(confidence_threshold)
        self.input_size = int(input_size)
        self.device = device
        self.class_mapping = class_mapping or {
            "D00": "longitudinal_crack",
            "D10": "transverse_crack",
            "D20": "alligator_crack",
            "D40": "pothole",
            "pothole": "pothole",
            "crack": "road_crack",
            "road_crack": "road_crack",
        }
        self._model = None
        self._load_error: Optional[str] = None
        self._checked = False

    def _ensure_loaded(self) -> None:
        if self._checked:
            return
        self._checked = True
        if not self.weights_path:
            self._load_error = (
                "No trained road-hazard YOLO weights configured (set YOLO_WEIGHTS or pass --weights)."
            )
            return
        wp = Path(self.weights_path)
        if not wp.exists():
            self._load_error = f"Configured weights file does not exist: {wp}"
            return
        try:
            from ultralytics import YOLO  # type: ignore

            self._model = YOLO(str(wp))
        except ImportError:
            self._load_error = (
                "ultralytics package is not installed in this environment "
                "(install backend/requirements-yolo.txt)."
            )
        except Exception as exc:
            self._load_error = f"Failed to load YOLO weights ({type(exc).__name__}: {exc})"

    def metadata(self) -> ModelMetadata:
        self._ensure_loaded()
        wp = Path(self.weights_path) if self.weights_path else None
        available = self._model is not None and self._load_error is None
        model_classes: List[str] = []
        if available and hasattr(self._model, "names"):
            for raw_name in self._model.names.values():
                mapped = normalize_benchmark_class(
                    str(raw_name), custom_map=self.class_mapping
                )
                if mapped and mapped not in model_classes:
                    model_classes.append(mapped)
        else:
            model_classes = sorted(set(self.class_mapping.values()))

        return ModelMetadata(
            model_id=self.model_id,
            name=self.name,
            version=self.version if available else "unavailable",
            model_type="trained_object_detector",
            is_trained_model=True,
            available=available,
            unavailable_reason=self._load_error,
            weights_path=str(wp) if wp else None,
            weights_checksum_sha256=file_sha256(wp) if (wp and wp.exists()) else None,
            device=self.device,
            input_size=self.input_size,
            confidence_threshold=self.confidence_threshold,
            supported_classes=model_classes,
            class_mapping=self.class_mapping,
            limitations=[
                "Requires domain-trained weights on annotated road-surface damage datasets (e.g., RDD2022); general COCO weights are not accepted.",
                "CPU inference latency increases with larger input sizes or deeper backbones.",
            ],
            setup_instructions=(
                "1) Install optional YOLO dependencies: pip install -r backend/requirements-yolo.txt. "
                "2) Train or supply a compatible road-damage .pt checkpoint (classes such as pothole, D00, D10, D20, D40). "
                "3) Set YOLO_WEIGHTS=/path/to/road_hazard.pt or pass --weights in the evaluation CLI."
            ),
        )

    def predict_bgr(
        self,
        img_bgr: np.ndarray,
        conf_threshold: Optional[float] = None,
        collapse_cracks: bool = False,
    ) -> Dict[str, Any]:
        self._ensure_loaded()
        if self._model is None:
            return {
                "available": False,
                "error": self._load_error,
                "inference_time_ms": 0.0,
                "predictions": [],
            }
        thr = self.confidence_threshold if conf_threshold is None else float(conf_threshold)
        h, w = img_bgr.shape[:2]
        t0 = time.perf_counter()
        results = self._model.predict(
            img_bgr,
            conf=thr,
            imgsz=self.input_size,
            device=self.device,
            verbose=False,
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        preds: List[Dict[str, Any]] = []
        for box in results[0].boxes:
            raw_label = str(self._model.names[int(box.cls)])
            bench_cls = normalize_benchmark_class(
                raw_label, custom_map=self.class_mapping, collapse_cracks=collapse_cracks
            )
            if not bench_cls:
                continue
            x1, y1, x2, y2 = [round(float(v), 2) for v in box.xyxy[0].tolist()]
            ratio = max(0.0, (x2 - x1) * (y2 - y1) / float(w * h))
            preds.append(
                asdict(
                    PredictedBox(
                        class_name=bench_cls,
                        raw_label=raw_label,
                        confidence=round(float(box.conf), 4),
                        bbox_xyxy=[x1, y1, x2, y2],
                        area_ratio=round(ratio, 4),
                        severity_estimate=legacy_detector.severity_from_area(ratio),
                    )
                )
            )
        return {
            "available": True,
            "inference_time_ms": round(dt_ms, 3),
            "predictions": preds,
        }


# Extensible model registry
_MODEL_FACTORIES: Dict[str, Callable[..., BaseHazardDetector]] = {
    "opencv_heuristic": lambda **kw: OpenCVHeuristicBaseline(
        confidence_threshold=kw.get("confidence_threshold", 0.35)
    ),
    "yolo_road_hazard": lambda **kw: YOLOHazardDetector(
        model_id="yolo_road_hazard",
        name=kw.get("name", "YOLOv8 Road-Hazard Detector"),
        version=kw.get("version", "custom"),
        weights_path=kw.get("weights_path"),
        confidence_threshold=kw.get("confidence_threshold", 0.25),
        input_size=kw.get("input_size", 640),
        device=kw.get("device", "cpu"),
        class_mapping=kw.get("class_mapping"),
    ),
}


def register_model(model_id: str, factory: Callable[..., BaseHazardDetector]) -> None:
    """Register an additional detector without changing the evaluation pipeline."""
    _MODEL_FACTORIES[model_id] = factory


def get_detector(model_id: str, **kwargs) -> BaseHazardDetector:
    if model_id not in _MODEL_FACTORIES:
        raise ValueError(f"Unknown model_id '{model_id}'. Available: {sorted(_MODEL_FACTORIES)}")
    return _MODEL_FACTORIES[model_id](**kwargs)


def list_models(**kwargs) -> List[Dict[str, Any]]:
    return [asdict(get_detector(mid, **kwargs).metadata()) for mid in _MODEL_FACTORIES]
