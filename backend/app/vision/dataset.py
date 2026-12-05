"""Dataset management, validation, annotation conversion, and leakage-free splitting.

Common internal format (`dataset_manifest.json`):
{
  "metadata": {
    "dataset_id": "...",
    "name": "...",
    "version": "...",
    "source_url": "...",
    "license": "...",
    "permitted_use": "...",
    "download_date": "YYYY-MM-DD",
    "annotation_format": "saferoute_json|yolo|coco|pascal_voc",
    "classes": ["pothole", "road_crack"],
    "is_synthetic_sample": false,
    "notes": "..."
  },
  "split_policy": {
    "ratios": {"train": 0.6, "val": 0.2, "test": 0.2},
    "seed": 42,
    "group_by": "group_id",
    "test_locked": true,
    "test_image_ids": [...]
  },
  "images": [
    {
      "image_id": "...",
      "file_name": "...",
      "rel_path": "images/...",
      "width": 640,
      "height": 480,
      "md5": "...",
      "group_id": "loc_01",
      "split": "train|val|test",
      "conditions": {...},
      "annotations": [
        {
          "class_name": "pothole",
          "raw_class": "D40",
          "bbox_xyxy": [x1, y1, x2, y2],
          "area_px": 1234.0,
          "size_bucket": "medium",
          "occluded": null,
          "viewpoint": null
        }
      ]
    }
  ]
}
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import re
import statistics
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .taxonomy import normalize_benchmark_class

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class DatasetMetadata:
    dataset_id: str
    name: str
    version: str
    source_url: str
    license: str
    permitted_use: str
    download_date: str
    annotation_format: str
    classes: List[str]
    is_synthetic_sample: bool = False
    notes: str = ""


@dataclass
class BBoxAnnotation:
    class_name: str
    bbox_xyxy: List[float]
    raw_class: str = ""
    area_px: float = 0.0
    size_bucket: str = "medium"
    occluded: Optional[bool] = None
    viewpoint: Optional[str] = None


@dataclass
class ImageRecord:
    image_id: str
    file_name: str
    rel_path: str
    width: int
    height: int
    md5: str
    group_id: str
    split: str = "unassigned"
    conditions: Dict[str, Any] = field(default_factory=dict)
    annotations: List[Dict[str, Any]] = field(default_factory=list)


def compute_md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def bbox_size_bucket(bbox_xyxy: Sequence[float]) -> str:
    """COCO-style area thresholds in pixels^2: small < 32^2, medium < 96^2, large >= 96^2."""
    x1, y1, x2, y2 = bbox_xyxy
    area = max(0.0, float(x2 - x1)) * max(0.0, float(y2 - y1))
    if area < 32 * 32:
        return "small"
    if area < 96 * 96:
        return "medium"
    return "large"


def validate_bbox_xyxy(
    bbox: Sequence[float], width: int, height: int
) -> Tuple[bool, Optional[str]]:
    if len(bbox) != 4:
        return False, f"expected 4 coordinates, got {len(bbox)}"
    try:
        x1, y1, x2, y2 = [float(v) for v in bbox]
    except (TypeError, ValueError):
        return False, "non-numeric bbox coordinate"
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
        return False, "non-finite bbox coordinate"
    if x1 < 0 or y1 < 0 or x2 > width or y2 > height:
        return False, f"bbox {bbox} exceeds image bounds ({width}x{height})"
    if x2 <= x1 or y2 <= y1:
        return False, f"degenerate bbox {bbox} (width/height <= 0)"
    return True, None


def yolo_to_xyxy(
    cx: float, cy: float, w: float, h: float, img_w: int, img_h: int
) -> List[float]:
    bw = w * img_w
    bh = h * img_h
    x1 = (cx * img_w) - bw / 2.0
    y1 = (cy * img_h) - bh / 2.0
    x2 = x1 + bw
    y2 = y1 + bh
    return [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]


def coco_to_xyxy(x: float, y: float, w: float, h: float) -> List[float]:
    return [round(float(x), 2), round(float(y), 2), round(float(x + w), 2), round(float(y + h), 2)]


def xyxy_to_yolo(bbox_xyxy: Sequence[float], img_w: int, img_h: int) -> List[float]:
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
    bw = (x2 - x1) / img_w
    bh = (y2 - y1) / img_h
    cx = ((x1 + x2) / 2.0) / img_w
    cy = ((y1 + y2) / 2.0) / img_h
    return [round(cx, 6), round(cy, 6), round(bw, 6), round(bh, 6)]


def inspect_image_file(path: Path) -> Tuple[bool, Optional[Tuple[int, int]], Optional[str]]:
    """Verify image integrity with PIL and OpenCV; return (ok, (width, height), error)."""
    if not path.exists():
        return False, None, "missing_file"
    try:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im2:
            w, h = im2.size
        arr = cv2.imread(str(path))
        if arr is None or arr.size == 0:
            return False, None, "corrupt_opencv_decode"
        return True, (int(w), int(h)), None
    except Exception as exc:
        return False, None, f"corrupt_image: {type(exc).__name__}"


def derive_image_conditions(
    path: Path,
    explicit_occlusion: Optional[bool] = None,
    explicit_viewpoint: Optional[str] = None,
) -> Dict[str, Any]:
    """Derive measurable image quality/lighting tags from pixels.

    Non-derivable semantic attributes (occlusion, camera viewpoint) are kept as
    'unavailable' unless supplied by dataset metadata/annotations.
    """
    img = cv2.imread(str(path))
    if img is None:
        return {"status": "unavailable"}
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    brightness_mean = float(np.mean(gray))
    contrast_std = float(np.std(gray))
    blur_lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    if brightness_mean < 75.0:
        lighting = "low_light"
    elif brightness_mean > 185.0:
        lighting = "bright"
    else:
        lighting = "daylight_normal"

    blur_level = "blurry" if blur_lap_var < 60.0 else "sharp"
    contrast_level = "high_contrast" if contrast_std > 58.0 else "normal_contrast"
    min_dim = min(w, h)
    if min_dim < 360:
        resolution_bucket = "low_res"
    elif min_dim >= 720:
        resolution_bucket = "high_res"
    else:
        resolution_bucket = "standard_res"

    return {
        "brightness_mean": round(brightness_mean, 2),
        "lighting": lighting,
        "contrast_std": round(contrast_std, 2),
        "contrast_level": contrast_level,
        "blur_laplacian_var": round(blur_lap_var, 2),
        "blur_level": blur_level,
        "resolution_bucket": resolution_bucket,
        "occlusion": (
            ("occluded" if explicit_occlusion else "unoccluded")
            if explicit_occlusion is not None
            else "unavailable"
        ),
        "viewpoint": explicit_viewpoint if explicit_viewpoint else "unavailable",
        "derivation_method": "pixel_statistics_v1",
    }


def infer_group_id(
    file_name: str,
    rel_path: str,
    group_map: Optional[Dict[str, str]] = None,
) -> str:
    """Infer a source/location group ID to prevent spatial/sequence leakage across splits.

    Checks:
    1. Explicit group_map (e.g. from metadata CSV: filename -> location/sequence).
    2. Prefix patterns like `loc_01_img2.jpg`, `Japan_000123.jpg` (country/region prefix
       only if sequence prefix exists, otherwise stem bucket), or parent subdirectory.
    """
    if group_map:
        if file_name in group_map:
            return str(group_map[file_name])
        if rel_path in group_map:
            return str(group_map[rel_path])

    p = Path(rel_path)
    # If images are organized in subdirectories other than generic images/train/val/test
    ignored_dirs = {"images", "train", "val", "valid", "test", "."}
    for part in p.parts[:-1]:
        if part.lower() not in ignored_dirs:
            return f"dir_{part}"

    stem = Path(file_name).stem
    m = re.match(r"^([A-Za-z]+_?\d+)_", stem)
    if m:
        return m.group(1)
    m2 = re.match(r"^(loc_\d+|seq_\d+|site_\d+|road_\d+)", stem, re.IGNORECASE)
    if m2:
        return m2.group(1).lower()
    return f"img_{stem}"


def make_annotation(
    class_name: str,
    bbox_xyxy: Sequence[float],
    raw_class: str = "",
    occluded: Optional[bool] = None,
    viewpoint: Optional[str] = None,
) -> Dict[str, Any]:
    x1, y1, x2, y2 = [round(float(v), 2) for v in bbox_xyxy]
    area = round(max(0.0, x2 - x1) * max(0.0, y2 - y1), 2)
    return asdict(
        BBoxAnnotation(
            class_name=class_name,
            bbox_xyxy=[x1, y1, x2, y2],
            raw_class=raw_class or class_name,
            area_px=area,
            size_bucket=bbox_size_bucket([x1, y1, x2, y2]),
            occluded=occluded,
            viewpoint=viewpoint,
        )
    )


def assign_group_splits(
    records: List[Dict[str, Any]],
    ratios: Optional[Dict[str, float]] = None,
    seed: int = 42,
    preserve_locked_test: bool = True,
) -> Dict[str, Any]:
    """Deterministically assign train/val/test splits without leaking group_id or md5.

    If `preserve_locked_test` is True and records already have `split == 'test'`,
    those groups are kept strictly in test and excluded from train/val re-splitting.
    """
    ratios = ratios or {"train": 0.6, "val": 0.2, "test": 0.2}
    total_ratio = sum(ratios.values())
    if abs(total_ratio - 1.0) > 1e-4:
        raise ValueError(f"Split ratios must sum to 1.0, got {ratios}")

    # Merge any duplicate md5 groups into the same effective group so identical
    # images never cross splits.
    md5_to_group: Dict[str, str] = {}
    for r in records:
        md5 = r.get("md5", "")
        g = r.get("group_id") or r["image_id"]
        if md5 and md5 in md5_to_group:
            g = md5_to_group[md5]
        elif md5:
            md5_to_group[md5] = g
        r["group_id"] = g

    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        grouped[r["group_id"]].append(r)

    locked_groups = set()
    if preserve_locked_test:
        for g, items in grouped.items():
            if any(it.get("split") == "test" for it in items):
                locked_groups.add(g)

    rng = random.Random(seed)
    free_groups = [g for g in sorted(grouped.keys()) if g not in locked_groups]
    rng.shuffle(free_groups)
    # Sort descending by group size for balanced greedy bin packing
    free_groups.sort(key=lambda g: len(grouped[g]), reverse=True)

    counts = {"train": 0, "val": 0, "test": 0}
    for g in locked_groups:
        for it in grouped[g]:
            it["split"] = "test"
            counts["test"] += 1

    total_n = len(records)
    targets = {k: v * total_n for k, v in ratios.items()}
    split_keys = ["test", "val", "train"] if not locked_groups else ["val", "train", "test"]

    for g in free_groups:
        # Choose split with greatest deficit relative to target count
        best_split = max(
            split_keys,
            key=lambda s: (targets[s] - counts[s], 1 if s == "train" else 0),
        )
        for it in grouped[g]:
            it["split"] = best_split
            counts[best_split] += 1

    test_ids = sorted([r["image_id"] for r in records if r["split"] == "test"])
    return {
        "ratios": ratios,
        "seed": seed,
        "group_by": "group_id+md5",
        "test_locked": True,
        "test_image_ids": test_ids,
        "counts": counts,
    }


def validate_manifest(
    manifest: Dict[str, Any],
    dataset_dir: Path,
    allowed_classes: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Validate dataset metadata, files, annotations, duplicates, and split leakage."""
    errors: List[str] = []
    warnings: List[str] = []

    meta = manifest.get("metadata", {})
    required_meta = [
        "dataset_id",
        "name",
        "version",
        "source_url",
        "license",
        "permitted_use",
        "download_date",
        "annotation_format",
        "classes",
    ]
    for k in required_meta:
        val = meta.get(k)
        if val is None or (isinstance(val, str) and not val.strip()):
            errors.append(f"Missing required metadata field: {k}")

    lic = str(meta.get("license", "")).strip().lower()
    if lic in {"", "unknown", "unclear", "none"}:
        errors.append("Dataset license is missing or unclear; cannot verify permitted use.")

    classes = allowed_classes or meta.get("classes") or []
    class_set = set(classes)

    images = manifest.get("images", [])
    missing_files: List[str] = []
    corrupt_files: List[str] = []
    invalid_annotations: List[Dict[str, Any]] = []
    md5_seen: Dict[str, List[str]] = defaultdict(list)
    split_groups: Dict[str, set] = defaultdict(set)
    split_md5s: Dict[str, set] = defaultdict(set)
    valid_images = 0

    for rec in images:
        img_id = rec.get("image_id", "?")
        rel_path = rec.get("rel_path", "")
        img_path = dataset_dir / rel_path
        ok, dims, err = inspect_image_file(img_path)
        if not ok:
            if err == "missing_file":
                missing_files.append(rel_path)
            else:
                corrupt_files.append(f"{rel_path} ({err})")
            continue

        valid_images += 1
        w, h = dims  # type: ignore[misc]
        if rec.get("width") and rec.get("height") and (rec["width"], rec["height"]) != (w, h):
            warnings.append(
                f"{img_id}: manifest dims ({rec['width']}x{rec['height']}) differ from image ({w}x{h})"
            )

        md5 = compute_md5(img_path)
        md5_seen[md5].append(img_id)
        split = rec.get("split", "unassigned")
        split_groups[split].add(rec.get("group_id", img_id))
        split_md5s[split].add(md5)

        for idx, ann in enumerate(rec.get("annotations", [])):
            cls_name = ann.get("class_name", "")
            if class_set and cls_name not in class_set:
                invalid_annotations.append(
                    {"image_id": img_id, "index": idx, "reason": f"unsupported class '{cls_name}'"}
                )
            bbox_ok, bbox_err = validate_bbox_xyxy(ann.get("bbox_xyxy", []), w, h)
            if not bbox_ok:
                invalid_annotations.append(
                    {"image_id": img_id, "index": idx, "reason": bbox_err}
                )

    duplicates = [ids for ids in md5_seen.values() if len(ids) > 1]
    if duplicates:
        warnings.append(f"Detected {len(duplicates)} duplicate image checksum group(s)")
    if missing_files:
        errors.append(f"{len(missing_files)} missing image file(s)")
    if corrupt_files:
        errors.append(f"{len(corrupt_files)} corrupt image file(s)")
    if invalid_annotations:
        errors.append(f"{len(invalid_annotations)} invalid bounding box annotation(s)")

    # Check split leakage across train/val/test
    leakage_groups: List[str] = []
    leakage_md5s: List[str] = []
    splits_present = [s for s in ("train", "val", "test") if s in split_groups]
    for i, s1 in enumerate(splits_present):
        for s2 in splits_present[i + 1 :]:
            overlap_g = split_groups[s1] & split_groups[s2]
            overlap_m = split_md5s[s1] & split_md5s[s2]
            if overlap_g:
                leakage_groups.extend(f"{s1}<->{s2}:{g}" for g in sorted(overlap_g))
            if overlap_m:
                leakage_md5s.extend(f"{s1}<->{s2}:{m}" for m in sorted(overlap_m))
    if leakage_groups:
        errors.append(f"Group leakage across splits: {leakage_groups[:5]}")
    if leakage_md5s:
        errors.append(f"Duplicate image checksum leakage across splits: {leakage_md5s[:5]}")

    return {
        "valid": len(errors) == 0,
        "total_records": len(images),
        "valid_images": valid_images,
        "missing_files": missing_files,
        "corrupt_files": corrupt_files,
        "duplicate_groups": duplicates,
        "invalid_annotations": invalid_annotations,
        "leakage_groups": leakage_groups,
        "leakage_md5s": leakage_md5s,
        "errors": errors,
        "warnings": warnings,
    }


def compute_dataset_stats(manifest: Dict[str, Any]) -> Dict[str, Any]:
    """Compute summary statistics over images, classes, dimensions, splits, and conditions."""
    images = manifest.get("images", [])
    meta = manifest.get("metadata", {})
    split_counts: Counter = Counter()
    class_ann_counts: Counter = Counter()
    class_img_counts: Counter = Counter()
    size_buckets: Counter = Counter()
    lighting_counts: Counter = Counter()
    blur_counts: Counter = Counter()
    res_counts: Counter = Counter()
    contrast_counts: Counter = Counter()
    widths: List[int] = []
    heights: List[int] = []
    negative_images = 0

    for rec in images:
        split_counts[rec.get("split", "unassigned")] += 1
        if rec.get("width") and rec.get("height"):
            widths.append(int(rec["width"]))
            heights.append(int(rec["height"]))
        anns = rec.get("annotations", [])
        if not anns:
            negative_images += 1
        seen_in_img = set()
        for a in anns:
            c = a["class_name"]
            class_ann_counts[c] += 1
            seen_in_img.add(c)
            size_buckets[a.get("size_bucket", "unknown")] += 1
        for c in seen_in_img:
            class_img_counts[c] += 1

        cond = rec.get("conditions", {})
        if cond.get("lighting"):
            lighting_counts[cond["lighting"]] += 1
        if cond.get("blur_level"):
            blur_counts[cond["blur_level"]] += 1
        if cond.get("resolution_bucket"):
            res_counts[cond["resolution_bucket"]] += 1
        if cond.get("contrast_level"):
            contrast_counts[cond["contrast_level"]] += 1

    for c in meta.get("classes", []):
        class_ann_counts.setdefault(c, 0)
        class_img_counts.setdefault(c, 0)

    return {
        "dataset_id": meta.get("dataset_id"),
        "name": meta.get("name"),
        "version": meta.get("version"),
        "is_synthetic_sample": bool(meta.get("is_synthetic_sample", False)),
        "total_images": len(images),
        "negative_images": negative_images,
        "total_annotations": sum(class_ann_counts.values()),
        "classes": meta.get("classes", []),
        "annotations_per_class": dict(class_ann_counts),
        "images_per_class": dict(class_img_counts),
        "split_sizes": {
            "train": split_counts.get("train", 0),
            "val": split_counts.get("val", 0),
            "test": split_counts.get("test", 0),
            "unassigned": split_counts.get("unassigned", 0),
        },
        "dimensions": {
            "min_width": min(widths) if widths else 0,
            "max_width": max(widths) if widths else 0,
            "median_width": int(statistics.median(widths)) if widths else 0,
            "min_height": min(heights) if heights else 0,
            "max_height": max(heights) if heights else 0,
            "median_height": int(statistics.median(heights)) if heights else 0,
        },
        "condition_distribution": {
            "lighting": dict(lighting_counts),
            "blur": dict(blur_counts),
            "resolution": dict(res_counts),
            "contrast": dict(contrast_counts),
            "hazard_size": dict(size_buckets),
            "occlusion": "unavailable_unless_annotated",
            "viewpoint": "unavailable_unless_annotated",
        },
    }


def load_manifest(dataset_dir: Path) -> Dict[str, Any]:
    manifest_path = dataset_dir / "dataset_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"dataset_manifest.json not found in {dataset_dir}")
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def save_manifest(dataset_dir: Path, manifest: Dict[str, Any]) -> Path:
    dataset_dir.mkdir(parents=True, exist_ok=True)
    out = dataset_dir / "dataset_manifest.json"
    out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# Public dataset importers (YOLO, COCO, Pascal VOC / RDD2022)
# ---------------------------------------------------------------------------
def _load_group_csv(group_csv: Optional[Path]) -> Dict[str, str]:
    if not group_csv or not group_csv.exists():
        return {}
    import csv

    mapping: Dict[str, str] = {}
    with group_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            fn = row.get("file_name") or row.get("filename") or row.get("image")
            grp = row.get("group_id") or row.get("location") or row.get("sequence")
            if fn and grp:
                mapping[fn.strip()] = grp.strip()
    return mapping


def _find_images(root: Path) -> List[Path]:
    return sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )


def import_external_dataset(
    source_dir: Path,
    output_dir: Path,
    annotation_format: str,
    metadata: DatasetMetadata,
    class_map: Optional[Dict[str, str]] = None,
    collapse_cracks: bool = False,
    group_csv: Optional[Path] = None,
    split_ratios: Optional[Dict[str, float]] = None,
    seed: int = 42,
    coco_json_path: Optional[Path] = None,
    yolo_classes: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Import a YOLO, COCO, or Pascal VOC/RDD2022 dataset into SafeRoute's common format."""
    if not metadata.license or metadata.license.strip().lower() in {"unknown", "unclear", "none"}:
        raise ValueError("Refusing to import dataset without an explicit, documented license.")

    fmt = annotation_format.lower()
    if fmt not in {"yolo", "coco", "pascal_voc", "rdd2022_voc"}:
        raise ValueError(f"Unsupported annotation format: {annotation_format}")

    group_map = _load_group_csv(group_csv)
    output_dir = Path(output_dir)
    images_out = output_dir / "images"
    images_out.mkdir(parents=True, exist_ok=True)

    records: List[Dict[str, Any]] = []
    skipped_corrupt: List[str] = []
    discovered_classes = set()

    if fmt == "coco":
        ann_file = coco_json_path or next(source_dir.glob("*.json"), None)
        if not ann_file or not ann_file.exists():
            raise FileNotFoundError("COCO JSON annotation file not found")
        coco = json.loads(ann_file.read_text(encoding="utf-8"))
        cat_map = {c["id"]: c["name"] for c in coco.get("categories", [])}
        anns_by_img: Dict[int, List[dict]] = defaultdict(list)
        for a in coco.get("annotations", []):
            anns_by_img[a["image_id"]].append(a)

        for img_entry in coco.get("images", []):
            fn = img_entry["file_name"]
            src_img = source_dir / fn
            if not src_img.exists():
                src_img = source_dir / "images" / fn
            ok, dims, _ = inspect_image_file(src_img)
            if not ok or dims is None:
                skipped_corrupt.append(fn)
                continue
            w, h = dims
            dest_name = Path(fn).name
            dest_img = images_out / dest_name
            if src_img.resolve() != dest_img.resolve():
                dest_img.write_bytes(src_img.read_bytes())

            norm_anns = []
            for a in anns_by_img.get(img_entry["id"], []):
                raw_cls = cat_map.get(a["category_id"], "")
                norm_cls = normalize_benchmark_class(raw_cls, class_map, collapse_cracks)
                if not norm_cls:
                    continue
                xyxy = coco_to_xyxy(*a["bbox"])
                b_ok, _ = validate_bbox_xyxy(xyxy, w, h)
                if not b_ok:
                    continue
                discovered_classes.add(norm_cls)
                norm_anns.append(make_annotation(norm_cls, xyxy, raw_class=raw_cls))

            rel = f"images/{dest_name}"
            records.append(
                asdict(
                    ImageRecord(
                        image_id=Path(dest_name).stem,
                        file_name=dest_name,
                        rel_path=rel,
                        width=w,
                        height=h,
                        md5=compute_md5(dest_img),
                        group_id=infer_group_id(dest_name, fn, group_map),
                        conditions=derive_image_conditions(dest_img),
                        annotations=norm_anns,
                    )
                )
            )
    else:
        # YOLO or Pascal VOC / RDD2022 XML
        if fmt == "yolo" and not yolo_classes:
            cls_file = source_dir / "classes.txt"
            if cls_file.exists():
                yolo_classes = [ln.strip() for ln in cls_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
            else:
                yolo_classes = list(metadata.classes)

        for src_img in _find_images(source_dir):
            ok, dims, _ = inspect_image_file(src_img)
            if not ok or dims is None:
                skipped_corrupt.append(str(src_img))
                continue
            w, h = dims
            rel_from_src = str(src_img.relative_to(source_dir)).replace("\\", "/")
            dest_name = src_img.name
            dest_img = images_out / dest_name
            if src_img.resolve() != dest_img.resolve():
                dest_img.write_bytes(src_img.read_bytes())

            norm_anns = []
            if fmt == "yolo":
                lbl_candidates = [
                    src_img.with_suffix(".txt"),
                    src_img.parent.parent / "labels" / f"{src_img.stem}.txt",
                    source_dir / "labels" / f"{src_img.stem}.txt",
                    source_dir / "data" / "labels" / f"{src_img.stem}.txt",
                ]
                lbl_path = next((p for p in lbl_candidates if p.exists()), None)
                if lbl_path:
                    for ln in lbl_path.read_text(encoding="utf-8").splitlines():
                        parts = ln.strip().split()
                        if len(parts) < 5:
                            continue
                        cid = int(parts[0])
                        raw_cls = yolo_classes[cid] if yolo_classes and 0 <= cid < len(yolo_classes) else str(cid)
                        norm_cls = normalize_benchmark_class(raw_cls, class_map, collapse_cracks)
                        if norm_cls is None and raw_cls in (metadata.classes or []):
                            norm_cls = raw_cls
                        if not norm_cls:
                            continue
                        if len(parts) == 5:
                            xyxy = yolo_to_xyxy(
                                float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]), w, h
                            )
                        elif len(parts) >= 7 and len(parts) % 2 == 1:
                            coords = [float(v) for v in parts[1:]]
                            xs = coords[0::2]
                            ys = coords[1::2]
                            xyxy = [
                                round(max(0.0, min(xs) * w), 2),
                                round(max(0.0, min(ys) * h), 2),
                                round(min(float(w), max(xs) * w), 2),
                                round(min(float(h), max(ys) * h), 2),
                            ]
                        else:
                            continue
                        b_ok, _ = validate_bbox_xyxy(xyxy, w, h)
                        if not b_ok:
                            continue
                        discovered_classes.add(norm_cls)
                        norm_anns.append(make_annotation(norm_cls, xyxy, raw_class=raw_cls))
            else:
                # pascal_voc or rdd2022_voc
                xml_candidates = [
                    src_img.with_suffix(".xml"),
                    source_dir / "annotations" / "xmls" / f"{src_img.stem}.xml",
                    source_dir / "Annotations" / f"{src_img.stem}.xml",
                ]
                xml_path = next((p for p in xml_candidates if p.exists()), None)
                if xml_path:
                    tree = ET.parse(xml_path)
                    root = tree.getroot()
                    for obj in root.findall("object"):
                        raw_cls = (obj.findtext("name") or "").strip()
                        norm_cls = normalize_benchmark_class(raw_cls, class_map, collapse_cracks)
                        if not norm_cls:
                            continue
                        bb = obj.find("bndbox")
                        if bb is None:
                            continue
                        xyxy = [
                            float(bb.findtext("xmin") or 0),
                            float(bb.findtext("ymin") or 0),
                            float(bb.findtext("xmax") or 0),
                            float(bb.findtext("ymax") or 0),
                        ]
                        b_ok, _ = validate_bbox_xyxy(xyxy, w, h)
                        if not b_ok:
                            continue
                        occ_txt = obj.findtext("occluded")
                        occ_val = None if occ_txt is None else occ_txt.strip() == "1"
                        discovered_classes.add(norm_cls)
                        norm_anns.append(
                            make_annotation(norm_cls, xyxy, raw_class=raw_cls, occluded=occ_val)
                        )

            records.append(
                asdict(
                    ImageRecord(
                        image_id=src_img.stem,
                        file_name=dest_name,
                        rel_path=f"images/{dest_name}",
                        width=w,
                        height=h,
                        md5=compute_md5(dest_img),
                        group_id=infer_group_id(dest_name, rel_from_src, group_map),
                        conditions=derive_image_conditions(dest_img),
                        annotations=norm_anns,
                    )
                )
            )

    if discovered_classes and not metadata.classes:
        metadata.classes = sorted(discovered_classes)
    elif discovered_classes:
        # keep configured classes plus any discovered canonical classes
        merged = list(dict.fromkeys(list(metadata.classes) + sorted(discovered_classes)))
        metadata.classes = merged

    split_policy = assign_group_splits(records, ratios=split_ratios, seed=seed, preserve_locked_test=False)
    manifest = {
        "metadata": asdict(metadata),
        "split_policy": split_policy,
        "import_summary": {
            "imported_at": datetime.now(timezone.utc).isoformat(),
            "skipped_corrupt_count": len(skipped_corrupt),
            "skipped_corrupt_files": skipped_corrupt,
        },
        "images": records,
    }
    save_manifest(output_dir, manifest)
    return manifest


# ---------------------------------------------------------------------------
# Deterministic sample/development dataset builder
# ---------------------------------------------------------------------------
def _render_road_scene(
    seed: int,
    width: int,
    height: int,
    pothole_boxes: List[List[int]],
    crack_boxes: List[List[int]],
    lighting: str = "daylight",
    blur: bool = False,
    shadow_strip: bool = False,
) -> Image.Image:
    rng = np.random.default_rng(seed)
    base_val = 135 if lighting == "daylight" else (52 if lighting == "low_light" else 160)
    noise = rng.normal(base_val, 8, (height, width, 3)).clip(0, 255).astype(np.uint8)
    # Add subtle asphalt horizon/road texture
    noise[: int(height * 0.25), :, :] = np.clip(
        noise[: int(height * 0.25), :, :].astype(np.int16) + 25, 0, 255
    ).astype(np.uint8)
    img = Image.fromarray(noise)
    draw = ImageDraw.Draw(img)

    if shadow_strip:
        draw.rectangle([0, int(height * 0.35), int(width * 0.45), height], fill=(40, 42, 45))

    for x1, y1, x2, y2 in pothole_boxes:
        fill_v = (22, 22, 24) if lighting != "low_light" else (12, 12, 14)
        rim_v = (90, 88, 84) if lighting != "low_light" else (42, 42, 40)
        draw.ellipse([x1 - 3, y1 - 3, x2 + 3, y2 + 3], fill=rim_v)
        draw.ellipse([x1, y1, x2, y2], fill=fill_v)

    for x1, y1, x2, y2 in crack_boxes:
        # Draw dense multi-segment crack texture inside the ground-truth box
        steps = 12
        for k in range(steps):
            yy = y1 + int((y2 - y1) * (k / max(1, steps - 1)))
            draw.line([(x1 + 4, yy), (x2 - 4, min(y2, yy + 10))], fill=(25, 25, 25), width=3)
        for k in range(0, steps, 2):
            xx = x1 + int((x2 - x1) * (k / max(1, steps - 1)))
            draw.line([(xx, y1 + 4), (min(x2, xx + 12), y2 - 4)], fill=(30, 30, 30), width=2)

    if blur:
        img = img.filter(ImageFilter.GaussianBlur(radius=3.2))
    return img


def create_sample_dataset(output_dir: Path, seed: int = 42) -> Dict[str, Any]:
    """Create a deterministic, explicitly labeled synthetic sample dataset for dev & tests.

    NOTE: This fixture is synthetic and must NEVER be presented as real-world accuracy evidence.
    """
    output_dir = Path(output_dir)
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    # 18 images across 9 location groups (2 frames per group) so group-based splitting
    # keeps related frames in the same split without leakage.
    specs = [
        ("loc_01_a.jpg", "loc_01", (640, 480), [[220, 260, 380, 360]], [], "daylight", False, False),
        ("loc_01_b.jpg", "loc_01", (640, 480), [[260, 280, 410, 370]], [], "daylight", False, False),
        ("loc_02_a.jpg", "loc_02", (640, 480), [], [[120, 240, 520, 430]], "daylight", False, False),
        ("loc_02_b.jpg", "loc_02", (640, 480), [], [[90, 250, 540, 440]], "daylight", False, False),
        ("loc_03_a.jpg", "loc_03", (640, 480), [[160, 270, 290, 350]], [[360, 250, 580, 420]], "daylight", False, False),
        ("loc_03_b.jpg", "loc_03", (640, 480), [], [], "daylight", False, False),  # clean negative
        ("loc_04_a.jpg", "loc_04", (640, 480), [[250, 260, 390, 355]], [], "low_light", False, False),
        ("loc_04_b.jpg", "loc_04", (640, 480), [], [[140, 260, 500, 420]], "low_light", False, False),
        ("loc_05_a.jpg", "loc_05", (640, 480), [[210, 270, 350, 365]], [], "daylight", True, False),
        ("loc_05_b.jpg", "loc_05", (640, 480), [], [], "daylight", True, False),
        ("loc_06_a.jpg", "loc_06", (320, 240), [[110, 130, 190, 185]], [], "daylight", False, False),  # low_res
        ("loc_06_b.jpg", "loc_06", (320, 240), [], [[40, 120, 280, 220]], "daylight", False, False),
        ("loc_07_a.jpg", "loc_07", (640, 480), [[310, 275, 440, 365]], [], "daylight", False, True),  # shadow contrast
        ("loc_07_b.jpg", "loc_07", (640, 480), [], [], "daylight", False, True),  # false-positive shadow challenge
        ("loc_08_a.jpg", "loc_08", (640, 480), [[280, 295, 325, 330]], [], "daylight", False, False),  # small pothole
        ("loc_08_b.jpg", "loc_08", (640, 480), [[190, 250, 420, 410]], [], "daylight", False, False),  # large pothole
        ("loc_09_a.jpg", "loc_09", (640, 480), [[240, 265, 390, 360]], [], "daylight", False, False),
        ("loc_09_b.jpg", "loc_09", (640, 480), [], [[100, 245, 520, 435]], "daylight", False, False),
    ]

    records: List[Dict[str, Any]] = []
    for idx, (fname, grp, (w, h), ph_boxes, cr_boxes, light, is_blur, shadow) in enumerate(specs):
        img = _render_road_scene(
            seed=seed + idx,
            width=w,
            height=h,
            pothole_boxes=ph_boxes,
            crack_boxes=cr_boxes,
            lighting=light,
            blur=is_blur,
            shadow_strip=shadow,
        )
        out_path = images_dir / fname
        img.save(out_path, "JPEG", quality=92)
        anns = []
        for b in ph_boxes:
            anns.append(make_annotation("pothole", b, raw_class="pothole"))
        for b in cr_boxes:
            anns.append(make_annotation("road_crack", b, raw_class="road_crack"))

        records.append(
            asdict(
                ImageRecord(
                    image_id=Path(fname).stem,
                    file_name=fname,
                    rel_path=f"images/{fname}",
                    width=w,
                    height=h,
                    md5=compute_md5(out_path),
                    group_id=grp,
                    conditions=derive_image_conditions(out_path),
                    annotations=anns,
                )
            )
        )

    split_policy = assign_group_splits(
        records, ratios={"train": 0.5, "val": 0.2, "test": 0.3}, seed=seed, preserve_locked_test=False
    )
    meta = DatasetMetadata(
        dataset_id="sample_road_hazards",
        name="SafeRoute Synthetic Road-Hazard Sample Fixture",
        version="1.0.0-sample",
        source_url="local://datasets/sample_road_hazards",
        license="MIT (Repository Synthetic Sample Fixture)",
        permitted_use="Software testing, pipeline verification, and schema demonstration only; NOT real-world accuracy evidence.",
        download_date=datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        annotation_format="saferoute_json",
        classes=["pothole", "road_crack"],
        is_synthetic_sample=True,
        notes=(
            "Explicitly synthetic development fixture covering daylight, low_light, blurry, "
            "low_res, shadow contrast, small/large hazards, and clean negative road scenes."
        ),
    )
    manifest = {
        "metadata": asdict(meta),
        "split_policy": split_policy,
        "images": records,
    }
    save_manifest(output_dir, manifest)
    return manifest
