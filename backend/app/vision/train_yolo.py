"""Reproducible CPU/GPU YOLO training helper using only train/val splits.

Strictly excludes the locked `test` split from training and validation to prevent
data leakage. Exports SafeRoute's canonical `dataset_manifest.json` train/val splits
into YOLO format and fine-tunes a lightweight YOLO detector (e.g., yolov8n.pt).
"""
from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path
from typing import Dict, List

import yaml

from .. import config
from .dataset import load_manifest, validate_manifest, xyxy_to_yolo


def export_train_val_to_yolo(
    dataset_dir: Path,
    export_dir: Path,
) -> Dict[str, object]:
    """Export only `train` and `val` splits from dataset_manifest.json into YOLO layout."""
    manifest = load_manifest(dataset_dir)
    validation = validate_manifest(manifest, dataset_dir)
    if not validation["valid"]:
        raise ValueError(f"Dataset validation failed: {validation['errors']}")

    classes: List[str] = list(manifest["metadata"]["classes"])
    cls_to_id = {c: idx for idx, c in enumerate(classes)}

    if export_dir.exists():
        shutil.rmtree(export_dir)

    counts = {"train": 0, "val": 0, "excluded_test": 0}
    for rec in manifest["images"]:
        split = rec.get("split")
        if split not in {"train", "val"}:
            if split == "test":
                counts["excluded_test"] += 1
            continue
        counts[split] += 1

        img_out_dir = export_dir / "images" / split
        lbl_out_dir = export_dir / "labels" / split
        img_out_dir.mkdir(parents=True, exist_ok=True)
        lbl_out_dir.mkdir(parents=True, exist_ok=True)

        src_img = dataset_dir / rec["rel_path"]
        dst_img = img_out_dir / rec["file_name"]
        try:
            os.link(src_img, dst_img)
        except OSError:
            shutil.copy2(src_img, dst_img)

        w, h = int(rec["width"]), int(rec["height"])
        lines: List[str] = []
        for ann in rec.get("annotations", []):
            cname = ann["class_name"]
            if cname not in cls_to_id:
                continue
            cx, cy, bw, bh = xyxy_to_yolo(ann["bbox_xyxy"], w, h)
            lines.append(f"{cls_to_id[cname]} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

        lbl_path = lbl_out_dir / f"{Path(rec['file_name']).stem}.txt"
        lbl_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    data_yaml = {
        "path": str(export_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {idx: name for idx, name in enumerate(classes)},
    }
    yaml_path = export_dir / "data.yaml"
    yaml_path.write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")
    return {"data_yaml": yaml_path, "classes": classes, "counts": counts}


def train_yolo(
    dataset_id: str,
    base_model: str = "yolov8n.pt",
    epochs: int = 8,
    imgsz: int = 416,
    batch: int = 16,
    device: str = "cpu",
    seed: int = 42,
) -> Path:
    from ultralytics import YOLO  # type: ignore

    dataset_dir = config.DATASETS_DIR / dataset_id
    export_dir = config.BASE_DIR / "runs_train" / f"{dataset_id}_yolo_export"
    info = export_train_val_to_yolo(dataset_dir, export_dir)
    print(f"[train_yolo] Exported train={info['counts']['train']}, val={info['counts']['val']} "
          f"(strictly excluded test={info['counts']['excluded_test']})")

    project_dir = config.EVIDENCE_DIR / "models"
    run_name = f"{dataset_id}_yolov8n"
    model = YOLO(base_model)
    model.train(
        data=str(info["data_yaml"]),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        seed=seed,
        project=str(project_dir),
        name=run_name,
        exist_ok=True,
        workers=0,
        verbose=True,
    )
    best_pt = project_dir / run_name / "weights" / "best.pt"
    if not best_pt.exists():
        raise FileNotFoundError(f"Training completed but {best_pt} not found")
    canonical = project_dir / "best.pt"
    shutil.copy2(best_pt, canonical)
    print(f"[train_yolo] Saved best weights to {best_pt} and {canonical}")
    return best_pt


def main() -> int:
    ap = argparse.ArgumentParser(description="Fine-tune YOLOv8 on SafeRoute train/val splits")
    ap.add_argument("--dataset-id", default="zenodo_road_damage")
    ap.add_argument("--base-model", default="yolov8n.pt")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--imgsz", type=int, default=416)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    train_yolo(
        dataset_id=args.dataset_id,
        base_model=args.base_model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
