"""Visual Task Factory: automated generation of verifiable Visual QA tasks and VLM/detector evaluation.

Aligns SafeRoute with Track 2 ("Visual Task Factory") by programmatically producing:
1. Visual questions grounded in synthetic or real annotated road-hazard images.
2. Independent, deterministic reference answers derived strictly from ground-truth
   bounding-box geometry and pixel metadata (never from any evaluated model).
3. Unified evaluation across classical CV baselines, trained object detectors (YOLO),
   and frontier multimodal models (Gemini / OpenAI-compatible VLMs when API keys exist).
"""
from __future__ import annotations

import base64
import json
import os
import re
import time
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import httpx

from .dataset import load_manifest, validate_manifest
from .models import BaseHazardDetector, get_detector


def _norm_answer(val: str) -> str:
    txt = str(val).strip().lower()
    txt = re.sub(r"[^a-z0-9_\-\s]", " ", txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt


def _quadrant(bbox_xyxy: Sequence[float], width: int, height: int) -> Optional[str]:
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    # Avoid ambiguous answers right on the center crosshairs (within 5% margin)
    if abs(cx - width / 2.0) < 0.05 * width or abs(cy - height / 2.0) < 0.05 * height:
        return None
    vert = "top" if cy < height / 2.0 else "bottom"
    horiz = "left" if cx < width / 2.0 else "right"
    return f"{vert}-{horiz}"


def generate_visual_qa_tasks(
    dataset_dir: Path,
    split: Optional[str] = "test",
    save: bool = True,
) -> Dict[str, Any]:
    """Generate verifiable Visual QA tasks from a validated dataset manifest."""
    manifest = load_manifest(dataset_dir)
    val = validate_manifest(manifest, dataset_dir)
    if not val["valid"]:
        raise ValueError(f"Dataset validation failed: {val['errors']}")

    meta = manifest["metadata"]
    records = [
        r for r in manifest["images"] if (split is None or r.get("split") == split)
    ]

    tasks: List[Dict[str, Any]] = []
    type_counts: Counter = Counter()

    for rec in records:
        img_id = rec["image_id"]
        w, h = int(rec["width"]), int(rec["height"])
        anns = rec.get("annotations", [])
        conds = rec.get("conditions", {})

        # 1. Hazard presence (Yes/No)
        has_hazard = len(anns) > 0
        tasks.append(
            {
                "task_id": f"{img_id}__presence",
                "image_id": img_id,
                "rel_path": rec["rel_path"],
                "split": rec.get("split"),
                "task_type": "hazard_presence",
                "question": (
                    "Does this street scene show any road-surface pothole or road crack hazard? "
                    "Answer strictly with 'yes' or 'no'."
                ),
                "choices": ["yes", "no"],
                "reference_answer": "yes" if has_hazard else "no",
                "verification_rule": "exact_choice",
                "ground_truth_evidence": {
                    "annotation_count": len(anns),
                    "classes_present": sorted({a["class_name"] for a in anns}),
                },
                "conditions": conds,
            }
        )
        type_counts["hazard_presence"] += 1

        # 2. Hazard counting (pothole count; plus road_crack count if cracks exist)
        pothole_cnt = sum(1 for a in anns if a["class_name"] == "pothole")
        tasks.append(
            {
                "task_id": f"{img_id}__count_pothole",
                "image_id": img_id,
                "rel_path": rec["rel_path"],
                "split": rec.get("split"),
                "task_type": "hazard_counting",
                "target_class": "pothole",
                "question": (
                    "How many distinct pothole hazards are visible in this street image? "
                    "Answer with a single non-negative integer (e.g., 0, 1, 2)."
                ),
                "choices": None,
                "reference_answer": str(pothole_cnt),
                "verification_rule": "integer_match",
                "ground_truth_evidence": {
                    "target_class": "pothole",
                    "bboxes": [a["bbox_xyxy"] for a in anns if a["class_name"] == "pothole"],
                },
                "conditions": conds,
            }
        )
        type_counts["hazard_counting"] += 1

        # 3. Dominant hazard class by pixel area
        area_by_cls: Dict[str, float] = defaultdict(float)
        for a in anns:
            area_by_cls[a["class_name"]] += float(a.get("area_px", 0.0))
        if not anns:
            dom_ans = "none"
            dom_ok = True
        elif len(area_by_cls) == 1:
            dom_ans = next(iter(area_by_cls.keys()))
            dom_ok = True
        else:
            ranked = sorted(area_by_cls.items(), key=lambda kv: kv[1], reverse=True)
            dom_ok = ranked[0][1] >= 1.25 * ranked[1][1]
            dom_ans = ranked[0][0]
        if dom_ok and dom_ans in {"pothole", "road_crack", "none"}:
            tasks.append(
                {
                    "task_id": f"{img_id}__dominant_type",
                    "image_id": img_id,
                    "rel_path": rec["rel_path"],
                    "split": rec.get("split"),
                    "task_type": "dominant_hazard_type",
                    "question": (
                        "Which road-surface hazard category occupies the largest area in this image? "
                        "Choose strictly one of: pothole, road_crack, none."
                    ),
                    "choices": ["pothole", "road_crack", "none"],
                    "reference_answer": dom_ans,
                    "verification_rule": "exact_choice",
                    "ground_truth_evidence": {
                        "area_px_by_class": {k: round(v, 1) for k, v in area_by_cls.items()},
                    },
                    "conditions": conds,
                }
            )
            type_counts["dominant_hazard_type"] += 1

        # 4. Spatial quadrant localization of the largest hazard (when unambiguous)
        if anns:
            largest = max(anns, key=lambda a: float(a.get("area_px", 0.0)))
            quad = _quadrant(largest["bbox_xyxy"], w, h)
            if quad:
                tasks.append(
                    {
                        "task_id": f"{img_id}__quadrant",
                        "image_id": img_id,
                        "rel_path": rec["rel_path"],
                        "split": rec.get("split"),
                        "task_type": "spatial_quadrant",
                        "question": (
                            f"In which quadrant of the image is the center of the largest "
                            f"{largest['class_name'].replace('_', ' ')} located? "
                            "Choose strictly one of: top-left, top-right, bottom-left, bottom-right."
                        ),
                        "choices": ["top-left", "top-right", "bottom-left", "bottom-right"],
                        "reference_answer": quad,
                        "verification_rule": "exact_choice",
                        "ground_truth_evidence": {
                            "largest_class": largest["class_name"],
                            "bbox_xyxy": largest["bbox_xyxy"],
                            "image_size": [w, h],
                        },
                        "conditions": conds,
                    }
                )
                type_counts["spatial_quadrant"] += 1

    payload = {
        "dataset_id": meta["dataset_id"],
        "dataset_name": meta["name"],
        "is_synthetic_sample": bool(meta.get("is_synthetic_sample", False)),
        "split": split or "all",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_images": len(records),
        "total_tasks": len(tasks),
        "task_type_counts": dict(type_counts),
        "independence_guarantee": (
            "All reference answers are computed deterministically from ground-truth bounding-box "
            "annotations in dataset_manifest.json, completely independent of any evaluated model."
        ),
        "tasks": tasks,
    }
    if save:
        out_path = dataset_dir / "visual_qa_tasks.json"
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def load_visual_qa_tasks(dataset_dir: Path) -> Optional[Dict[str, Any]]:
    p = dataset_dir / "visual_qa_tasks.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def _verify_answer(task: Dict[str, Any], raw_response: str) -> Dict[str, Any]:
    ref = _norm_answer(task["reference_answer"])
    rule = task["verification_rule"]
    txt = _norm_answer(raw_response)
    extracted = txt

    if rule == "integer_match":
        m = re.search(r"\b(\d+)\b", txt)
        extracted = m.group(1) if m else txt
    elif rule == "exact_choice":
        choices = [_norm_answer(c) for c in (task.get("choices") or [])]
        # Prefer exact match or word-boundary match among valid choices
        if txt in choices:
            extracted = txt
        else:
            matched = [c for c in choices if re.search(rf"\b{re.escape(c.replace('-', '[ -]'))}\b", txt)]
            if matched:
                extracted = matched[0]

    return {
        "correct": extracted == ref,
        "extracted_answer": extracted,
        "reference_answer": ref,
    }


def _answer_from_detections(
    task: Dict[str, Any],
    preds: Sequence[Dict[str, Any]],
    width: int,
    height: int,
) -> str:
    ttype = task["task_type"]
    if ttype == "hazard_presence":
        return "yes" if len(preds) > 0 else "no"
    if ttype == "hazard_counting":
        target = task.get("target_class", "pothole")
        return str(sum(1 for p in preds if p["class_name"] == target))
    if ttype == "dominant_hazard_type":
        if not preds:
            return "none"
        area_cls: Dict[str, float] = defaultdict(float)
        for p in preds:
            x1, y1, x2, y2 = p["bbox_xyxy"]
            area_cls[p["class_name"]] += max(0.0, x2 - x1) * max(0.0, y2 - y1)
        return max(area_cls.items(), key=lambda kv: kv[1])[0]
    if ttype == "spatial_quadrant":
        if not preds:
            return "none"
        largest = max(
            preds,
            key=lambda p: max(0.0, p["bbox_xyxy"][2] - p["bbox_xyxy"][0])
            * max(0.0, p["bbox_xyxy"][3] - p["bbox_xyxy"][1]),
        )
        return _quadrant(largest["bbox_xyxy"], width, height) or "center"
    return "unknown"


def _query_gemini_vlm(
    image_path: Path,
    question: str,
    api_key: str,
    model_name: str = "gemini-2.5-flash",
) -> str:
    b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
    body = {
        "contents": [
            {
                "parts": [
                    {"text": question},
                    {"inline_data": {"mime_type": "image/jpeg", "data": b64}},
                ]
            }
        ],
        "generationConfig": {"temperature": 0.0, "maxOutputTokens": 32},
    }
    r = httpx.post(url, params={"key": api_key}, json=body, timeout=30.0)
    r.raise_for_status()
    data = r.json()
    return data["candidates"][0]["content"]["parts"][0]["text"].strip()


def _query_openai_vlm(
    image_path: Path,
    question: str,
    api_key: str,
    base_url: str,
    model_name: str,
) -> str:
    b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}"}
    body = {
        "model": model_name,
        "temperature": 0.0,
        "max_tokens": 32,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": question},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                ],
            }
        ],
    }
    r = httpx.post(url, headers=headers, json=body, timeout=30.0)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"].strip()


def list_vqa_evaluators() -> List[Dict[str, Any]]:
    gemini_key = bool(os.getenv("GEMINI_API_KEY"))
    openai_key = bool(os.getenv("VLM_API_KEY") or os.getenv("OPENAI_API_KEY"))
    evaluators: List[Dict[str, Any]] = []
    for mid in ("opencv_heuristic", "yolo_road_hazard"):
        meta = get_detector(mid).metadata()
        evaluators.append(
            {
                "evaluator_id": mid,
                "name": f"{meta.name} (VQA Adapter)",
                "kind": meta.model_type,
                "available": meta.available,
                "unavailable_reason": meta.unavailable_reason,
            }
        )
    evaluators.append(
        {
            "evaluator_id": "vlm_gemini",
            "name": f"Gemini Multimodal VLM ({os.getenv('GEMINI_VLM_MODEL', 'gemini-2.5-flash')})",
            "kind": "frontier_vlm",
            "available": gemini_key,
            "unavailable_reason": None if gemini_key else "Set GEMINI_API_KEY to evaluate Gemini Vision.",
        }
    )
    evaluators.append(
        {
            "evaluator_id": "vlm_openai",
            "name": f"OpenAI-Compatible VLM ({os.getenv('VLM_MODEL', 'gpt-4o-mini')})",
            "kind": "frontier_vlm",
            "available": openai_key,
            "unavailable_reason": None if openai_key else "Set VLM_API_KEY / OPENAI_API_KEY to evaluate OpenAI-compatible VLM.",
        }
    )
    return evaluators


def run_vqa_evaluation(
    dataset_dir: Path,
    evidence_dir: Path,
    evaluator_id: str,
    tasks_payload: Optional[Dict[str, Any]] = None,
    split: Optional[str] = "test",
    max_tasks: Optional[int] = None,
    conf_threshold: float = 0.25,
) -> Dict[str, Any]:
    """Evaluate a detector-VQA adapter or multimodal VLM on generated Visual QA tasks."""
    if tasks_payload is None:
        tasks_payload = load_visual_qa_tasks(dataset_dir)
        if tasks_payload is None or (split and tasks_payload.get("split") != split):
            tasks_payload = generate_visual_qa_tasks(dataset_dir, split=split, save=True)

    manifest = load_manifest(dataset_dir)
    rec_by_id = {r["image_id"]: r for r in manifest["images"]}
    tasks = tasks_payload["tasks"][:max_tasks] if max_tasks else tasks_payload["tasks"]

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + f"_{evaluator_id}_{uuid.uuid4().hex[:6]}"
    ev_info = next((e for e in list_vqa_evaluators() if e["evaluator_id"] == evaluator_id), None)
    if ev_info is None:
        raise ValueError(f"Unknown VQA evaluator '{evaluator_id}'")

    if not ev_info["available"]:
        out = {
            "run_id": run_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "status": "unavailable",
            "unavailable_reason": ev_info["unavailable_reason"],
            "evaluator": ev_info,
            "dataset_id": tasks_payload["dataset_id"],
            "split": tasks_payload["split"],
            "total_tasks": len(tasks),
            "accuracy": None,
            "per_task_type": {},
            "failures": [],
        }
        vqa_dir = Path(evidence_dir) / "vqa_runs"
        vqa_dir.mkdir(parents=True, exist_ok=True)
        (vqa_dir / f"{run_id}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        return out

    # Cache detector predictions per image so multiple questions on the same image don't re-run inference
    detector: Optional[BaseHazardDetector] = None
    det_cache: Dict[str, Sequence[Dict[str, Any]]] = {}
    if evaluator_id in {"opencv_heuristic", "yolo_road_hazard"}:
        detector = get_detector(evaluator_id, confidence_threshold=conf_threshold)

    results: List[Dict[str, Any]] = []
    by_type: Dict[str, List[bool]] = defaultdict(list)
    by_light: Dict[str, List[bool]] = defaultdict(list)
    total_ms = 0.0

    for t in tasks:
        img_id = t["image_id"]
        rec = rec_by_id[img_id]
        img_path = dataset_dir / rec["rel_path"]

        t0 = time.perf_counter()
        if detector is not None:
            if img_id not in det_cache:
                pred_out = detector.predict_image_path(img_path, conf_threshold=conf_threshold)
                det_cache[img_id] = pred_out.get("predictions", [])
                total_ms += float(pred_out.get("inference_time_ms", 0.0))
            raw_ans = _answer_from_detections(t, det_cache[img_id], int(rec["width"]), int(rec["height"]))
        elif evaluator_id == "vlm_gemini":
            raw_ans = _query_gemini_vlm(
                img_path,
                t["question"],
                api_key=os.environ["GEMINI_API_KEY"],
                model_name=os.getenv("GEMINI_VLM_MODEL", "gemini-2.5-flash"),
            )
            total_ms += (time.perf_counter() - t0) * 1000.0
        else:
            raw_ans = _query_openai_vlm(
                img_path,
                t["question"],
                api_key=os.getenv("VLM_API_KEY") or os.environ["OPENAI_API_KEY"],
                base_url=os.getenv("VLM_BASE_URL", "https://api.openai.com/v1"),
                model_name=os.getenv("VLM_MODEL", "gpt-4o-mini"),
            )
            total_ms += (time.perf_counter() - t0) * 1000.0

        chk = _verify_answer(t, raw_ans)
        by_type[t["task_type"]].append(chk["correct"])
        light = t.get("conditions", {}).get("lighting", "unknown")
        by_light[light].append(chk["correct"])
        results.append(
            {
                "task_id": t["task_id"],
                "image_id": img_id,
                "task_type": t["task_type"],
                "question": t["question"],
                "reference_answer": chk["reference_answer"],
                "raw_response": raw_ans,
                "extracted_answer": chk["extracted_answer"],
                "correct": chk["correct"],
                "lighting": light,
            }
        )

    correct_total = sum(1 for r in results if r["correct"])
    acc = round(correct_total / len(results), 4) if results else 0.0
    per_type = {
        k: {
            "count": len(vals),
            "correct": sum(1 for v in vals if v),
            "accuracy": round(sum(1 for v in vals if v) / len(vals), 4),
        }
        for k, vals in by_type.items()
    }
    per_light = {
        k: {
            "count": len(vals),
            "correct": sum(1 for v in vals if v),
            "accuracy": round(sum(1 for v in vals if v) / len(vals), 4),
        }
        for k, vals in by_light.items()
    }
    failures = [r for r in results if not r["correct"]][:25]

    out = {
        "run_id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "completed",
        "evaluator": ev_info,
        "dataset_id": tasks_payload["dataset_id"],
        "is_synthetic_sample": tasks_payload["is_synthetic_sample"],
        "split": tasks_payload["split"],
        "total_tasks": len(results),
        "correct_count": correct_total,
        "accuracy": acc,
        "total_inference_ms": round(total_ms, 2),
        "avg_ms_per_task": round(total_ms / len(results), 2) if results else 0.0,
        "per_task_type": per_type,
        "per_lighting": per_light,
        "failures": failures,
        "sample_results": results[:30],
    }
    vqa_dir = Path(evidence_dir) / "vqa_runs"
    vqa_dir.mkdir(parents=True, exist_ok=True)
    (vqa_dir / f"{run_id}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def list_vqa_runs(evidence_dir: Path) -> List[Dict[str, Any]]:
    vqa_dir = Path(evidence_dir) / "vqa_runs"
    if not vqa_dir.exists():
        return []
    runs = []
    for p in sorted(vqa_dir.glob("*.json"), reverse=True):
        try:
            runs.append(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            continue
    runs.sort(key=lambda r: r.get("created_at", ""), reverse=True)
    return runs
