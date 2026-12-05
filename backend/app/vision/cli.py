"""Command-line interface for dataset validation, preparation, inference, evaluation, comparison, and reporting."""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import List, Optional

from .. import config
from .dataset import (
    DatasetMetadata,
    assign_group_splits,
    compute_dataset_stats,
    create_sample_dataset,
    import_external_dataset,
    load_manifest,
    save_manifest,
    validate_manifest,
)
from .experiments import (
    build_research_markdown_report,
    compare_models_on_dataset,
    compare_runs,
    load_run,
    run_evaluation,
)
from .models import get_detector
from .task_factory import generate_visual_qa_tasks, run_vqa_evaluation


def _default_dataset_dir(dataset_id: str) -> Path:
    return config.DATASETS_DIR / dataset_id


def cmd_validate_dataset(args: argparse.Namespace) -> int:
    ddir = Path(args.dataset_dir) if args.dataset_dir else _default_dataset_dir(args.dataset_id)
    manifest = load_manifest(ddir)
    report = validate_manifest(manifest, ddir)
    stats = compute_dataset_stats(manifest)
    print(json.dumps({"validation": report, "statistics": stats}, indent=2))
    return 0 if report["valid"] else 1


def cmd_prepare_dataset(args: argparse.Namespace) -> int:
    ddir = Path(args.output_dir) if args.output_dir else _default_dataset_dir(args.dataset_id)
    if args.sample:
        manifest = create_sample_dataset(ddir, seed=args.seed)
        stats = compute_dataset_stats(manifest)
        print(json.dumps({"status": "sample_dataset_created", "dataset_dir": str(ddir), "statistics": stats}, indent=2))
        return 0

    if args.source_dir:
        if not args.license or not args.permitted_use:
            raise SystemExit("Error: --license and --permitted-use are required when importing an external dataset.")
        meta = DatasetMetadata(
            dataset_id=args.dataset_id,
            name=args.name or args.dataset_id,
            version=args.version,
            source_url=args.source_url or "local://manual-import",
            license=args.license,
            permitted_use=args.permitted_use,
            download_date=args.download_date,
            annotation_format=args.format,
            classes=args.classes or [],
            is_synthetic_sample=False,
        )
        manifest = import_external_dataset(
            source_dir=Path(args.source_dir),
            output_dir=ddir,
            annotation_format=args.format,
            metadata=meta,
            collapse_cracks=args.collapse_cracks,
            group_csv=Path(args.group_csv) if args.group_csv else None,
            split_ratios={"train": args.train_ratio, "val": args.val_ratio, "test": args.test_ratio},
            seed=args.seed,
            coco_json_path=Path(args.coco_json) if args.coco_json else None,
            yolo_classes=args.yolo_classes,
        )
        stats = compute_dataset_stats(manifest)
        print(json.dumps({"status": "imported", "dataset_dir": str(ddir), "statistics": stats}, indent=2))
        return 0

    # Re-split existing manifest while preserving locked test set unless --unlock-test
    manifest = load_manifest(ddir)
    policy = assign_group_splits(
        manifest["images"],
        ratios={"train": args.train_ratio, "val": args.val_ratio, "test": args.test_ratio},
        seed=args.seed,
        preserve_locked_test=not args.unlock_test,
    )
    manifest["split_policy"] = policy
    save_manifest(ddir, manifest)
    print(json.dumps({"status": "splits_prepared", "split_policy": policy}, indent=2))
    return 0


def cmd_infer(args: argparse.Namespace) -> int:
    kwargs = {"confidence_threshold": args.conf}
    if args.weights:
        kwargs["weights_path"] = args.weights
    if args.imgsz:
        kwargs["input_size"] = args.imgsz
    det = get_detector(args.model, **kwargs)
    meta = det.metadata()

    if args.image:
        res = det.predict_image_path(Path(args.image), conf_threshold=args.conf, collapse_cracks=args.collapse_cracks)
        print(json.dumps({"model": asdict(meta), "result": res}, indent=2))
        return 0 if res.get("available", True) else 1

    ddir = Path(args.dataset_dir) if args.dataset_dir else _default_dataset_dir(args.dataset_id)
    manifest = load_manifest(ddir)
    records = [r for r in manifest["images"] if r.get("split") == args.split]
    out = det.predict_dataset(records, ddir, conf_threshold=args.conf, collapse_cracks=args.collapse_cracks)
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "predictions_by_image"}, indent=2))
    return 0 if out.get("available") else 1


def cmd_evaluate(args: argparse.Namespace) -> int:
    ddir = Path(args.dataset_dir) if args.dataset_dir else _default_dataset_dir(args.dataset_id)
    kwargs = {"confidence_threshold": args.conf}
    if args.weights:
        kwargs["weights_path"] = args.weights
    if args.imgsz:
        kwargs["input_size"] = args.imgsz
    det = get_detector(args.model, **kwargs)
    run = run_evaluation(
        dataset_dir=ddir,
        evidence_dir=Path(args.evidence_dir),
        detector=det,
        split=args.split,
        iou_threshold=args.iou,
        conf_threshold=args.conf,
        collapse_cracks=args.collapse_cracks,
        render_visualizations=not args.no_vis,
    )
    summary = {
        "run_id": run["run_id"],
        "status": run["status"],
        "unavailable_reason": run.get("unavailable_reason"),
        "metrics": run.get("metrics"),
        "runtime": run.get("runtime"),
        "output_locations": run.get("output_locations"),
    }
    print(json.dumps(summary, indent=2))
    return 0 if run["status"] == "completed" else 2


def cmd_compare(args: argparse.Namespace) -> int:
    ev_dir = Path(args.evidence_dir)
    ddir = Path(args.dataset_dir) if args.dataset_dir else _default_dataset_dir(args.dataset_id)
    if args.run_ids:
        cmp_out = compare_runs(ev_dir, run_ids=args.run_ids, dataset_dir=ddir)
    else:
        specs = []
        for mid in args.models:
            kw = {}
            if mid == "yolo_road_hazard" and args.weights:
                kw["weights_path"] = args.weights
            specs.append({"model_id": mid, "kwargs": kw})
        cmp_out = compare_models_on_dataset(
            dataset_dir=ddir,
            evidence_dir=ev_dir,
            model_specs=specs,
            split=args.split,
            iou_threshold=args.iou,
            collapse_cracks=args.collapse_cracks,
        )
    print(json.dumps(cmp_out, indent=2))
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    ev_dir = Path(args.evidence_dir)
    run_data = load_run(ev_dir, args.run_id)
    ddir = Path(args.dataset_dir) if args.dataset_dir else _default_dataset_dir(run_data["dataset"]["dataset_id"])
    manifest = load_manifest(ddir)
    stats = compute_dataset_stats(manifest)
    cmp_out = compare_runs(ev_dir, dataset_dir=ddir)
    md = build_research_markdown_report(run_data, stats, comparison=cmp_out)
    out_path = Path(args.out) if args.out else ev_dir / "reports" / f"report_{args.run_id}.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(md, encoding="utf-8")
    print(json.dumps({"report_path": str(out_path)}, indent=2))
    return 0


def cmd_generate_tasks(args: argparse.Namespace) -> int:
    ddir = Path(args.dataset_dir) if args.dataset_dir else _default_dataset_dir(args.dataset_id)
    payload = generate_visual_qa_tasks(ddir, split=args.split, save=True)
    print(json.dumps({k: v for k, v in payload.items() if k != "tasks"}, indent=2))
    return 0


def cmd_eval_vqa(args: argparse.Namespace) -> int:
    ddir = Path(args.dataset_dir) if args.dataset_dir else _default_dataset_dir(args.dataset_id)
    res = run_vqa_evaluation(
        dataset_dir=ddir,
        evidence_dir=Path(args.evidence_dir),
        evaluator_id=args.evaluator,
        split=args.split,
        max_tasks=args.max_tasks,
        conf_threshold=args.conf,
    )
    print(json.dumps({k: v for k, v in res.items() if k not in {"sample_results", "failures"}}, indent=2))
    return 0 if res.get("status") == "completed" else 2


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="SafeRoute Track 2 Visual AI Evaluation CLI")
    sub = ap.add_subparsers(dest="command", required=True)

    # 1. validate-dataset
    p_val = sub.add_parser("validate-dataset", help="Validate dataset files, annotations, duplicates, and splits")
    p_val.add_argument("--dataset-id", default=config.DEFAULT_DATASET_ID)
    p_val.add_argument("--dataset-dir", default=None)
    p_val.set_defaults(func=cmd_validate_dataset)

    # 2. prepare-dataset
    p_prep = sub.add_parser("prepare-dataset", help="Create sample dataset, import external annotations, or prepare splits")
    p_prep.add_argument("--dataset-id", default=config.DEFAULT_DATASET_ID)
    p_prep.add_argument("--output-dir", default=None)
    p_prep.add_argument("--sample", action="store_true", help="Create deterministic synthetic sample fixture")
    p_prep.add_argument("--source-dir", default=None, help="External dataset root to import")
    p_prep.add_argument("--format", default="yolo", choices=["yolo", "coco", "pascal_voc", "rdd2022_voc"])
    p_prep.add_argument("--coco-json", default=None)
    p_prep.add_argument("--yolo-classes", nargs="*", default=None)
    p_prep.add_argument("--classes", nargs="*", default=None)
    p_prep.add_argument("--name", default=None)
    p_prep.add_argument("--version", default="1.0.0")
    p_prep.add_argument("--source-url", default="")
    p_prep.add_argument("--license", default="")
    p_prep.add_argument("--permitted-use", default="")
    p_prep.add_argument("--download-date", default="2026-12-04")
    p_prep.add_argument("--group-csv", default=None)
    p_prep.add_argument("--collapse-cracks", action="store_true")
    p_prep.add_argument("--train-ratio", type=float, default=0.6)
    p_prep.add_argument("--val-ratio", type=float, default=0.2)
    p_prep.add_argument("--test-ratio", type=float, default=0.2)
    p_prep.add_argument("--seed", type=int, default=42)
    p_prep.add_argument("--unlock-test", action="store_true")
    p_prep.set_defaults(func=cmd_prepare_dataset)

    # 3. infer
    p_inf = sub.add_parser("infer", help="Run model inference on a single image or dataset split")
    p_inf.add_argument("--model", default="opencv_heuristic")
    p_inf.add_argument("--weights", default=None)
    p_inf.add_argument("--imgsz", type=int, default=640)
    p_inf.add_argument("--conf", type=float, default=0.35)
    p_inf.add_argument("--image", default=None)
    p_inf.add_argument("--dataset-id", default=config.DEFAULT_DATASET_ID)
    p_inf.add_argument("--dataset-dir", default=None)
    p_inf.add_argument("--split", default="test")
    p_inf.add_argument("--collapse-cracks", action="store_true")
    p_inf.add_argument("--out", default=None)
    p_inf.set_defaults(func=cmd_infer)

    # 4. evaluate
    p_ev = sub.add_parser("evaluate", help="Evaluate a detector against ground truth and save reproducible evidence")
    p_ev.add_argument("--model", default="opencv_heuristic")
    p_ev.add_argument("--weights", default=None)
    p_ev.add_argument("--imgsz", type=int, default=640)
    p_ev.add_argument("--conf", type=float, default=0.35)
    p_ev.add_argument("--iou", type=float, default=0.5)
    p_ev.add_argument("--dataset-id", default=config.DEFAULT_DATASET_ID)
    p_ev.add_argument("--dataset-dir", default=None)
    p_ev.add_argument("--split", default="test")
    p_ev.add_argument("--collapse-cracks", action="store_true")
    p_ev.add_argument("--no-vis", action="store_true")
    p_ev.add_argument("--evidence-dir", default=str(config.EVIDENCE_DIR))
    p_ev.set_defaults(func=cmd_evaluate)

    # 5. compare
    p_cmp = sub.add_parser("compare", help="Compare existing runs or evaluate multiple models on the same test set")
    p_cmp.add_argument("--run-ids", nargs="*", default=None)
    p_cmp.add_argument("--models", nargs="*", default=["opencv_heuristic", "yolo_road_hazard"])
    p_cmp.add_argument("--weights", default=None)
    p_cmp.add_argument("--iou", type=float, default=0.5)
    p_cmp.add_argument("--dataset-id", default=config.DEFAULT_DATASET_ID)
    p_cmp.add_argument("--dataset-dir", default=None)
    p_cmp.add_argument("--split", default="test")
    p_cmp.add_argument("--collapse-cracks", action="store_true")
    p_cmp.add_argument("--evidence-dir", default=str(config.EVIDENCE_DIR))
    p_cmp.set_defaults(func=cmd_compare)

    # 6. report
    p_rep = sub.add_parser("report", help="Generate a research-style Markdown evaluation report")
    p_rep.add_argument("--run-id", required=True)
    p_rep.add_argument("--dataset-dir", default=None)
    p_rep.add_argument("--evidence-dir", default=str(config.EVIDENCE_DIR))
    p_rep.add_argument("--out", default=None)
    p_rep.set_defaults(func=cmd_report)

    # 7. generate-tasks (Visual Task Factory)
    p_gt = sub.add_parser("generate-tasks", help="Generate verifiable Visual QA tasks from dataset annotations")
    p_gt.add_argument("--dataset-id", default=config.DEFAULT_DATASET_ID)
    p_gt.add_argument("--dataset-dir", default=None)
    p_gt.add_argument("--split", default="test")
    p_gt.set_defaults(func=cmd_generate_tasks)

    # 8. eval-vqa (Visual Task Factory benchmark)
    p_evq = sub.add_parser("eval-vqa", help="Evaluate detector or VLM on generated Visual QA tasks")
    p_evq.add_argument("--evaluator", default="yolo_road_hazard")
    p_evq.add_argument("--dataset-id", default=config.DEFAULT_DATASET_ID)
    p_evq.add_argument("--dataset-dir", default=None)
    p_evq.add_argument("--split", default="test")
    p_evq.add_argument("--max-tasks", type=int, default=None)
    p_evq.add_argument("--conf", type=float, default=0.25)
    p_evq.add_argument("--evidence-dir", default=str(config.EVIDENCE_DIR))
    p_evq.set_defaults(func=cmd_eval_vqa)

    return ap


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
