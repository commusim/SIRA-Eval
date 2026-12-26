"""Unified `sira` command-line interface."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

from sira.construction.pipeline import ConstructionPipeline
from sira.data.benchmark import load_benchmark
from sira.data.normalize import normalize_legacy_benchmark
from sira.data.validate import validate_dataset
from sira.evaluation.judge import public_judge_config
from sira.evaluation.legacy import import_answers, import_judge, write_import
from sira.evaluation.pipeline import EvaluationPipeline, runner_from_run_dir
from sira.evaluation.protocol import EvaluationProtocol
from sira.utils.io import read_json, write_json


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML or JSON configuration file."""
    with Path(path).open("r", encoding="utf-8") as stream:
        value = yaml.safe_load(stream) or {}
    if not isinstance(value, dict):
        raise ValueError("configuration must be a mapping")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sira", description="SIRA benchmark construction and evaluation")
    sub = parser.add_subparsers(dest="command", required=True)

    validate = sub.add_parser("validate", help="validate a SIRA-Bench directory")
    validate.add_argument("--data", default="data/SIRA-Bench")
    validate.add_argument("--json", action="store_true")

    normalize = sub.add_parser("normalize", help="convert a legacy benchmark into SIRA-Bench layout")
    normalize.add_argument("--legacy", required=True)
    normalize.add_argument("--output", default="data/SIRA-Bench")

    build = sub.add_parser("build", help="build QA, text variants, image variants, and freeze")
    build.add_argument("--config", default="configs/build.yaml")
    build.add_argument("--stage", default="all", choices=["all", "qa", "image", "freeze"])
    build.add_argument("--limit", type=int, default=None)
    build.add_argument("--workers", type=int, default=1)

    evaluate = sub.add_parser("evaluate", help="run model evaluation")
    evaluate.add_argument("--config", default="configs/evaluate_api.yaml")
    evaluate.add_argument("--stage", default="all",
                          choices=["all", "plan", "generate", "judge", "grade", "report"])
    evaluate.add_argument("--model", action="append", default=[])

    grade = sub.add_parser("grade", help="re-grade an existing run directory offline")
    grade.add_argument("--run-dir", required=True)
    grade.add_argument("--data", default=None)
    grade.add_argument("--judge-api", default=None)

    report = sub.add_parser("report", help="rebuild a report from an existing run directory")
    report.add_argument("--run-dir", required=True)
    report.add_argument("--data", default=None)
    report.add_argument("--judge-api", default=None)

    legacy = sub.add_parser("import-legacy", help="import internal per-item checkpoints")
    legacy.add_argument("--data", default="data/SIRA-Bench")
    legacy.add_argument("--checkpoints", required=True)
    legacy.add_argument("--judge-checkpoints", default=None)
    legacy.add_argument("--judge-api", default=None)
    legacy.add_argument("--output-dir", required=True)
    legacy.add_argument("--model", action="append", default=[])
    legacy.add_argument("--local-model", action="append", default=[],
                        help="model name to mark as a local deployment")
    legacy.add_argument("--model-alias", action="append", default=[],
                        help="rename a model directory, as original=released")
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    args = build_parser().parse_args(argv)
    if args.command == "validate":
        report = validate_dataset(args.data)
        payload = report.to_dict()
        if args.json:
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        else:
            print(f"SIRA-Bench: {args.data}")
            print(f"ok: {report.ok}")
            print(json.dumps(report.stats, ensure_ascii=False, indent=2))
            for error in report.errors:
                print(f"ERROR: {error}")
            for warning in report.warnings:
                print(f"WARNING: {warning}")
        if not report.ok:
            raise SystemExit(1)
        return

    if args.command == "normalize":
        manifest = normalize_legacy_benchmark(args.legacy, args.output)
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return

    if args.command == "build":
        pipeline = ConstructionPipeline(load_config(args.config))
        stages = [args.stage] if args.stage != "all" else ["qa", "image", "freeze"]
        result = pipeline.run(stages=stages, limit=args.limit, workers=args.workers)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return

    if args.command == "evaluate":
        pipeline = EvaluationPipeline(load_config(args.config))
        result = pipeline.run(stage=args.stage, model_names=args.model or None)
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
        return

    if args.command in ("grade", "report"):
        judge_api = load_config(args.judge_api) if args.judge_api else None
        runner = runner_from_run_dir(args.run_dir, args.data, judge_api)
        result = runner.grade() if args.command == "grade" else runner.report()
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
        return

    if args.command == "import-legacy":
        dataset = load_benchmark(args.data)
        protocol = EvaluationProtocol({})
        jobs = {(job.image_id, job.task, job.condition): job
                for case in dataset.iter_cases() for job in protocol.expand(case)}
        aliases = dict(pair.split("=", 1) for pair in args.model_alias)
        answers, source_digests = import_answers(args.checkpoints, jobs, args.model or None, aliases)
        judge_api = load_config(args.judge_api) if args.judge_api else {}
        judge_records: list[dict[str, Any]] = []
        diagnostics: dict[str, Any] = {}
        if args.judge_checkpoints:
            from sira.evaluation.judge import load_judge_prompt

            judge_records, diagnostics = import_judge(
                args.judge_checkpoints, answers, source_digests, jobs, judge_api,
                load_judge_prompt(judge_api.get("prompt")), args.model or None, aliases)
        summary = write_import(args.output_dir, answers, judge_records, diagnostics)
        models = sorted({str(record["model"]) for record in answers})
        local = set(args.local_model or [])
        meta = {
            "dataset": str(Path(args.data).resolve()),
            "protocol": "recognition/verification original; reasoning five conditions",
            "protocol_config": {},
            "include_output_schema": True,
            "items_per_model": len(jobs),
            "planned_per_model": {model: len(jobs) for model in models},
            "max_attempts": 3,
            "retry_network_errors": True,
            "allow_json_repair": True,
            "judge_model": judge_api.get("model") or judge_api.get("name"),
            "judge_api": public_judge_config(judge_api),
            "grading": {},
            "model_info": [{"model": model,
                            "deployment": "local_deployment" if model in local else "api",
                            "api_model": model,
                            "base_url": None,
                            "result_dir": str(Path(args.output_dir).resolve())}
                           for model in models],
            "source": "imported internal run",
        }
        write_json(Path(args.output_dir) / "run_meta.json", meta)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    raise ValueError(f"unknown command: {args.command}")


if __name__ == "__main__":
    main()
