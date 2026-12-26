"""End-to-end evaluation pipeline: plan, generate, judge, grade, report."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from sira.data.benchmark import load_benchmark
from sira.evaluation.protocol import EvaluationProtocol
from sira.evaluation.runner import EvaluationRunner

STAGES = ("plan", "generate", "judge", "grade", "report", "all")


class EvaluationPipeline:
    """Config-driven SIRA evaluation entry point."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.dataset = load_benchmark(config.get("data_root", "data/SIRA-Bench"))
        self.protocol = EvaluationProtocol(dict(config.get("protocol", {})))
        evaluation = dict(config.get("evaluation", {}))
        evaluation["grading"] = config.get("grading", {})
        evaluation["judge_api"] = config.get("judge") or {}
        self.runner = EvaluationRunner(
            self.dataset,
            self.protocol,
            config.get("output_root", "runs/eval"),
            evaluation,
        )

    def models(self, model_names: list[str] | None = None) -> list[dict[str, Any]]:
        """Return configured models, optionally filtered by name."""
        models = list(self.config.get("models", []))
        if not model_names:
            return models
        selected = set(model_names)
        models = [model for model in models if str(model.get("name")) in selected]
        if len(models) != len(selected):
            raise ValueError("one or more model names are not configured")
        return models

    def run(self, stage: str = "all", model_names: list[str] | None = None) -> dict[str, Any]:
        """Run one stage or the complete evaluation."""
        if stage not in STAGES:
            raise ValueError(f"unknown evaluation stage: {stage}")
        models = self.models(model_names)
        result: dict[str, Any] = {}
        if stage in ("plan", "all"):
            result["plan"] = self.runner.plan()
        if stage in ("generate", "all"):
            result["generation"] = self.runner.generate(models)
        if stage in ("judge", "all"):
            judge = self.config.get("judge")
            if not judge:
                raise ValueError("judge stage requires a judge configuration")
            result["judge"] = self.runner.judge(judge, [str(model.get("name")) for model in models] or None)
        if stage in ("grade", "all"):
            result["grading"] = self.runner.grade()
        if stage in ("report", "all"):
            result["report"] = self.runner.report(models)
        return result


def runner_from_run_dir(run_dir: str | Path, data_root: str | Path | None = None,
                        judge_api: dict[str, Any] | None = None) -> EvaluationRunner:
    """Rebuild a runner for an existing run directory (offline re-grade and report)."""
    from sira.utils.io import read_json

    root = Path(run_dir)
    meta_path = root / "run_meta.json"
    meta = read_json(meta_path) if meta_path.is_file() else {}
    dataset = load_benchmark(data_root or meta.get("dataset", "data/SIRA-Bench"))
    protocol = EvaluationProtocol(dict(meta.get("protocol_config") or {}))
    config = {
        "grading": meta.get("grading", {}),
        "allow_json_repair": bool(meta.get("allow_json_repair", True)),
        "judge_api": judge_api if judge_api is not None else meta.get("judge_api"),
        "max_attempts": int(meta.get("max_attempts", 3)),
        "retry_network_errors": bool(meta.get("retry_network_errors", True)),
    }
    return EvaluationRunner(dataset, protocol, root, config)
