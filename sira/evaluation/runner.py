"""Resumable evaluation runner: plan, generate, judge, grade, and report."""
from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from sira.data.benchmark import BenchmarkDataset
from sira.evaluation import graders
from sira.evaluation.judge import SemanticJudge, answer_digest, build_judge_payload, judge_signature, load_judge_prompt
from sira.evaluation.models import ModelResponse, build_model
from sira.evaluation.protocol import EvaluationProtocol, Job
from sira.evaluation.report import build_report, write_report
from sira.utils.io import append_jsonl, latest_by_key, read_json, read_jsonl, resolve_jsonl, write_json, write_jsonl
from sira.utils.logging import get_logger, progress
from sira.utils.resume import make_signature

RECOVERABLE_TOKENS = ("timed out", "timeout", "connection", "connection reset", "429", "rate limit",
                      "408", "409", "425", "500", "502", "503", "504", "temporarily unavailable")


def _recoverable(message: str) -> bool:
    lowered = str(message).lower()
    return any(token in lowered for token in RECOVERABLE_TOKENS)


class EvaluationRunner:
    """Expand, generate, judge, grade, and report one or more model runs."""

    def __init__(self, dataset: BenchmarkDataset, protocol: EvaluationProtocol,
                 output_root: str | Path, config: dict[str, Any] | None = None) -> None:
        self.dataset = dataset
        self.protocol = protocol
        self.root = Path(output_root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.config = config or {}
        self.logger = get_logger("sira.eval")
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ jobs
    def jobs(self) -> list[Job]:
        return [job for case in self.dataset.iter_cases() for job in self.protocol.expand(case)]

    def jobs_by_key(self) -> dict[tuple[str, str, str], Job]:
        return {(job.image_id, job.task, job.condition): job for job in self.jobs()}

    def plan(self) -> dict[str, Any]:
        """Write the full job plan without calling a model."""
        jobs = self.jobs()
        payload = {
            "dataset": str(getattr(self.dataset, "root", "")),
            "sample_count": len(self.dataset.samples),
            "items": len(jobs),
            "task_counts": {task: sum(job.task == task for job in jobs)
                            for task in ("recognition", "verification", "reasoning")},
            "condition_counts": {
                condition: sum(job.condition == condition for job in jobs)
                for condition in ("original", "full_mismatch", "local_conflict",
                                  "systematic_conflict", "image_variant")},
            "include_output_schema": bool(getattr(self.protocol, "include_output_schema", False)),
            "jobs": [job.to_dict() for job in jobs],
        }
        write_json(self.root / "plan.json", payload)
        return {key: value for key, value in payload.items() if key != "jobs"}

    # ------------------------------------------------------------- generation
    def _signature(self, model_name: str, model_config: dict[str, Any], job: Job) -> str:
        generation = {key: model_config.get(key) for key in
                      ("model", "base_url", "temperature", "top_p", "max_tokens", "reasoning_effort")}
        return make_signature(model_name, job.task_id, job.image_sha256, job.system_prompt,
                              job.payload, generation)

    def _checkpoint_path(self, model_name: str, job: Job) -> Path:
        safe_model = "".join(c if c.isalnum() or c in "._-" else "_" for c in model_name)
        return self.root / "checkpoints" / safe_model / (job.task_id.replace("::", "___") + ".json")

    def _record(self, model_name: str, job: Job, signature: str, response: ModelResponse,
                attempt: int, resumed: bool, model_config: dict[str, Any] | None = None) -> dict[str, Any]:
        """Build one portable answer record: no absolute paths, no endpoints."""
        stream = response.raw.get("stream_info")
        record = {
            "record_id": f"{model_name}::{job.task_id}",
            "model": model_name,
            "image_id": job.image_id,
            "paper_id": job.paper_id,
            "domain": job.domain,
            "form": job.form,
            "task": job.task,
            "condition": job.condition,
            "image": job.image_ref or job.image_path,
            "image_sha256": job.image_sha256,
            "status": response.status,
            "answer": response.text,
            "finish_reason": response.finish_reason,
            "usage": dict(response.usage or {}),
            "http_status": response.raw.get("http_status"),
            "error": response.error,
            "attempt": attempt,
            "resumed": resumed,
            "signature": signature,
        }
        options = {key: (model_config or {}).get(key) for key in
                   ("model", "temperature", "top_p", "max_tokens", "reasoning_effort")
                   if (model_config or {}).get(key) is not None}
        if options:
            record["request_options"] = options
        if isinstance(stream, dict):
            record["stream"] = {key: stream[key] for key in ("stream_timeout_stage", "chunks")
                                if key in stream}
        return record

    def generate(self, model_configs: list[dict[str, Any]]) -> dict[str, Any]:
        """Generate answers for the configured models with signature-based resume."""
        jobs = self.jobs()
        max_attempts = max(1, int(self.config.get("max_attempts", 3)))
        resume = bool(self.config.get("resume", True))
        answers_path = self.root / "answers.jsonl"
        models_summary = []
        for model_config in model_configs:
            model_name = str(model_config.get("name", model_config.get("model", "model")))
            model = build_model(model_config)
            workers = max(1, int(model_config.get("workers", self.config.get("workers", 4))))
            completed = failures = skipped = 0

            def one(job: Job) -> dict[str, Any]:
                signature = self._signature(model_name, model_config, job)
                path = self._checkpoint_path(model_name, job)
                previous = None
                if path.is_file():
                    try:
                        previous = json.loads(path.read_text(encoding="utf-8"))
                    except (ValueError, OSError):
                        previous = None
                if resume and previous and previous.get("signature") == signature:
                    status = str(previous.get("status"))
                    attempt = max(1, int(previous.get("attempt", 1) or 1))
                    reusable = status == "ok" or (status != "ok" and attempt >= max_attempts)
                    if reusable:
                        record = {**previous, "resumed": True}
                        with self._lock:
                            append_jsonl(answers_path, record)
                        return record
                attempt = (max(1, int(previous.get("attempt", 1) or 1)) + 1) if previous else 1
                try:
                    response = model.generate(job.image_path, job.system_prompt, job.payload)
                except Exception as exc:
                    message = str(exc)
                    response = ModelResponse(text="", status="error", error=message,
                                             raw={"recoverable": _recoverable(message)})
                record = self._record(model_name, job, signature, response, attempt, False, model_config)
                with self._lock:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    write_json(path, record)
                    append_jsonl(answers_path, record)
                return record

            with progress(total=len(jobs), desc=f"generate {model_name}") as bar:
                if workers == 1 or str(model_config.get("type", "openai")).lower() in {"local", "transformers", "hf"}:
                    for job in jobs:
                        record = one(job)
                        completed += record["status"] == "ok"
                        failures += record["status"] != "ok"
                        skipped += bool(record.get("resumed"))
                        bar.update(1)
                        bar.set_postfix(ok=completed, failed=failures, resumed=skipped)
                else:
                    with ThreadPoolExecutor(max_workers=workers) as pool:
                        futures = [pool.submit(one, job) for job in jobs]
                        for future in as_completed(futures):
                            record = future.result()
                            completed += record["status"] == "ok"
                            failures += record["status"] != "ok"
                            skipped += bool(record.get("resumed"))
                            bar.update(1)
                            bar.set_postfix(ok=completed, failed=failures, resumed=skipped)
            models_summary.append({"model": model_name, "planned": len(jobs), "ok": completed,
                                   "failed": failures, "resumed": skipped})
        summary = {"models": models_summary, "answers": str(answers_path)}
        write_json(self.root / "generation_summary.json", summary)
        return summary

    # ------------------------------------------------------------------ judge
    def judge(self, judge_config: dict[str, Any], model_names: list[str] | None = None) -> dict[str, Any]:
        """Judge every eligible answer that has no valid signed judge record."""
        jobs = self.jobs_by_key()
        answers = latest_by_key(self.root / "answers.jsonl", "record_id")
        judge_path = self.root / "judge.jsonl"
        existing = latest_by_key(judge_path, "record_id")
        judge = SemanticJudge(judge_config, load_judge_prompt(judge_config.get("prompt")))
        max_attempts = max(1, int(judge_config.get("max_attempts_per_signature", 3)))
        workers = max(1, int(judge_config.get("workers", self.config.get("workers", 4))))
        resume = bool(judge_config.get("resume", self.config.get("resume", True)))
        pending: list[tuple[dict[str, Any], Job, dict[str, Any]]] = []
        for record in answers.values():
            if model_names and str(record.get("model")) not in model_names:
                continue
            job = jobs.get((str(record.get("image_id")), str(record.get("task")), str(record.get("condition"))))
            if job is None or not graders.needs_judge(job):
                continue
            prediction, _ = graders.parse_prediction(record, job, bool(self.config.get("allow_json_repair", True)))
            if str(record.get("status")) != "ok" or prediction is None:
                continue
            payload = build_judge_payload(job, str(prediction.get("answer", "")))
            signature = judge_signature(job, payload, judge.prompt, judge.api_config)
            digest = answer_digest(record)
            prior = existing.get(str(record.get("record_id")))
            if prior and prior.get("answer_digest") == digest and prior.get("signature") == signature:
                attempt = max(1, int(prior.get("attempt", 1) or 1))
                if prior.get("status") == "ok" or (resume and attempt >= max_attempts):
                    continue
            pending.append((record, job, {"prediction": prediction, "attempt": 0}))
        judged = errors = 0

        def one(item: tuple[dict[str, Any], Job, dict[str, Any]]) -> dict[str, Any]:
            record, job, extra = item
            prior = existing.get(str(record.get("record_id")))
            attempt = (max(1, int(prior.get("attempt", 1) or 1)) if prior else 0) + 1
            result = judge.grade(job, {**record, "prediction": extra["prediction"]}, attempt=attempt)
            with self._lock:
                append_jsonl(judge_path, result)
            return result

        with progress(total=len(pending), desc="judge") as bar:
            if workers == 1:
                for item in pending:
                    result = one(item)
                    judged += result["status"] == "ok"
                    errors += result["status"] != "ok"
                    bar.update(1)
            else:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    futures = [pool.submit(one, item) for item in pending]
                    for future in as_completed(futures):
                        result = future.result()
                        judged += result["status"] == "ok"
                        errors += result["status"] != "ok"
                        bar.update(1)
        summary = {"eligible_pending": len(pending), "judged": judged, "judge_errors": errors,
                   "judge_records": str(judge_path)}
        write_json(self.root / "judge_summary.json", summary)
        return summary

    # ------------------------------------------------------------------ grade
    def _valid_judge_record(self, record: dict[str, Any], job: Job,
                            judge_record: dict[str, Any] | None) -> dict[str, Any] | None:
        if not judge_record or judge_record.get("status") != "ok":
            return None
        if judge_record.get("answer_digest") != answer_digest(record):
            return None
        judge_api = self.config.get("judge_api")
        if judge_api:
            prediction, _ = graders.parse_prediction(record, job, bool(self.config.get("allow_json_repair", True)))
            payload = build_judge_payload(job, str((prediction or {}).get("answer", "")))
            prompt = load_judge_prompt(judge_api.get("prompt"))
            if judge_record.get("signature") != judge_signature(job, payload, prompt, judge_api):
                return None
        return judge_record

    def grade(self) -> dict[str, Any]:
        """Grade every answer record and write item-level results."""
        jobs = self.jobs_by_key()
        answers = latest_by_key(self.root / "answers.jsonl", "record_id")
        judge_records = latest_by_key(self.root / "judge.jsonl", "record_id")
        grading = self.config.get("grading", {})
        rows = []
        for record_id, record in sorted(answers.items()):
            job = jobs.get((str(record.get("image_id")), str(record.get("task")), str(record.get("condition"))))
            if job is None:
                continue
            judge_record = self._valid_judge_record(record, job, judge_records.get(record_id))
            grade = graders.grade_item(
                job, record, judge_record,
                verification_config=grading.get("verification"),
                numeric_config=grading.get("numeric"),
                allow_repair=bool(self.config.get("allow_json_repair", True)),
            )
            rows.append({**record, "grade": grade.to_dict()})
        rows.sort(key=lambda row: (row["model"], row["task"], row["condition"], row["image_id"]))
        write_jsonl(self.root / "results.jsonl", rows)
        summary = {"items": len(rows), "results": str(self.root / "results.jsonl")}
        write_json(self.root / "grading_summary.json", summary)
        return summary

    # ----------------------------------------------------------------- report
    def run_meta(self, model_configs: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        """Write the metadata a report needs and return it."""
        jobs = self.jobs()
        planned = {str(config.get("name", config.get("model", "model"))): len(jobs)
                   for config in (model_configs or [])}
        judge_api = self.config.get("judge_api") or {}
        meta = {
            "dataset": str(getattr(self.dataset, "root", "")),
            "protocol": "recognition/verification original; reasoning five conditions",
            "include_output_schema": bool(getattr(self.protocol, "include_output_schema", False)),
            "items_per_model": len(jobs),
            "planned_per_model": planned,
            "max_attempts": int(self.config.get("max_attempts", 3)),
            "retry_network_errors": bool(self.config.get("retry_network_errors", True)),
            "judge_model": judge_api.get("name") or judge_api.get("model"),
            "judge_base": judge_api.get("base_url"),
            "model_info": [
                {"model": str(config.get("name", config.get("model", "model"))),
                 "deployment": "local_deployment" if str(config.get("type", "openai")).lower()
                 in {"local", "transformers", "hf"} else "api",
                 "api_model": config.get("model"),
                 "base_url": config.get("base_url"),
                 "result_dir": str(self.root)}
                for config in (model_configs or [])
            ],
        }
        write_json(self.root / "run_meta.json", meta)
        return meta

    def report(self, model_configs: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        """Rebuild the aggregate report from `results.jsonl`."""
        results_path = resolve_jsonl(self.root / "results.jsonl")
        if not results_path.is_file():
            raise FileNotFoundError(self.root / "results.jsonl")
        meta_path = self.root / "run_meta.json"
        if model_configs is not None or not meta_path.is_file():
            self.run_meta(model_configs)
        meta = read_json(meta_path)
        report = build_report(read_jsonl(results_path), meta)
        paths = write_report(self.root, report)
        return {"report": report, "paths": paths}
