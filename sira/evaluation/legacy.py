"""Import an internal SIRA run into the portable record format of this repository.

The importer is a development tool. The released `results/` directory already contains
portable `answers.jsonl` and `judge.jsonl`, so no internal path is needed to use or
re-grade the released results. Imported records never carry machine paths, endpoints or
internal provenance fields; import-time consistency checks are reported in
`import_summary.json` instead.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

from sira.evaluation.judge import answer_digest, build_judge_payload, judge_signature
from sira.evaluation.protocol import Job
from sira.utils.io import write_json, write_jsonl

STREAM_FIELDS = ("stream_timeout_stage", "chunks")


def legacy_signature(*parts: Any) -> str:
    """Signature formula used by the internal runs."""
    payload = json.dumps(parts, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _first_finish_reason(response: dict[str, Any]) -> Any:
    body = response.get("body")
    if isinstance(body, dict):
        choices = body.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            return choices[0].get("finish_reason")
    return response.get("finish_reason")


def _usage(response: dict[str, Any]) -> dict[str, Any]:
    body = response.get("body")
    usage = body.get("usage") if isinstance(body, dict) else None
    if not isinstance(usage, dict):
        usage = response.get("usage") if isinstance(response.get("usage"), dict) else {}
    return {key: usage[key] for key in ("prompt_tokens", "completion_tokens", "total_tokens")
            if usage.get(key) is not None}


def _error_text(response: dict[str, Any]) -> str | None:
    if response.get("error"):
        return str(response["error"])
    body = response.get("body")
    if isinstance(body, dict) and isinstance(body.get("error"), dict):
        error = body["error"]
        return str(error.get("message") or error.get("code") or error)
    return None


def _judge_usage(usage: Any) -> dict[str, Any]:
    usage = usage if isinstance(usage, dict) else {}
    tokens = usage.get("token_usage") if isinstance(usage.get("token_usage"), dict) else usage
    clean = {key: tokens[key] for key in ("prompt_tokens", "completion_tokens", "total_tokens")
             if tokens.get(key) is not None}
    if usage.get("finish_reason") is not None:
        clean["finish_reason"] = usage["finish_reason"]
    return clean


def import_answers(checkpoint_root: str | Path, jobs: dict[tuple[str, str, str], Job],
                   model_names: Iterable[str] | None = None,
                   model_aliases: dict[str, str] | None = None) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Convert `checkpoints/<model>/<item>.json` into portable answer records.

    Returns the records and a map from `record_id` to the internal record digest, which is
    only used to check judge/answer consistency during import.
    """
    root = Path(checkpoint_root)
    selected = set(model_names) if model_names else None
    aliases = model_aliases or {}
    records: list[dict[str, Any]] = []
    digests: dict[str, str] = {}
    for model_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        source_model = model_dir.name
        if selected is not None and source_model not in selected:
            continue
        model = aliases.get(source_model, source_model)
        for path in sorted(model_dir.glob("*.json")):
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
            except (ValueError, OSError):
                continue
            if not isinstance(raw, dict) or not raw.get("status"):
                continue
            image_id, task, condition = str(raw.get("image_id")), str(raw.get("layer")), str(raw.get("condition"))
            job = jobs.get((image_id, task, condition))
            if job is None:
                continue
            response = raw.get("response") if isinstance(raw.get("response"), dict) else {}
            stream = response.get("stream") if isinstance(response.get("stream"), dict) else {}
            record_id = f"{model}::{job.task_id}"
            record = {
                "record_id": record_id,
                "model": model,
                "image_id": image_id,
                "paper_id": job.paper_id,
                "domain": job.domain,
                "form": job.form,
                "task": task,
                "condition": condition,
                "image": job.image_ref or job.image_path,
                "image_sha256": job.image_sha256,
                "status": str(raw.get("status")),
                "answer": raw.get("answer") or "",
                "finish_reason": _first_finish_reason(response),
                "usage": _usage(response),
                "http_status": response.get("http_status"),
                "error": _error_text(response),
                "attempt": max(1, int(raw.get("attempt", 1) or 1)),
                "resumed": False,
                "signature": raw.get("signature"),
            }
            options = raw.get("request_options")
            if isinstance(options, dict) and options:
                record["request_options"] = options
            minimal_stream = {key: stream[key] for key in STREAM_FIELDS if key in stream}
            if minimal_stream:
                record["stream"] = minimal_stream
            records.append(record)
            digests[record_id] = legacy_signature(raw)
    return records, digests


def import_judge(judge_checkpoint_root: str | Path, answers: list[dict[str, Any]],
                 source_digests: dict[str, str], jobs: dict[tuple[str, str, str], Job],
                 judge_api: dict[str, Any], prompt: str,
                 model_names: Iterable[str] | None = None,
                 model_aliases: dict[str, str] | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Convert judge checkpoints into portable judge records plus import diagnostics."""
    from sira.evaluation import graders

    root = Path(judge_checkpoint_root)
    selected = set(model_names) if model_names else None
    aliases = model_aliases or {}
    by_key = {(str(record["model"]), str(record["image_id"]), str(record["task"]),
               str(record["condition"])): record for record in answers}
    records: list[dict[str, Any]] = []
    diagnostics: dict[str, Any] = {"stale_records": [], "legacy_signature_mismatch": [],
                                   "source_digest_mismatch": []}
    safe_api = {key: value for key, value in judge_api.items() if key not in ("api_key", "api_key_env")}
    for model_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        source_model = model_dir.name
        if selected is not None and source_model not in selected:
            continue
        model = aliases.get(source_model, source_model)
        for path in sorted(model_dir.glob("*.json")):
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
            except (ValueError, OSError):
                continue
            if not isinstance(raw, dict) or "status" not in raw:
                continue
            image_id, task, condition = str(raw.get("image_id")), str(raw.get("layer")), str(raw.get("condition"))
            answer = by_key.get((model, image_id, task, condition))
            job = jobs.get((image_id, task, condition))
            if answer is None or job is None:
                continue
            prediction, _ = graders.parse_prediction(answer, job)
            payload = build_judge_payload(job, str((prediction or {}).get("answer", "")))
            signature = judge_signature(job, payload, prompt, judge_api)
            legacy_expected = legacy_signature("fixed30_original_gt_semantic_v1",
                                               job.original_image_sha256, prompt, payload, safe_api)
            signature_match = raw.get("signature") == legacy_expected
            source_match = raw.get("source_record_digest") == source_digests.get(answer["record_id"])
            status = str(raw.get("status"))
            if status == "ok" and not signature_match:
                status = "stale_answer"
                diagnostics["stale_records"].append(answer["record_id"])
            if not signature_match:
                diagnostics["legacy_signature_mismatch"].append(answer["record_id"])
            if not source_match:
                diagnostics["source_digest_mismatch"].append(answer["record_id"])
            records.append({
                "record_id": answer["record_id"],
                "model": model,
                "image_id": image_id,
                "task": task,
                "condition": condition,
                "judge_model": raw.get("judge_model"),
                "status": status,
                "grade": raw.get("grade"),
                "error": raw.get("error"),
                "attempt": max(1, int(raw.get("attempt", 1) or 1)),
                "signature": signature,
                "answer_digest": answer_digest(answer),
                "usage": _judge_usage(raw.get("usage")),
                "raw_response": raw.get("raw_response"),
            })
    return records, diagnostics


def write_import(output_dir: str | Path, answers: list[dict[str, Any]],
                 judge_records: list[dict[str, Any]], diagnostics: dict[str, Any] | None = None) -> dict[str, Any]:
    """Write portable `answers.jsonl` and `judge.jsonl` plus an import summary."""
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    write_jsonl(root / "answers.jsonl", answers)
    write_jsonl(root / "judge.jsonl", judge_records)
    diagnostics = diagnostics or {}
    summary = {
        "answers": len(answers),
        "judge_records": len(judge_records),
        "judge_ok": sum(record.get("status") == "ok" for record in judge_records),
        "judge_stale": len(diagnostics.get("stale_records", [])),
        "legacy_signature_mismatch": len(diagnostics.get("legacy_signature_mismatch", [])),
        "source_digest_mismatch": len(diagnostics.get("source_digest_mismatch", [])),
        "stale_records": diagnostics.get("stale_records", []),
    }
    write_json(root / "import_summary.json", summary)
    return summary
