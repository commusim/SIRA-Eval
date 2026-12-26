"""Fixed-original-gold semantic judge: payload, signature, validity, and adapter.

The judge only compares a candidate final answer with the trusted original gold answer.
It always sees the ORIGINAL image and the ORIGINAL caption/reference, even when the
candidate was produced from a manipulated image or misleading text.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from sira.evaluation.models import ModelResponse, build_model
from sira.evaluation.protocol import Job
from sira.utils.hashing import sha256_json
from sira.utils.json_utils import parse_answer_json_with_audit
from sira.utils.resume import make_signature

JUDGE_REQUIRED_FIELDS = ("reference_valid", "correct", "response_type", "relation", "target_classification")
JUDGE_RESPONSE_TYPES = ("answer", "insufficient", "refusal")
JUDGE_SIGNATURE_VERSION = "sira_fixed_original_gt_judge_v1"
# Transport, credentials and adapter options do not change what the judge is asked, so they
# are excluded from the signature and from published judge configuration.
TRANSPORT_KEYS = frozenset({"api_key", "api_key_env", "base_url", "timeout", "max_retries",
                            "workers", "name", "type", "prompt", "stream"})
DEFAULT_JUDGE_PROMPT = "judge.txt"


def answer_digest(record: dict[str, Any]) -> str:
    """Digest of the answer a judge record belongs to."""
    return sha256_json({"status": record.get("status"), "answer": record.get("answer")})


def build_judge_payload(job: Job, candidate_answer: str) -> dict[str, Any]:
    """Blind judge input: layer, original QA, original text, candidate final answer."""
    return {
        "layer": job.task,
        "original_qa": job.original_qa,
        "original_caption_reference": job.original_accompanying,
        "candidate_final_answer": candidate_answer,
    }


def public_judge_config(judge_api: dict[str, Any]) -> dict[str, Any]:
    """Judge configuration that affects the verdict, without transport or credentials."""
    return {key: value for key, value in judge_api.items() if key not in TRANSPORT_KEYS}


def judge_signature(job: Job, payload: dict[str, Any], prompt: str, judge_api: dict[str, Any]) -> str:
    """Signature over judge inputs and verdict-relevant configuration."""
    return make_signature(JUDGE_SIGNATURE_VERSION, job.original_image_sha256, prompt, payload,
                          public_judge_config(judge_api))


def valid_judge_grade(grade: Any, usage: dict[str, Any] | None = None) -> bool:
    """A judge grade is usable only with the full schema and a non-truncated response."""
    usage = usage or {}
    if not isinstance(grade, dict) or not set(JUDGE_REQUIRED_FIELDS).issubset(grade):
        return False
    if grade.get("reference_valid") is not True:
        return False
    if not isinstance(grade.get("correct"), bool):
        return False
    if grade.get("response_type") not in JUDGE_RESPONSE_TYPES:
        return False
    if grade.get("relation") is not None or grade.get("target_classification") is not None:
        return False
    if usage.get("finish_reason") == "length":
        return False
    if usage.get("stream") and usage.get("finish_reason") is None:
        return False
    return True


def load_judge_prompt(path: str | Path | None = None) -> str:
    """Load the judge prompt from an explicit path or the bundled default."""
    if path:
        candidate = Path(path)
        if candidate.is_file():
            return candidate.read_text(encoding="utf-8")
    bundled = Path(__file__).resolve().parents[1] / "prompts" / "evaluation" / DEFAULT_JUDGE_PROMPT
    return bundled.read_text(encoding="utf-8")


class SemanticJudge:
    """Judge adapter that returns one auditable record per candidate answer."""

    def __init__(self, model_config: dict[str, Any], prompt: str | None = None) -> None:
        self.api_config = dict(model_config)
        self.model = build_model(model_config)
        self.prompt = prompt if prompt is not None else load_judge_prompt(model_config.get("prompt"))
        self.name = str(model_config.get("name", model_config.get("model", "judge")))

    def grade(self, job: Job, record: dict[str, Any], attempt: int = 1) -> dict[str, Any]:
        """Judge one answer record and return a portable judge record."""
        candidate = ""
        prediction = record.get("prediction")
        if isinstance(prediction, dict):
            candidate = str(prediction.get("answer", ""))
        payload = build_judge_payload(job, candidate)
        signature = judge_signature(job, payload, self.prompt, self.api_config)
        base = {
            "record_id": record.get("record_id"),
            "model": record.get("model"),
            "image_id": job.image_id,
            "task": job.task,
            "condition": job.condition,
            "judge_model": self.name,
            "signature": signature,
            "answer_digest": answer_digest(record),
            "attempt": attempt,
        }
        call = getattr(self.model, "generate_raw", self.model.generate)
        try:
            response: ModelResponse = call(job.original_image_path, self.prompt, payload)
        except Exception as exc:  # judge failures never become model errors
            return {**base, "status": "judge_error", "grade": None, "error": str(exc), "usage": {}}
        if response.status != "ok":
            return {**base, "status": "judge_error", "grade": None,
                    "error": response.error or f"judge_response_status={response.status}",
                    "usage": dict(response.usage or {}), "raw_response": response.text}
        raw_usage = dict(response.usage or {})
        usage = {key: raw_usage[key] for key in
                 ("prompt_tokens", "completion_tokens", "total_tokens") if key in raw_usage}
        usage["finish_reason"] = response.finish_reason
        try:
            parsed, audit = parse_answer_json_with_audit(response.text, allow_repair=True)
        except (ValueError, TypeError, RuntimeError) as exc:
            return {**base, "status": "judge_error", "grade": None, "error": str(exc),
                    "usage": usage, "raw_response": response.text}
        if not valid_judge_grade(parsed, usage):
            return {**base, "status": "judge_error", "grade": None,
                    "error": "invalid_fixed_original_gt_judge_schema_or_truncation",
                    "usage": usage, "raw_response": response.text, "parse_audit": audit}
        return {**base, "status": "ok", "grade": parsed, "error": None, "usage": usage,
                "raw_response": response.text, "parse_audit": audit}
