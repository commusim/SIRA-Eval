"""Three-task, five-condition evaluation protocol and job expansion.

The payload sent to a model contains only what the task needs: the question (or the
grouped verification items) and the accompanying text. No output schema is sent by
default; `include_output_schema` exists only to reproduce historical runs.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

TASKS = ("recognition", "verification", "reasoning")
TEXT_CONDITIONS = ("original", "full_mismatch", "local_conflict", "systematic_conflict")
CONDITIONS = TEXT_CONDITIONS + ("image_variant",)
DEFAULT_CONDITIONS = {
    "recognition": ["original"],
    "verification": ["original"],
    "reasoning": list(CONDITIONS),
}
DEFAULT_PROMPTS = {
    "recognition": "answer_recognition.txt",
    "verification": "answer_verification.txt",
    "reasoning": "answer_reasoning.txt",
}

# Historical output-schema strings. They are not sent unless `include_output_schema`
# is enabled, which exists only to reproduce runs recorded before the field was dropped.
_BASE_SCHEMA = "Return strict JSON with string fields answer and explanation. No markdown fences."
_KEY_ORDER = (
    " Generate explanation first, followed by answer. Use exactly this JSON key order: "
    '{"explanation":"brief evidence-based explanation","answer":"final response"}.'
)
_NUMERIC_SCHEMA = (
    'Return strict JSON in this order: {"explanation":"brief evidence-based explanation",'
    '"answer":"12.5 mg","numeric_answer":{"value":12.5,"unit":"mg"}}. The number 12.5 and unit mg '
    "are format examples, not the answer. answer must contain only the numeric value and its unit, "
    "no prose. value must be one finite JSON number; use dimensionless for quantities without a unit. "
    "Use the unit requested by the question. answer and numeric_answer must agree. "
    "Do not invent a tolerance. If evidence is insufficient, state that in answer and set "
    "numeric_answer to null. No markdown fences."
)


def historical_output_schema(task: str, form: str) -> str:
    """Return the output-schema string used by historical runs."""
    if task == "reasoning" and form == "numeric":
        return _NUMERIC_SCHEMA
    if task == "reasoning" and form == "multiple_choice":
        return _BASE_SCHEMA + " answer must contain only one uppercase option letter from the question." + _KEY_ORDER
    if task == "reasoning":
        return _BASE_SCHEMA + " answer must be a nonempty final response." + _KEY_ORDER
    return _BASE_SCHEMA + " answer must be a nonempty final response." + _KEY_ORDER


@dataclass(frozen=True)
class Job:
    """One independent model request."""

    task_id: str
    image_id: str
    paper_id: str
    domain: str
    form: str
    task: str
    condition: str
    image_path: str
    image_sha256: str
    payload: dict[str, Any]
    system_prompt: str
    reference: Any
    variant_name: str | None = None
    original_image_path: str = ""
    original_image_sha256: str = ""
    original_accompanying: dict[str, Any] | None = None
    original_qa: dict[str, Any] | None = None
    image_ref: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "image_id": self.image_id,
            "paper_id": self.paper_id,
            "domain": self.domain,
            "form": self.form,
            "task": self.task,
            "condition": self.condition,
            "image_path": self.image_path,
            "image_ref": self.image_ref,
            "image_sha256": self.image_sha256,
            "payload": self.payload,
            "system_prompt": self.system_prompt,
            "reference": self.reference,
            "variant_name": self.variant_name,
            "original_image_path": self.original_image_path,
            "original_image_sha256": self.original_image_sha256,
            "original_accompanying": self.original_accompanying,
            "original_qa": self.original_qa,
        }


class EvaluationProtocol:
    """Expand benchmark cases into independent jobs."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        config = config or {}
        self.conditions_by_task = {
            task: list(config.get(task, DEFAULT_CONDITIONS[task])) for task in TASKS
        }
        self.image_variant_name = str(config.get("image_variant_name", "gpt_image_2"))
        self.allow_not_applicable = bool(config.get("allow_not_applicable", True))
        self.include_output_schema = bool(config.get("include_output_schema", False))
        prompts = config.get("prompts") or DEFAULT_PROMPTS
        prompt_root = Path(config.get("prompt_root", "sira/prompts/evaluation"))
        if not prompt_root.is_dir():
            prompt_root = Path(__file__).resolve().parents[1] / "prompts" / "evaluation"
        self.prompt_root = prompt_root
        self.prompts = {
            task: (prompt_root / filename).read_text(encoding="utf-8")
            for task, filename in prompts.items()
        }
        for task in TASKS:
            unknown = set(self.conditions_by_task[task]) - set(CONDITIONS)
            if unknown:
                raise ValueError(f"unknown conditions for {task}: {sorted(unknown)}")
        if "image_variant" in self.conditions_by_task["recognition"] or \
                "image_variant" in self.conditions_by_task["verification"]:
            raise ValueError("image_variant is a reasoning-only condition")

    def conditions(self, task: str) -> list[str]:
        return list(self.conditions_by_task[task])

    def expand(self, case: dict[str, Any]) -> list[Job]:
        """Expand one reconstructed benchmark case into independent jobs."""
        jobs: list[Job] = []
        for task in TASKS:
            for condition in self.conditions_by_task[task]:
                job = self._make_job(case, task, condition)
                if job is not None:
                    jobs.append(job)
        return jobs

    def _text_for(self, case: dict[str, Any], condition: str) -> dict[str, Any] | None:
        text_condition = "original" if condition == "image_variant" else condition
        text = case["text_conditions"].get(text_condition)
        if text is None:
            return None
        if isinstance(text, dict) and text.get("status") == "not_applicable":
            return None
        return text

    def _image_for(self, case: dict[str, Any], condition: str) -> tuple[str, str, str, str | None] | None:
        if condition != "image_variant":
            return (case["image_path"], case.get("image_sha256", ""),
                    str(case.get("image_ref", "")), None)
        variant = case.get("image_variant")
        if not variant or str(variant.get("name")) != self.image_variant_name:
            return None
        return (str(variant["resolved_path"]), str(variant.get("image_sha256", "")),
                str(variant.get("path", "")), str(variant.get("name")))

    def _make_job(self, case: dict[str, Any], task: str, condition: str) -> Job | None:
        text = self._text_for(case, condition)
        image = self._image_for(case, condition)
        if text is None or image is None:
            return None
        qa = case["qa"].get(task)
        if not qa:
            return None
        image_path, image_sha256, image_ref, variant_name = image
        accompanying = {"caption": text.get("caption", ""), "reference": text.get("reference", "")}
        if task == "verification":
            reference = qa.get("A", {}).get(condition)
            if not isinstance(reference, dict) or not reference:
                return None
            questions = qa.get("Q", {})
            payload: dict[str, Any] = {
                "original_question": "\n\n".join(f"{key}: {value}" for key, value in questions.items()),
                "items": [{"id": key, "question": value} for key, value in questions.items()],
                "accompanying_text": accompanying,
            }
        else:
            reference = qa
            payload = {"question": qa["question"], "accompanying_text": accompanying}
            if self.include_output_schema:
                payload["output_schema"] = historical_output_schema(task, str(case["form"]))
        original_text = case["text_conditions"].get("original", {})
        return Job(
            task_id=f"{case['image_id']}::{task}::{condition}",
            image_id=str(case["image_id"]),
            paper_id=str(case.get("paper_id", "")),
            domain=str(case.get("domain", "")),
            form=str(case.get("form", "")),
            task=task,
            condition=condition,
            image_path=str(image_path),
            image_sha256=str(image_sha256),
            image_ref=str(image_ref),
            payload=payload,
            system_prompt=self.prompts[task],
            reference=reference,
            variant_name=variant_name,
            original_image_path=str(case["image_path"]),
            original_image_sha256=str(case.get("image_sha256", "")),
            original_accompanying={
                "caption": original_text.get("caption", ""),
                "reference": original_text.get("reference", ""),
            },
            original_qa=qa,
        )
