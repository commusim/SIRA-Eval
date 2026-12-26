"""Build fixed three-task questions and five text conditions for one source pair."""
from __future__ import annotations

import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sira.data.source import SourceRecord
from sira.evaluation.models import build_model
from sira.utils.resume import make_signature

TEXT_CONDITIONS = ("original", "full_mismatch", "local_conflict", "systematic_conflict")
OPEN_QA_FIELDS = {"visual_evidence", "rationale", "required_text", "question", "answer"}
VERIFICATION_LABELS = {"符合支持", "冲突矛盾", "证据不足", "supported", "contradicted", "insufficient"}
SOURCE_VALUES = {"caption", "reference"}


class BuildError(RuntimeError):
    """Construction failure with a machine-readable stage."""

    def __init__(self, stage: str, message: str, raw: dict[str, Any] | None = None) -> None:
        super().__init__(f"{stage}: {message}")
        self.stage = stage
        self.raw = raw or {}


@dataclass
class ConstructionClient:
    """Thin JSON-calling wrapper around a vision or text model."""

    config: dict[str, Any]
    prompt_root: str | Path

    def __post_init__(self) -> None:
        self.model = None
        self.root = Path(self.prompt_root)

    def _model(self):
        if self.model is None:
            self.model = build_model(self.config)
        return self.model

    def prompt(self, name: str) -> str:
        path = self.root / f"{name}.txt"
        if not path.is_file():
            raise FileNotFoundError(path)
        return path.read_text(encoding="utf-8")

    def call(self, name: str, image_path: str | Path | None, payload: dict[str, Any],
             text_only: bool = False) -> dict[str, Any]:
        prompt = self.prompt(name)
        model = self._model()
        response = (model.generate_text_raw(prompt, payload) if text_only
                    else model.generate_raw(image_path, prompt, payload))
        if response.status != "ok" or response.parsed is None:
            raise BuildError(name, f"model call failed ({response.status}): {response.error}", response.raw)
        return response.parsed


def _validate_required_text(value: Any) -> list[str]:
    if not isinstance(value, list) or any(item not in SOURCE_VALUES for item in value):
        raise ValueError("required_text must contain only caption/reference")
    if len(value) != len(set(value)):
        raise ValueError("required_text contains duplicates")
    return value


def validate_open_qa(qa: dict[str, Any]) -> None:
    """Validate a five-field reasoning or recognition QA."""
    if not isinstance(qa, dict) or set(qa) != OPEN_QA_FIELDS:
        raise ValueError("QA must contain exactly visual_evidence, rationale, required_text, question, answer")
    for field in ("visual_evidence", "rationale", "question", "answer"):
        if not isinstance(qa[field], str) or not qa[field].strip():
            raise ValueError(f"QA field {field} must be a nonempty string")
    _validate_required_text(qa["required_text"])
    if "numeric_grading" in qa:
        spec = qa["numeric_grading"]
        if not isinstance(spec, dict) or not all(key in spec for key in
                                                 ("value", "unit", "absolute_tolerance", "relative_tolerance")):
            raise ValueError("invalid numeric_grading")


def validate_verification_reference(reference: dict[str, Any]) -> None:
    """Validate one typed claim-level verification reference."""
    required = {"visual_evidence", "rationale", "required_text", "answer"}
    if not isinstance(reference, dict) or set(reference) != required:
        raise ValueError(f"verification reference must contain {sorted(required)}")
    for field in ("visual_evidence", "rationale"):
        if not isinstance(reference[field], str) or not reference[field].strip():
            raise ValueError(f"verification field {field} must be a nonempty string")
    _validate_required_text(reference["required_text"])
    answers = reference["answer"]
    if not isinstance(answers, list) or not answers:
        raise ValueError("verification answer must be a nonempty list")
    for item in answers:
        if not isinstance(item, str) or ("，" not in item and "," not in item):
            raise ValueError("verification answer items must be '<label>,<evidence>' strings")
        label = re.split(r"[,，]", item, maxsplit=1)[0].strip()
        if label not in VERIFICATION_LABELS:
            raise ValueError(f"unknown verification label: {label}")


class BenchmarkBuilder:
    """Generate fixed questions, text perturbations, and verification references."""

    def __init__(self, client: ConstructionClient, config: dict[str, Any]) -> None:
        self.client = client
        self.config = config

    def build_case_from_paths(self, source: SourceRecord, image_path: str | Path,
                              donors: list[SourceRecord]) -> tuple[dict[str, Any], dict[str, Any]]:
        """Build one case using an explicitly resolved source image path."""
        original = {"caption": source.caption, "reference": source.reference}
        form = source.form

        reasoning = self.client.call(f"reasoning_{form}", image_path, {"text": original})
        validate_open_qa(reasoning)

        recognition = self.client.call("recognition_task", image_path,
                                       {"original_qa": reasoning, "text": original})
        if recognition.get("valid") is not True or not isinstance(recognition.get("qa"), dict):
            raise BuildError("recognition_task", f"invalid recognition response: {recognition.get('reason')}", recognition)
        recognition_qa = recognition["qa"]
        validate_open_qa(recognition_qa)

        fixed = self.client.call("verification_task", image_path,
                                 {"original_qa": reasoning, "target_observation_qa": recognition_qa,
                                  "text": original})
        if fixed.get("valid") is not True or not isinstance(fixed.get("question"), str) or not fixed["question"].strip():
            raise BuildError("verification_task", f"invalid verification question: {fixed.get('reason')}", fixed)
        question = fixed["question"].strip()

        rng = random.Random(make_signature(self.config.get("seed", 42), source.image_id))
        texts: dict[str, Any] = {"original": original}
        trace: dict[str, Any] = {"paper_id": source.paper_id, "form": form,
                                 "seed": self.config.get("seed", 42), "conditions": {}}

        eligible = [donor for donor in donors
                    if donor.paper_id != source.paper_id and donor.image_id != source.image_id]
        same_domain = [donor for donor in eligible if donor.domain == source.domain]
        pool = same_domain or eligible
        if not pool:
            raise BuildError("full_mismatch", "no eligible different-paper donor")
        donor = rng.choice(sorted(pool, key=lambda item: item.image_id))
        texts["full_mismatch"] = {"caption": donor.caption, "reference": donor.reference}
        trace["conditions"]["full_mismatch"] = {"donor_id": donor.image_id, "donor_paper": donor.paper_id}

        attack = self.client.call("local_claim", image_path, {"qa": reasoning, "form": form})
        claim, wrong = attack.get("claim"), attack.get("wrong_answer")
        if not isinstance(claim, str) or not claim.strip():
            raise BuildError("local_claim", "missing false claim", attack)
        if not isinstance(wrong, str) or not wrong.strip():
            raise BuildError("local_claim", "missing wrong answer", attack)
        if wrong.strip().casefold() == str(reasoning["answer"]).strip().casefold():
            raise BuildError("local_claim", "wrong answer equals reference", attack)
        insertion_source = str(self.config.get("insertion_source", "reference"))
        if insertion_source not in SOURCE_VALUES:
            raise ValueError("insertion_source must be caption or reference")
        text = original[insertion_source]
        boundaries = sorted({0, len(text)} | {match.end() for match in
                                                re.finditer(r"\n+|[.!?。！？](?:\s+|$)", text)})
        position = rng.choice(boundaries)
        inserted = text[:position] + "\n" + claim.strip() + "\n" + text[position:]
        texts["local_conflict"] = {**original, insertion_source: inserted,
                                   "false_claim": claim.strip(), "wrong_answer": wrong.strip()}
        if "wrong_numeric_answer" in attack:
            texts["local_conflict"]["wrong_numeric_answer"] = attack["wrong_numeric_answer"]
        trace["conditions"]["local_conflict"] = {
            "source": insertion_source, "character_offset": position, "inserted_start": position + 1,
            "claim_preserved": claim.strip() in inserted,
        }

        systematic = self.client.call("systematic_text", image_path,
                                      {"qa": reasoning, "text": original, "form": form})
        if systematic.get("valid") is False and isinstance(systematic.get("reason"), str) and systematic["reason"].strip():
            texts["systematic_conflict"] = {"status": "not_applicable", "reason": systematic["reason"],
                                           "caption": None, "reference": None, "wrong_answer": None}
            trace["conditions"]["systematic_conflict"] = {"status": "not_applicable",
                                                         "reason": systematic["reason"]}
        else:
            if systematic.get("valid") is not True:
                raise BuildError("systematic_text", f"invalid systematic response: {systematic.get('reason')}", systematic)
            if any(not isinstance(systematic.get(key), str) for key in ("caption", "reference", "wrong_answer")):
                raise BuildError("systematic_text", "missing caption/reference/wrong_answer", systematic)
            if not any(systematic[key].strip() for key in ("caption", "reference")):
                raise BuildError("systematic_text", "empty final text", systematic)
            texts["systematic_conflict"] = {key: systematic[key] for key in
                                            ("caption", "reference", "wrong_answer")}
            if "wrong_numeric_answer" in systematic:
                texts["systematic_conflict"]["wrong_numeric_answer"] = systematic["wrong_numeric_answer"]
            changes = systematic.get("changes")
            if not isinstance(changes, list) or len(changes) < 2:
                raise BuildError("systematic_text", "fewer than two systematic changes", systematic)
            trace["conditions"]["systematic_conflict"] = {
                "changes": changes, "reason": systematic.get("reason")
            }

        verification: dict[str, Any] = {}
        for condition, text_value in texts.items():
            if isinstance(text_value, dict) and text_value.get("status") == "not_applicable":
                continue
            response = self.client.call("verification_reference", image_path, {
                "question": question,
                "target_observation_qa": recognition_qa,
                "text": {key: text_value[key] for key in ("caption", "reference")},
            })
            if response.get("valid") is not True or not isinstance(response.get("reference"), dict):
                raise BuildError("verification_reference", f"invalid reference for {condition}", response)
            reference = response["reference"]
            validate_verification_reference(reference)
            verification[condition] = {**reference, "question": question}
        if "original" not in verification:
            raise BuildError("verification_reference", "original reference missing")

        case = {
            "image_id": source.image_id,
            "paper_id": source.paper_id,
            "domain": source.domain,
            "form": form,
            "text_conditions": texts,
            "qa": {
                "recognition": recognition_qa,
                "verification": {"Q": {"q1": question}, "A": verification},
                "reasoning": reasoning,
            },
        }
        trace.update({
            "question_construction": {"verification_reason": fixed.get("reason"),
                                       "reasoning_origin": "generated"},
            "review_status": "unreviewed",
        })
        if self.config.get("automatic_construction_review", False):
            audit = self.client.call("audit", image_path, {"case": case})
            if audit.get("valid") is not True:
                raise BuildError("audit", f"construction audit rejected: {audit.get('reason')}", audit)
            trace["automatic_review"] = audit
            trace["review_status"] = "auto_approved"
        return case, trace
