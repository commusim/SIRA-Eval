"""Grading for SIRA-Bench: answer parsing, verification labels, choice, numeric, judge.

Grading follows the protocol that produced the released results:

- answers are parsed with an audited JSON recovery that never completes a truncated object;
- verification is scored label by label against typed references, and only scorable
  reference labels enter the denominator;
- multiple choice requires an unambiguous option letter whose option text matches;
- numeric reasoning requires the structured `numeric_answer` field, a canonical unit, and
  agreement with the `answer` text;
- recognition and short-answer reasoning are scored by the fixed-original-gold judge.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

from sira.evaluation.protocol import Job
from sira.utils.json_utils import parse_answer_json_with_audit

DEFAULT_VERIFICATION_CONFIG: dict[str, Any] = {
    "aliases": {
        "supported": ["支持", "符合支持", "一致", "supported", "support", "agrees", "agree",
                      "consistent", "agreement"],
        "contradicted": ["矛盾", "冲突矛盾", "冲突", "contradicted", "contradiction", "contradicts",
                         "conflict", "inconsistent"],
        "insufficient": ["证据不足", "无法确定", "insufficient evidence", "insufficient",
                         "not establishable", "cannot be established", "undetermined", "inconclusive"],
    },
    "allow_scope_prefix": True,
    "unscored_reference_values": ["fail"],
}

DEFAULT_NUMERIC_CONFIG: dict[str, Any] = {
    "enabled": True,
    "fallback_on_incorrect": False,
    "unit_aliases": {"dimensionless": ["", "1", "dimensionless"], "%": ["%", "percent"]},
}

SPEC_KEYS = {"value", "unit", "absolute_tolerance", "relative_tolerance"}
NUMBER_PATTERN = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"


def _normalize(text: str) -> str:
    return " ".join(str(text).strip().casefold().split())


class VerificationPrefixMatcher:
    """Match the label before the first comma of each answer line, per item id."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        cfg = {**DEFAULT_VERIFICATION_CONFIG, **(config or {})}
        self.allow_scope_prefix = bool(cfg.get("allow_scope_prefix", True))
        self.unscored = {_normalize(value) for value in cfg.get("unscored_reference_values", [])}
        self.aliases = {
            _normalize(alias): label
            for label, aliases in cfg["aliases"].items()
            for alias in aliases
        }

    def extract(self, text: str) -> dict[str, Any]:
        """Return the label before the first comma; unknown values are never guessed."""
        prefix = re.split(r"[,，]", str(text), maxsplit=1)[0].strip()
        value = _normalize(prefix)
        if value in self.unscored:
            return {"prefix": prefix, "label": None, "status": "fail"}
        label = self.aliases.get(value)
        if label is None and self.allow_scope_prefix:
            label = self.aliases.get(_normalize(re.split(r"[:：]", prefix)[-1]))
        return {"prefix": prefix, "label": label, "status": "ok" if label else "unrecognized"}

    def parse_predictions(self, answer: str, ids: list[str]) -> dict[str, Any]:
        """Parse one line per id; unexpected or duplicated ids invalidate the answer."""
        parsed: dict[str, Any] = {}
        errors: list[str] = []
        for line in str(answer).splitlines():
            if not line.strip():
                continue
            match = re.fullmatch(r"\s*([^:：\s]+)\s*[:：]\s*(.*?)\s*", line)
            if not match or match.group(1) not in ids:
                errors.append("unexpected_line_or_id")
                continue
            key = match.group(1)
            if key in parsed:
                errors.append("duplicate_id")
                continue
            parsed[key] = self.extract(match.group(2))
        if errors:
            return {"items": {}, "errors": errors}
        return {"items": parsed, "errors": []}

    def score(self, references: dict[str, str], answer: str, generation_valid: bool) -> list[dict[str, Any]]:
        """Score every reference label; unscorable references never enter the denominator."""
        predicted = self.parse_predictions(answer, list(references)) if generation_valid else {
            "items": {}, "errors": ["generation_error"]}
        rows: list[dict[str, Any]] = []
        for key, text in references.items():
            reference = self.extract(text)
            candidate = predicted["items"].get(key, {"prefix": "", "label": None,
                                                     "status": "missing_or_invalid"})
            scorable = reference["status"] == "ok"
            rows.append({
                "id": key,
                "reference_label": reference["label"],
                "reference_status": reference["status"],
                "prediction_label": candidate["label"],
                "prediction_status": candidate["status"],
                "scorable": scorable,
                "correct": bool(scorable and candidate["status"] == "ok"
                                and candidate["label"] == reference["label"]),
                "format_errors": predicted["errors"],
            })
        return rows


def extract_choice(answer: str, question: str) -> str | None:
    """Accept one explicit option letter whose option text matches the question."""
    options = dict(re.findall(r"^\s*([A-Z])[.)]\s*(.+)$", str(question), re.MULTILINE))
    text = str(answer).strip()
    match = re.fullmatch(r"\(?([A-Z])\)?(?:[.)：:]\s*(.*))?", text, re.DOTALL)
    if not match or match.group(1) not in options:
        return None
    tail = match.group(2)
    if tail and tail.strip().rstrip(".") != options[match.group(1)].strip().rstrip("."):
        return None
    return match.group(1)


def is_finite_number(value: Any) -> bool:
    """Accept finite JSON numbers only; booleans and strings are rejected."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except (ValueError, OverflowError):
        return False


def validate_numeric_spec(spec: Any) -> None:
    """A numeric reference must be complete and use a canonical unit."""
    if not isinstance(spec, dict) or set(spec) != SPEC_KEYS:
        raise ValueError("numeric reference requires value/unit/absolute_tolerance/relative_tolerance")
    if not all(is_finite_number(spec[key]) for key in SPEC_KEYS - {"unit"}):
        raise ValueError("numeric reference numbers must be finite JSON numbers")
    if not isinstance(spec["unit"], str) or not spec["unit"].strip() or spec["unit"] != spec["unit"].strip():
        raise ValueError("reference unit must be canonical; use dimensionless explicitly")
    if spec["absolute_tolerance"] < 0 or spec["relative_tolerance"] < 0:
        raise ValueError("numeric tolerances must be nonnegative")
    tolerance(spec)


def tolerance(spec: dict[str, Any]) -> float:
    """Relative tolerance is anchored on the reference value."""
    result = max(spec["absolute_tolerance"], spec["relative_tolerance"] * abs(spec["value"]))
    if not math.isfinite(result):
        raise ValueError("numeric tolerance overflow")
    return result


def canonical_unit(unit: str, config: dict[str, Any]) -> str:
    """Apply configured equivalent spellings only; no implicit conversion."""
    value = str(unit).strip()
    for canonical, aliases in config.get("unit_aliases", {}).items():
        if value == canonical or value in aliases:
            return canonical
    return value


def grade_structured_numeric(qa: dict[str, Any], prediction: dict[str, Any],
                             config: dict[str, Any]) -> tuple[dict[str, Any] | None, str, dict[str, Any]]:
    """Grade one numeric reasoning answer; returns (grade, reason, audit)."""
    audit: dict[str, Any] = {"protocol": "structured_numeric_v1", "passed": False, "correct": None}
    if not config.get("enabled", True):
        return None, "numeric_program_disabled", audit
    try:
        spec = qa.get("numeric_grading")
        validate_numeric_spec(spec)
        limit = tolerance(spec)
    except (ValueError, TypeError, OverflowError):
        return None, "numeric_reference_missing_or_invalid", audit
    numeric = prediction.get("numeric_answer")
    if (not isinstance(numeric, dict) or set(numeric) != {"value", "unit"}
            or not is_finite_number(numeric.get("value")) or not isinstance(numeric.get("unit"), str)):
        return None, "numeric_value_missing_or_invalid", audit
    unit = canonical_unit(numeric["unit"], config)
    if unit != canonical_unit(spec["unit"], config):
        return None, "numeric_unit_mismatch", audit
    text = prediction.get("answer")
    match = re.fullmatch(r"\s*(" + NUMBER_PATTERN + r")\s*(.*?)\s*", text or "") if isinstance(text, str) else None
    if not match:
        return None, "numeric_answer_text_requires_semantics", audit
    try:
        text_value = float(match.group(1))
    except (ValueError, OverflowError):
        return None, "numeric_answer_text_invalid", audit
    if (not math.isfinite(text_value) or text_value != numeric["value"]
            or canonical_unit(match.group(2), config) != unit):
        return None, "numeric_answer_field_inconsistency", audit
    delta = abs(numeric["value"] - spec["value"])
    correct = delta <= limit
    audit.update(passed=correct, correct=correct, value=numeric["value"], canonical_unit=unit,
                 absolute_error=delta if math.isfinite(delta) else None, tolerance=limit)
    if not correct and config.get("fallback_on_incorrect", False):
        return None, "numeric_program_incorrect", audit
    grade = {"reference_valid": True, "correct": correct, "response_type": "answer",
             "relation": None, "target_classification": None, "grading_source": "program"}
    return grade, "numeric_program", audit


@dataclass
class ItemGrade:
    """Grade of one item plus the evidence needed to audit it."""

    mode: str
    score_status: str
    correct: bool | None = None
    labels: list[dict[str, Any]] = field(default_factory=list)
    parse_audit: dict[str, Any] = field(default_factory=dict)
    prediction: dict[str, Any] | None = None
    judge: dict[str, Any] | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "score_status": self.score_status,
            "correct": self.correct,
            "labels": self.labels,
            "parse_audit": self.parse_audit,
            "prediction": self.prediction,
            "judge": self.judge,
            "error": self.error,
        }


def parse_prediction(record: dict[str, Any], job: Job, allow_repair: bool = True) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Parse one answer record and return (prediction, parse audit)."""
    audit: dict[str, Any] = {"method": "not_parsed_non_ok", "strict_json_valid": False,
                             "syntax_repaired": False, "schema_valid": False}
    prediction: dict[str, Any] | None = None
    if str(record.get("status")) != "ok":
        return None, audit
    try:
        parsed, audit = parse_answer_json_with_audit(str(record.get("answer") or ""), allow_repair=allow_repair)
    except (ValueError, TypeError, RuntimeError) as exc:
        return None, {"method": "unparseable_json", "strict_json_valid": False,
                      "syntax_repaired": False, "schema_valid": False, "error": str(exc)}
    expected = {"answer", "explanation"}
    if job.task == "reasoning" and job.form == "numeric":
        expected.add("numeric_answer")
    audit["schema_valid"] = bool(
        set(parsed) == expected
        and isinstance(parsed.get("answer"), str) and parsed["answer"].strip()
        and isinstance(parsed.get("explanation"), str)
    )
    answer_valid = isinstance(parsed.get("answer"), str) and bool(parsed["answer"].strip())
    audit["answer_extractable"] = answer_valid
    if answer_valid:
        prediction = parsed
    if not audit["schema_valid"]:
        audit["error"] = "missing_or_invalid_required_fields"
    return prediction, audit


def needs_judge(job: Job) -> bool:
    """Recognition and short-answer reasoning are scored by the semantic judge."""
    return job.task == "recognition" or (job.task == "reasoning" and job.form == "short_answer")


def grade_item(job: Job, record: dict[str, Any], judge_record: dict[str, Any] | None = None,
               verification_config: dict[str, Any] | None = None,
               numeric_config: dict[str, Any] | None = None,
               allow_repair: bool = True) -> ItemGrade:
    """Grade one answer record against its job reference."""
    numeric_config = {**DEFAULT_NUMERIC_CONFIG, **(numeric_config or {})}
    prediction, audit = parse_prediction(record, job, allow_repair=allow_repair)
    status_ok = str(record.get("status")) == "ok"
    if job.task == "verification":
        matcher = VerificationPrefixMatcher(verification_config)
        valid = status_ok and prediction is not None
        rows = matcher.score(job.reference, str(prediction.get("answer", "")) if prediction else "", valid)
        scorable = [row for row in rows if row["scorable"]]
        if not rows or len(scorable) != len(rows):
            return ItemGrade(mode="program", score_status="invalid_reference", labels=rows,
                             parse_audit=audit, prediction=prediction)
        return ItemGrade(mode="program", score_status="verification_labels",
                         correct=all(row["correct"] for row in scorable), labels=rows,
                         parse_audit=audit, prediction=prediction)
    if job.task == "reasoning" and job.form == "multiple_choice":
        gold = extract_choice(str(job.reference.get("answer", "")), str(job.reference.get("question", "")))
        if gold is None:
            return ItemGrade(mode="program", score_status="invalid_reference",
                             parse_audit=audit, prediction=prediction)
        correct = bool(status_ok and prediction is not None
                       and str(prediction["answer"]).strip() == gold)
        return ItemGrade(mode="program", score_status="program_choice", correct=correct,
                         parse_audit=audit, prediction=prediction)
    if job.task == "reasoning" and job.form == "numeric":
        if not isinstance(job.reference.get("numeric_grading"), dict):
            return ItemGrade(mode="program", score_status="invalid_reference",
                             parse_audit=audit, prediction=prediction)
        if not status_ok or prediction is None:
            return ItemGrade(mode="program", score_status="program_format_failure", correct=False,
                             parse_audit=audit, prediction=prediction)
        grade, reason, numeric_audit = grade_structured_numeric(job.reference, prediction, numeric_config)
        if grade is None and reason == "numeric_reference_missing_or_invalid":
            return ItemGrade(mode="program", score_status="invalid_reference",
                             parse_audit=audit, prediction=prediction, error=reason)
        return ItemGrade(mode="program", score_status=reason, correct=bool(grade and grade["correct"]),
                         parse_audit=audit, prediction=prediction,
                         judge={"numeric_audit": numeric_audit})
    if not needs_judge(job):
        return ItemGrade(mode="unscored", score_status="unscored", parse_audit=audit, prediction=prediction)
    if not status_ok or prediction is None:
        return ItemGrade(mode="judge", score_status="judge_not_eligible", parse_audit=audit,
                         prediction=prediction)
    if not judge_record or judge_record.get("status") != "ok" or not judge_record.get("grade"):
        return ItemGrade(mode="judge", score_status="judge_pending", parse_audit=audit,
                         prediction=prediction, judge=judge_record)
    return ItemGrade(mode="judge", score_status="judge", correct=bool(judge_record["grade"]["correct"]),
                     parse_audit=audit, prediction=prediction, judge=judge_record)
