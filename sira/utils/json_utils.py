"""JSON parsing with audit trails, code-fence stripping, and optional repair."""
from __future__ import annotations

import json
import re
from typing import Any

try:
    from json_repair import loads as repair_loads
except ImportError:  # pragma: no cover - dependency is declared, fallback keeps import safe
    repair_loads = None


class JsonParseError(ValueError):
    """Raised when a model response cannot be parsed as JSON."""

    def __init__(self, message: str, raw: str) -> None:
        super().__init__(message)
        self.raw = raw


def strip_code_fences(text: str) -> str:
    """Remove a leading/trailing Markdown code fence."""
    value = text.strip()
    value = re.sub(r"^```(?:json)?\s*", "", value, flags=re.IGNORECASE)
    value = re.sub(r"\s*```$", "", value)
    return value.strip()


def extract_json_value(text: str) -> str | None:
    """Extract the first balanced JSON object/array from text."""
    value = strip_code_fences(text)
    start = min((idx for idx in (value.find("{"), value.find("[")) if idx >= 0), default=-1)
    if start < 0:
        return None
    opening = value[start]
    closing = "}" if opening == "{" else "]"
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(value)):
        char = value[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == opening:
            depth += 1
        elif char == closing:
            depth -= 1
            if depth == 0:
                return value[start:index + 1]
    return None


def parse_json_strict(text: str) -> Any:
    """Parse JSON without repair."""
    return json.loads(text)


def parse_json_response(text: str, allow_repair: bool = True) -> tuple[Any, dict[str, Any]]:
    """Parse a model response and return parsed data plus a parse audit."""
    audit: dict[str, Any] = {
        "strict": False,
        "extracted": False,
        "repaired": False,
        "fenced": "```" in (text or ""),
        "error": None,
    }
    raw = text or ""
    try:
        value = parse_json_strict(raw)
        audit["strict"] = True
        return value, audit
    except (json.JSONDecodeError, TypeError) as exc:
        audit["error"] = str(exc)
    candidate = extract_json_value(raw)
    if candidate is not None:
        try:
            value = parse_json_strict(candidate)
            audit["extracted"] = True
            audit["error"] = None
            return value, audit
        except (json.JSONDecodeError, TypeError) as exc:
            audit["error"] = str(exc)
    if allow_repair and repair_loads is not None:
        try:
            value = repair_loads(raw)
            audit["repaired"] = True
            audit["error"] = None
            return value, audit
        except Exception as exc:  # json-repair raises several exception types
            audit["error"] = f"repair failed: {exc}"
    raise JsonParseError("model response is not valid JSON", raw)


def parse_object(text: str, allow_repair: bool = True) -> tuple[dict[str, Any], dict[str, Any]]:
    """Parse a JSON object response."""
    value, audit = parse_json_response(text, allow_repair=allow_repair)
    if not isinstance(value, dict):
        raise JsonParseError("model response must be a JSON object", text)
    return value, audit


def _json_candidates(text: str) -> list[str]:
    """Whole output, fenced block, and outermost braces, de-duplicated in order."""
    cleaned = text.strip()
    values = [cleaned]
    block = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned, re.IGNORECASE)
    if block:
        values.append(block.group(1).strip())
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start >= 0 and end > start:
        values.append(cleaned[start:end + 1])
    unique: list[str] = []
    for value in values:
        if value and value not in unique:
            unique.append(value)
    return unique


def _require_object(value: Any) -> dict[str, Any]:
    """Reject arrays and scalars; the answer contract is a JSON object."""
    if not isinstance(value, dict):
        raise ValueError("model response must be a JSON object")
    return value


def parse_answer_json_with_audit(text: str, allow_repair: bool = True) -> tuple[dict[str, Any], dict[str, Any]]:
    """Parse one answer response and report how the object was recovered.

    Method values are `direct_json`, `extracted_json`, `repaired_json`, or
    `unparseable_json`. Repair never completes a truncated object: only candidates
    that already start with `{` and end with `}` are repaired.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("empty JSON response")
    candidates = _json_candidates(text)
    for index, candidate in enumerate(candidates):
        try:
            data = _require_object(json.loads(candidate))
            return data, {
                "method": "direct_json" if index == 0 else "extracted_json",
                "strict_json_valid": index == 0,
                "syntax_repaired": False,
            }
        except (json.JSONDecodeError, ValueError):
            continue
    if not allow_repair:
        raise ValueError("no valid complete JSON object found")
    complete = [value for value in candidates
                if value.lstrip().startswith("{") and value.rstrip().endswith("}")]
    for candidate in reversed(complete):
        try:
            data = _require_object(_repair_object(candidate))
            return data, {"method": "repaired_json", "strict_json_valid": False, "syntax_repaired": True}
        except (ValueError, TypeError, RuntimeError):
            continue
    raise ValueError("complete response JSON could not be extracted or repaired")


def _repair_object(candidate: str) -> dict[str, Any]:
    """Repair one complete candidate with json-repair, keeping the object contract."""
    try:
        from json_repair import repair_json
    except ImportError as exc:  # pragma: no cover - dependency is declared
        raise RuntimeError("json-repair is required to repair malformed answer JSON") from exc
    return _require_object(repair_json(candidate, return_objects=True))
