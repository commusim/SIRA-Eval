"""JSON Schema loading and validation for SIRA data and model responses."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator


class SchemaValidationError(ValueError):
    """Raised when a document does not satisfy a SIRA schema."""

    def __init__(self, name: str, errors: list[str]) -> None:
        super().__init__(f"{name} schema validation failed: " + "; ".join(errors))
        self.name = name
        self.errors = errors


def project_root() -> Path:
    """Return the directory that contains the `schemas` folder."""
    package_schemas = Path(__file__).resolve().parents[1] / "schemas"
    if package_schemas.is_dir():
        return package_schemas.parent
    return Path(__file__).resolve().parents[2]


def schema_path(name: str) -> Path:
    """Return the path of a bundled JSON schema."""
    return project_root() / "schemas" / f"{name}.schema.json"


def load_schema(name: str) -> dict[str, Any]:
    """Load a JSON schema by logical name."""
    import json

    path = schema_path(name)
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def validate_document(data: Any, name: str) -> None:
    """Validate a document and raise SchemaValidationError on failure."""
    validator = Draft202012Validator(load_schema(name))
    errors = sorted(validator.iter_errors(data), key=lambda error: list(error.path))
    if errors:
        messages = []
        for error in errors:
            location = ".".join(str(part) for part in error.path) or "<root>"
            messages.append(f"{location}: {error.message}")
        raise SchemaValidationError(name, messages)


def schema_errors(data: Any, name: str) -> list[str]:
    """Return human-readable schema errors without raising."""
    validator = Draft202012Validator(load_schema(name))
    errors = sorted(validator.iter_errors(data), key=lambda error: list(error.path))
    return [
        f"{'.'.join(str(part) for part in error.path) or '<root>'}: {error.message}"
        for error in errors
    ]
