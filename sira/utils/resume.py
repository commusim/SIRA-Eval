"""Stable signatures and checkpoint helpers for resumable pipelines."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from sira.utils.hashing import sha256_text
from sira.utils.io import read_json, write_json


def canonical_json(value: Any) -> str:
    """Serialize a value with stable ordering."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def make_signature(*parts: Any) -> str:
    """Build a stable signature from arbitrary JSON-compatible parts."""
    return sha256_text(canonical_json(parts))


class CheckpointStore:
    """One JSON checkpoint per key, written atomically."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def path(self, key: str) -> Path:
        safe = "".join(char if char.isalnum() or char in "._-" else "_" for char in key)
        return self.root / f"{safe}.json"

    def load(self, key: str) -> dict[str, Any] | None:
        path = self.path(key)
        if not path.is_file():
            return None
        try:
            value = read_json(path)
        except (ValueError, OSError):
            return None
        return value if isinstance(value, dict) else None

    def save(self, key: str, value: dict[str, Any]) -> None:
        write_json(self.path(key), value)

    def is_valid(self, key: str, signature: str, require_status: str = "ok") -> bool:
        record = self.load(key)
        return bool(record and record.get("signature") == signature and record.get("status") == require_status)
