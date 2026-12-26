"""Atomic JSON/JSONL I/O and keyed latest-record helpers."""
from __future__ import annotations

import gzip
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable, Iterator


def read_json(path: str | Path) -> Any:
    """Read a UTF-8 JSON document."""
    with Path(path).open("r", encoding="utf-8") as stream:
        return json.load(stream)


def write_json(path: str | Path, value: Any, indent: int = 2) -> None:
    """Atomically write a UTF-8 JSON document."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=destination.name + ".", suffix=".tmp", dir=destination.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=indent)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    except Exception:
        Path(temporary).unlink(missing_ok=True)
        raise


def resolve_jsonl(path: str | Path) -> Path:
    """Return an existing JSONL path, accepting a `.gz` sibling."""
    candidate = Path(path)
    if candidate.is_file():
        return candidate
    compressed = candidate.with_name(candidate.name + ".gz")
    if compressed.is_file():
        return compressed
    return candidate


def _open_jsonl(path: Path):
    """Open a plain or gzip-compressed JSONL file for reading."""
    if path.name.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def iter_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    """Yield non-empty JSONL records from a plain or gzip-compressed file."""
    path = resolve_jsonl(path)
    with _open_jsonl(path) as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at {path}:{line_number}: {exc}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"JSONL record must be an object at {path}:{line_number}")
            yield value


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read all JSONL records."""
    return list(iter_jsonl(path))


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    """Atomically write JSONL records."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=destination.name + ".", suffix=".tmp", dir=destination.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    except Exception:
        Path(temporary).unlink(missing_ok=True)
        raise


def append_jsonl(path: str | Path, row: dict[str, Any]) -> None:
    """Append one JSONL record and flush it to disk."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def latest_by_key(path: str | Path, key: str) -> dict[str, dict[str, Any]]:
    """Return the last record for each key in a JSONL file."""
    records: dict[str, dict[str, Any]] = {}
    if not resolve_jsonl(path).is_file():
        return records
    for row in iter_jsonl(path):
        if key in row:
            records[str(row[key])] = row
    return records
