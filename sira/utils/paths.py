"""Path resolution helpers with dataset-root confinement."""
from __future__ import annotations

from pathlib import Path


def ensure_dir(path: str | Path) -> Path:
    """Create a directory and return it as a resolved Path."""
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def resolve_relative(root: str | Path, value: str | Path) -> Path:
    """Resolve a relative dataset path and reject escapes outside root."""
    root_path = Path(root).resolve()
    candidate = Path(value)
    if candidate.is_absolute():
        raise ValueError(f"absolute dataset path is not allowed: {value}")
    resolved = (root_path / candidate).resolve()
    if not resolved.is_relative_to(root_path):
        raise ValueError(f"dataset path escapes root: {value}")
    return resolved


def relative_posix(path: str | Path, root: str | Path) -> str:
    """Return a POSIX relative path from root."""
    return Path(path).resolve().relative_to(Path(root).resolve()).as_posix()


def require_file(path: str | Path) -> Path:
    """Return a resolved file path or raise a clear error."""
    resolved = Path(path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    return resolved
