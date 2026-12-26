"""Redact internal endpoints from dataset provenance and refresh `SHA256SUMS`.

`qa/reasoning_image_variant.json` keeps the review record of every visual variant, which
included the internal review service endpoint. Only values stored under endpoint keys
(`base_url`, `api_base`, `endpoint`) are replaced with `redacted`; captions, references and
questions are never touched, and files without such keys are not rewritten.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ENDPOINT_KEYS = {"base_url", "api_base", "endpoint"}
REDACTED = "redacted"
ABSOLUTE_PATH_MARKERS = ("/mnt/", "/root/", "/home/")


def _redact(value):
    if isinstance(value, dict):
        return {key: (REDACTED if key in ENDPOINT_KEYS and isinstance(item, str) else _redact(item))
                for key, item in value.items()}
    if isinstance(value, list):
        return [_redact(item) for item in value]
    return value


def redact_file(path: Path) -> bool:
    """Redact endpoint values in one JSON document in place; True when the file changed."""
    original = path.read_text(encoding="utf-8")
    updated = json.dumps(_redact(json.loads(original)), ensure_ascii=False, indent=2) + "\n"
    if updated == original:
        return False
    path.write_text(updated, encoding="utf-8")
    return True


def scan(root: Path) -> list[str]:
    """Return files that still expose an endpoint value or an absolute machine path."""
    hits = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".json", ".jsonl"}:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        if any(marker in text for marker in ABSOLUTE_PATH_MARKERS):
            hits.append(str(path.relative_to(root)))
            continue
        if path.suffix == ".json":
            data = json.loads(text)
            stack = [data]
            while stack:
                current = stack.pop()
                if isinstance(current, dict):
                    for key, item in current.items():
                        if key in ENDPOINT_KEYS and isinstance(item, str) and item != REDACTED:
                            hits.append(str(path.relative_to(root)))
                            break
                        stack.append(item)
                elif isinstance(current, list):
                    stack.extend(current)
    return sorted(set(hits))


def write_checksums(root: Path) -> int:
    """Write `SHA256SUMS` for every file in the dataset directory."""
    lines = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name != "SHA256SUMS":
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            lines.append(f"{digest}  ./{path.relative_to(root).as_posix()}")
    (root / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/SIRA-Bench")
    args = parser.parse_args()
    root = Path(args.data)
    changed = [str(path.relative_to(root)) for path in sorted(root.rglob("*.json"))
               if redact_file(path)]
    files = write_checksums(root)
    remaining = scan(root)
    print(json.dumps({"redacted_files": changed, "checksum_entries": files,
                      "files_with_endpoints_or_absolute_paths": remaining},
                     ensure_ascii=False, indent=2))
    if remaining:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
