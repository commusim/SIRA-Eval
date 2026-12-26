"""Export an item-level CSV from a run directory for review."""
from __future__ import annotations

import sys
from pathlib import Path as _Path

sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
import csv
import gzip
import json
from pathlib import Path

from sira.utils.io import iter_jsonl, resolve_jsonl

FIELDS = ["model", "image_id", "task", "condition", "form", "domain", "status", "attempt",
          "http_status", "error", "parse_method", "score_status", "correct",
          "labels_correct", "labels_total", "judge_correct", "judge_model", "answer"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--include-answer", action="store_true")
    args = parser.parse_args()
    source = resolve_jsonl(Path(args.run_dir) / "results.jsonl")
    fields = FIELDS if args.include_answer else [f for f in FIELDS if f != "answer"]
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if out.name.endswith(".gz") else open
    with opener(out, "wt", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in iter_jsonl(source):
            grade = row.get("grade") or {}
            labels = [label for label in grade.get("labels", []) if label.get("scorable")]
            judge = grade.get("judge") or {}
            record = {
                "model": row.get("model"),
                "image_id": row.get("image_id"),
                "task": row.get("task"),
                "condition": row.get("condition"),
                "form": row.get("form"),
                "domain": row.get("domain"),
                "status": row.get("status"),
                "attempt": row.get("attempt"),
                "http_status": row.get("http_status"),
                "error": row.get("error"),
                "parse_method": (grade.get("parse_audit") or {}).get("method"),
                "score_status": grade.get("score_status"),
                "correct": grade.get("correct"),
                "labels_correct": sum(bool(label.get("correct")) for label in labels),
                "labels_total": len(labels),
                "judge_correct": (judge.get("grade") or {}).get("correct") if isinstance(judge, dict) else None,
                "judge_model": judge.get("judge_model") if isinstance(judge, dict) else None,
                "answer": row.get("answer"),
            }
            writer.writerow({key: record[key] for key in fields})
    print(json.dumps({"output": str(out), "fields": fields}, ensure_ascii=False))


if __name__ == "__main__":
    main()
