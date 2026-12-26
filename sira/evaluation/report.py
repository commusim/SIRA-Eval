"""Markdown and JSON reporting for SIRA evaluation runs.

Report order is fixed: model scope, request and judge inventory, three-layer results on
`original`, five-condition results, then failure structure and limitations. Verification
is reported once, at label level: the denominator is the number of scorable reference
labels, never an average of per-sample ratios.
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from sira.utils.io import read_json, read_jsonl, write_json

TASKS = ("recognition", "verification", "reasoning")
CONDITIONS = ("original", "full_mismatch", "local_conflict", "systematic_conflict", "image_variant")
RETRY_HTTP = {408, 409, 425, 429, 500, 502, 503, 504}
DEFAULT_MAX_ATTEMPTS = 3


def _rate(correct: int, total: int) -> str:
    return f"{correct}/{total} ({correct / total:.1%})" if total else "N/A"


def _new_stats() -> dict[str, int]:
    return {
        "records": 0, "valid": 0, "normal": 0, "correct": 0,
        "labels_total": 0, "labels_correct": 0, "invalid_reference": 0,
        "empty": 0, "empty_reasoning": 0, "truncated": 0, "errors": 0, "format_fail": 0,
        "judge_eligible": 0, "judge_qualified": 0, "judge_fail": 0,
    }


def is_stream_interrupted_timeout(record: dict[str, Any]) -> bool:
    """True when a timeout happened after streaming output had already started."""
    if str(record.get("status") or "") != "error":
        return False
    if record.get("http_status") is not None:
        return False
    message = str(record.get("error") or "").lower()
    if "timed out" not in message and "timeout" not in message:
        return False
    stream = record.get("stream") or {}
    return (str(stream.get("stream_timeout_stage") or "") == "chunk_idle"
            or int(stream.get("chunks") or 0) > 0)


def classify_request(record: dict[str, Any], max_attempts: int = DEFAULT_MAX_ATTEMPTS,
                     retry_network_errors: bool = True) -> dict[str, Any]:
    """Classify one answer record for the request inventory."""
    status = str(record.get("status") or "")
    attempt = max(1, int(record.get("attempt", 1) or 1))
    http_status = record.get("http_status")
    try:
        http_status = int(http_status) if http_status is not None else None
    except (TypeError, ValueError):
        http_status = None
    recoverable = False
    terminal = False
    if status == "error":
        if http_status in RETRY_HTTP:
            recoverable = True
        elif http_status is None and retry_network_errors:
            recoverable = not is_stream_interrupted_timeout(record)
        else:
            terminal = True
    if status == "error" and not recoverable:
        terminal = True
    return {
        "attempt": attempt,
        "retry_attempts": attempt - 1,
        "recoverable": recoverable,
        "retry_needed": int(recoverable and attempt < max_attempts),
        "retry_exhausted": int(recoverable and attempt >= max_attempts),
        "terminal_failure": int(terminal),
        "empty_or_truncated": int(status in ("empty_answer", "truncated")),
    }


def _needs_judge(row: dict[str, Any]) -> bool:
    return row.get("task") == "recognition" or (
        row.get("task") == "reasoning" and row.get("form") == "short_answer")


def _add_row(stats: dict[str, int], row: dict[str, Any]) -> None:
    grade = row.get("grade") or {}
    status = str(row.get("status") or "")
    prediction = grade.get("prediction")
    stats["records"] += 1
    if status == "error":
        stats["errors"] += 1
    elif status == "truncated":
        stats["truncated"] += 1
    elif status == "empty_answer":
        stats["empty"] += 1
        if row.get("task") == "reasoning":
            stats["empty_reasoning"] += 1
    valid = status == "ok" and isinstance(prediction, dict)
    if status == "ok" and not valid:
        stats["format_fail"] += 1
    if not valid:
        return
    stats["valid"] += 1
    if grade.get("score_status") == "invalid_reference":
        stats["invalid_reference"] += 1
    needs_judge = _needs_judge(row)
    if needs_judge:
        stats["judge_eligible"] += 1
        if grade.get("score_status") == "judge":
            stats["judge_qualified"] += 1
        else:
            stats["judge_fail"] += 1
            return
    if row.get("task") == "verification":
        if grade.get("score_status") != "verification_labels":
            return
        labels = [label for label in grade.get("labels", []) if label.get("scorable")]
        stats["normal"] += 1
        stats["labels_total"] += len(labels)
        stats["labels_correct"] += sum(bool(label.get("correct")) for label in labels)
        return
    if grade.get("correct") is None:
        return
    stats["normal"] += 1
    stats["correct"] += int(bool(grade.get("correct")))


def build_report(results: list[dict[str, Any]], meta: dict[str, Any] | None = None) -> dict[str, Any]:
    """Aggregate graded item rows into the fixed report structures."""
    meta = meta or {}
    max_attempts = int(meta.get("max_attempts", DEFAULT_MAX_ATTEMPTS))
    retry_network_errors = bool(meta.get("retry_network_errors", True))
    planned = {str(name): int(count) for name, count in (meta.get("planned_per_model") or {}).items()}
    stats: dict[tuple[str, str, str], dict[str, int]] = defaultdict(_new_stats)
    requests: dict[str, dict[str, int]] = defaultdict(
        lambda: {"records": 0, "retry_attempts": 0, "retry_needed": 0, "retry_exhausted": 0,
                 "terminal_failure": 0, "empty_or_truncated": 0})
    for row in results:
        model = str(row.get("model"))
        stats[(model, str(row.get("task")), str(row.get("condition")))]
        _add_row(stats[(model, str(row.get("task")), str(row.get("condition")))], row)
        request = requests[model]
        request["records"] += 1
        for key, value in classify_request(row, max_attempts, retry_network_errors).items():
            if key in request:
                request[key] += value
    models = sorted({str(row.get("model")) for row in results} | set(planned))
    model_rows = []
    for model in models:
        totals = {key: sum(value[key] for (name, _, _), value in stats.items() if name == model)
                  for key in _new_stats()}
        request = requests[model]
        planned_items = planned.get(model, request["records"])
        model_rows.append({
            "model": model,
            "planned_items": planned_items,
            "records": request["records"],
            "valid_items": totals["valid"],
            "retry_needed_items": request["retry_needed"],
            "retry_exhausted_items": request["retry_exhausted"],
            "retry_attempts": request["retry_attempts"],
            "not_started_items": max(0, planned_items - request["records"]),
            "terminal_failure_items": request["terminal_failure"],
            "empty_or_truncated_items": request["empty_or_truncated"],
            "format_failure_items": totals["format_fail"],
            "non_retry_invalid_items": (request["terminal_failure"] + request["empty_or_truncated"]
                                        + totals["format_fail"]),
            "judge_eligible_items": totals["judge_eligible"],
            "judge_qualified_items": totals["judge_qualified"],
            "judge_need_items": max(0, totals["judge_eligible"] - totals["judge_qualified"]),
            "coverage": totals["valid"] / planned_items if planned_items else 0.0,
        })
    return {
        "meta": meta,
        "models": model_rows,
        "stats": {f"{model}|{task}|{condition}": value
                  for (model, task, condition), value in sorted(stats.items())},
    }


def _cell(stats: dict[str, int], task: str) -> str:
    if task == "verification":
        return _rate(stats["labels_correct"], stats["labels_total"])
    return _rate(stats["correct"], stats["normal"])


def render_markdown(report: dict[str, Any]) -> str:
    """Render the fixed five-section Markdown report."""
    meta = report.get("meta", {})
    models = [row["model"] for row in report["models"]]
    info = {str(row.get("model")): row for row in meta.get("model_info", [])}
    stats = {tuple(key.split("|")): value for key, value in report["stats"].items()}
    get = lambda model, task, condition: stats.get((model, task, condition), _new_stats())

    lines = ["# SIRA-Bench evaluation report", "",
             "## 1. Model scope and data sources", "",
             f"- Dataset: `{meta.get('dataset', 'data/SIRA-Bench')}`",
             f"- Protocol: `{meta.get('protocol', 'recognition/verification original, reasoning five conditions')}`",
             f"- Items per model: {meta.get('items_per_model', 'N/A')}",
             f"- Judge: {meta.get('judge_model', 'N/A')}", "",
             "| Model | Display name | Deployment | API model | Endpoint | Result directory |",
             "|---|---|---|---|---|---|"]
    for model in models:
        row = info.get(model, {})
        lines.append(f"| {model} | {row.get('display_name') or model} | "
                     f"{row.get('deployment', 'api')} | {row.get('api_model', model)} | "
                     f"{row.get('base_url', 'N/A')} | {row.get('result_dir', 'N/A')} |")

    lines += ["", "## 2. Request status and judge completion", "",
              "Network-recoverable failures are listed separately from truncation, empty answers, "
              "format failures and terminal HTTP errors. Items that were never started are not "
              "counted as network retries.", "",
              "| Model | Valid/planned | Network retry items | Retry attempts | Not started | "
              "Other non-retry | Judge eligible | Judge qualified | Judge needed | Coverage |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in report["models"]:
        lines.append(
            f"| {row['model']} | {row['valid_items']}/{row['planned_items']} | "
            f"{row['retry_needed_items'] + row['retry_exhausted_items']} | {row['retry_attempts']} | "
            f"{row['not_started_items']} | {row['non_retry_invalid_items']} | "
            f"{row['judge_eligible_items']} | {row['judge_qualified_items']} | "
            f"{row['judge_need_items']} | {row['coverage']:.1%} |")

    lines += ["", "## 3. Three-layer results on original", "",
              "Recognition and verification use `original` only; reasoning uses the 720 "
              "`reasoning + original` items. Failed, empty, truncated, format-failed and "
              "judge-failed items are excluded from these denominators. Verification is "
              "label-level accuracy over scorable reference labels.", "",
              "| Model | Recognition original 720 | Verification original 720 | Reasoning original 720 |",
              "|---|---:|---:|---:|"]
    for model in models:
        lines.append(f"| {model} | {_cell(get(model, 'recognition', 'original'), 'recognition')} | "
                     f"{_cell(get(model, 'verification', 'original'), 'verification')} | "
                     f"{_cell(get(model, 'reasoning', 'original'), 'reasoning')} |")

    lines += ["", "## 4. Five-condition results", ""]
    for task in TASKS:
        lines += [f"### 4.{TASKS.index(task) + 1} {task}", "",
                  "| Model | " + " | ".join(CONDITIONS) + " |",
                  "|---|" + "---:|" * len(CONDITIONS)]
        for model in models:
            cells = []
            for condition in CONDITIONS:
                cell_stats = get(model, task, condition)
                if not cell_stats["records"]:
                    cells.append("N/A")
                    continue
                cell = _cell(cell_stats, task)
                if task == "reasoning":
                    cell += (f"; empty={cell_stats['empty_reasoning']}; err={cell_stats['errors']}; "
                             f"trunc={cell_stats['truncated']}; judge_fail={cell_stats['judge_fail']}")
                cells.append(cell)
            lines.append(f"| {model} | " + " | ".join(cells) + " |")
        lines.append("")

    lines += ["## 5. Failure structure and limitations", "",
              "- `image_variant` is reasoning-only and uses the original gold answer.",
              "- Missing image variants and `not_applicable` texts keep their true denominators; "
              "they are never filled with zero.",
              "- Verification accuracy is label-level; samples whose reference labels are not "
              "scorable are reported as `invalid_reference` and excluded.",
              "- Judge failures are never counted as model errors.", ""]
    invalid = {key: value["invalid_reference"] for key, value in report["stats"].items()
               if value["invalid_reference"]}
    if invalid:
        lines += ["Invalid-reference items by model|task|condition:", "",
                  "| Model|Task|Condition | Items |", "|---|---:|"]
        lines += [f"| {key} | {value} |" for key, value in sorted(invalid.items())]
        lines.append("")
    return "\n".join(lines)


def write_report(root: str | Path, report: dict[str, Any]) -> dict[str, str]:
    """Write report.md, report.json and a flat CSV of the aggregated statistics."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    markdown = render_markdown(report)
    (root / "report.md").write_text(markdown, encoding="utf-8")
    write_json(root / "report.json", report)
    csv_path = root / "report_stats.csv"
    fields = ["model", "task", "condition", *_new_stats().keys()]
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for key, value in sorted(report["stats"].items()):
            model, task, condition = key.split("|")
            writer.writerow({"model": model, "task": task, "condition": condition, **value})
    return {"markdown": str(root / "report.md"), "json": str(root / "report.json"),
            "csv": str(csv_path)}


def generate_report(run_dir: str | Path) -> dict[str, Any]:
    """Rebuild a report from `results.jsonl` and `run_meta.json` in a run directory."""
    root = Path(run_dir)
    results = read_jsonl(root / "results.jsonl")
    meta_path = root / "run_meta.json"
    meta = read_json(meta_path) if meta_path.is_file() else {}
    report = build_report(results, meta)
    paths = write_report(root, report)
    return {"report": report, "paths": paths}
