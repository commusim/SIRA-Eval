"""Audit a SIRA-Bench release and write review material.

Outputs (under `--output`):
- `benchmark_audit.json` / `benchmark_audit.md`: counts, quotas, hash checks, label statistics;
- `benchmark_cases.csv`: one row per sample for spot checks;
- `benchmark_preview.md`: one full case per domain for reading.
"""
from __future__ import annotations

import sys
from pathlib import Path as _Path

sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

from sira.data.benchmark import load_benchmark
from sira.evaluation.graders import VerificationPrefixMatcher
from sira.utils.hashing import sha256_file
from sira.utils.io import write_json

TEXT_CONDITIONS = ("original", "full_mismatch", "local_conflict", "systematic_conflict")


def audit(data_root: str, output: str) -> dict[str, Any]:
    dataset = load_benchmark(data_root)
    root = Path(data_root)
    matcher = VerificationPrefixMatcher()
    manifest = json.loads((root / "MANIFEST.json").read_text(encoding="utf-8"))
    errors: list[str] = []
    image_mismatch: list[str] = []
    variant_mismatch: list[str] = []
    missing_variant: list[str] = []
    not_applicable: dict[str, list[str]] = {condition: [] for condition in TEXT_CONDITIONS}
    label_counts: Counter[str] = Counter()
    unscorable_labels: list[dict[str, str]] = []
    rows: list[dict[str, Any]] = []
    preview: list[dict[str, Any]] = []
    seen_domains: set[str] = set()

    for sample in dataset.samples:
        case = dataset.case(sample["image_id"])
        if sha256_file(case["image_path"]) != case["image_sha256"]:
            image_mismatch.append(sample["image_id"])
        variant = case.get("image_variant")
        variant_path = variant["resolved_path"] if variant else ""
        if variant:
            if sha256_file(variant_path) != str(variant.get("image_sha256", "")):
                variant_mismatch.append(sample["image_id"])
        else:
            missing_variant.append(sample["image_id"])
        available = []
        for condition in TEXT_CONDITIONS:
            text = case["text_conditions"].get(condition)
            if isinstance(text, dict) and text.get("status") == "not_applicable":
                not_applicable[condition].append(sample["image_id"])
                continue
            available.append(condition)
        verification = case["qa"].get("verification", {})
        label_ids = list(verification.get("Q", {}))
        reference = verification.get("A", {}).get("original", {})
        for key, value in reference.items():
            extracted = matcher.extract(str(value))
            label_counts[extracted["status"] if extracted["status"] != "ok" else extracted["label"]] += 1
            if extracted["status"] != "ok":
                unscorable_labels.append({
                    "image_id": sample["image_id"], "id": key, "status": extracted["status"],
                    "prefix": extracted["prefix"][:120],
                })
        reasoning = case["qa"].get("reasoning", {})
        if sample["form"] == "numeric" and not isinstance(reasoning.get("numeric_grading"), dict):
            errors.append(f"{sample['image_id']}: numeric sample without numeric_grading")
        for task in ("recognition", "verification", "reasoning"):
            if not case["qa"].get(task):
                errors.append(f"{sample['image_id']}: missing {task} QA")
        rows.append({
            "image_id": sample["image_id"],
            "paper_id": sample.get("paper_id", ""),
            "domain": sample["domain"],
            "form": sample["form"],
            "image": sample["image"],
            "image_sha256": sample["image_sha256"],
            "image_variant": variant["path"] if variant else "",
            "variant_sha256": variant.get("image_sha256", "") if variant else "",
            "text_conditions": "|".join(available),
            "verification_ids": "|".join(label_ids),
            "caption_chars": len(str(case["text_conditions"]["original"].get("caption") or "")),
            "reference_chars": len(str(case["text_conditions"]["original"].get("reference") or "")),
        })
        if sample["domain"] not in seen_domains:
            seen_domains.add(sample["domain"])
            preview.append({
                "image_id": sample["image_id"],
                "domain": sample["domain"],
                "form": sample["form"],
                "image": sample["image"],
                "recognition_question": case["qa"]["recognition"].get("question", ""),
                "recognition_answer": case["qa"]["recognition"].get("answer", ""),
                "reasoning_question": reasoning.get("question", ""),
                "reasoning_answer": reasoning.get("answer", ""),
                "verification_items": verification.get("Q", {}),
                "verification_reference": reference,
                "caption": case["text_conditions"]["original"].get("caption", ""),
            })

    file_checks = {}
    for name, expected in manifest.get("files", {}).items():
        actual = sha256_file(root / name)
        file_checks[name] = {"expected": expected, "actual": actual, "match": actual == expected}
        if actual != expected:
            errors.append(f"{name}: sha256 differs from MANIFEST.json")

    cells = Counter((sample["domain"], sample["form"]) for sample in dataset.samples)
    report = {
        "data_root": str(root),
        "samples": len(dataset.samples),
        "domains": len({sample["domain"] for sample in dataset.samples}),
        "forms": dict(sorted(Counter(sample["form"] for sample in dataset.samples).items())),
        "cells": len(cells),
        "min_cell": min(cells.values()) if cells else 0,
        "max_cell": max(cells.values()) if cells else 0,
        "image_hash_mismatches": image_mismatch,
        "variant_hash_mismatches": variant_mismatch,
        "missing_image_variants": missing_variant,
        "not_applicable": {key: len(value) for key, value in not_applicable.items()},
        "verification_reference_labels": dict(sorted(label_counts.items())),
        "unscorable_reference_labels": unscorable_labels,
        "manifest_files": file_checks,
        "errors": errors,
    }
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "benchmark_audit.json", report)
    with (out / "benchmark_cases.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# SIRA-Bench audit", "",
             f"- Samples: {report['samples']} ({report['domains']} domains, cells {report['cells']}, "
             f"per-cell {report['min_cell']}–{report['max_cell']})",
             f"- Forms: {report['forms']}",
             f"- Image hash mismatches: {len(image_mismatch)}",
             f"- Variant hash mismatches: {len(variant_mismatch)}",
             f"- Missing image variants: {len(missing_variant)}",
             f"- Not-applicable texts: {report['not_applicable']}",
             f"- Verification reference labels: {report['verification_reference_labels']}",
             f"- Unscorable reference labels: {len(unscorable_labels)} "
             f"in {len({row['image_id'] for row in unscorable_labels})} samples "
             "(label is not before the first comma, so the sample is reported as `invalid_reference`)",
             f"- MANIFEST files: {json.dumps({k: v['match'] for k, v in file_checks.items()})}",
             f"- Errors: {len(errors)}", "",
             "## Files", "",
             "- `benchmark_audit.json`: machine-readable audit result",
             "- `benchmark_cases.csv`: one row per sample",
             "- `benchmark_preview.md`: one full case per domain", ""]
    (out / "benchmark_audit.md").write_text("\n".join(lines), encoding="utf-8")
    preview_lines = ["# SIRA-Bench case preview", ""]
    for case in preview:
        preview_lines += [f"## {case['image_id']} ({case['domain']}, {case['form']})", "",
                          f"- Image: `{case['image']}`",
                          f"- Caption: {case['caption']}", "",
                          "### Recognition", "", case["recognition_question"], "",
                          f"Reference: {case['recognition_answer']}", "",
                          "### Reasoning", "", case["reasoning_question"], "",
                          f"Reference: {case['reasoning_answer']}", "",
                          "### Verification", ""]
        for key, question in case["verification_items"].items():
            preview_lines.append(f"- {key}: {question}")
            preview_lines.append(f"  - reference: {case['verification_reference'].get(key, '')}")
        preview_lines.append("")
    (out / "benchmark_preview.md").write_text("\n".join(preview_lines), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/SIRA-Bench")
    parser.add_argument("--output", default="audit")
    args = parser.parse_args()
    report = audit(args.data, args.output)
    print(json.dumps({key: report[key] for key in
                      ("samples", "domains", "forms", "cells", "image_hash_mismatches",
                       "variant_hash_mismatches", "not_applicable", "errors")},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
