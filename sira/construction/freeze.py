"""Freeze constructed cases into the canonical SIRA-Bench layout."""
from __future__ import annotations

import shutil
from collections import Counter
from pathlib import Path
from typing import Any

from sira.data.source import SourceRecord, write_sources
from sira.utils.hashing import sha256_file, sha256_json
from sira.utils.io import write_json
from sira.utils.paths import ensure_dir, relative_posix

TEXT_FILES = {
    "original": "original.json",
    "full_mismatch": "full_mismatch.json",
    "local_conflict": "local_conflict.json",
    "systematic_conflict": "systematic_conflict.json",
}
QA_FILES = {
    "recognition": "recognition.json",
    "verification": "verification.json",
    "reasoning": "reasoning.json",
    "reasoning_image_variant": "reasoning_image_variant.json",
}


def freeze_benchmark(cases: list[dict[str, Any]], sources: list[SourceRecord],
                     output_root: str | Path, *, name: str = "SIRA-Bench",
                     source_root: str | Path | None = None,
                     require_full_quota: bool = True) -> dict[str, Any]:
    """Write benchmark.json, source.jsonl, text/QA tables, images, and MANIFEST."""
    output = ensure_dir(Path(output_root).resolve())
    input_root = Path(source_root).resolve() if source_root else output
    images_dir = ensure_dir(output / "images")
    variants_dir = ensure_dir(output / "image_variants" / "gpt_image_2")
    texts_dir = ensure_dir(output / "texts")
    qa_dir = ensure_dir(output / "qa")
    source_by_id = {source.image_id: source for source in sources}
    if len(source_by_id) != len(sources):
        raise ValueError("duplicate source image_id")

    text_tables: dict[str, dict[str, Any]] = {condition: {} for condition in TEXT_FILES}
    qa_tables: dict[str, dict[str, Any]] = {task: {} for task in QA_FILES}
    samples: list[dict[str, Any]] = []
    source_rows: list[SourceRecord] = []
    domains = Counter()
    forms = Counter()
    missing_variants = []

    for entry in cases:
        case = entry["case"]
        image_id = str(case["image_id"])
        if image_id not in source_by_id:
            raise ValueError(f"case has no source record: {image_id}")
        source = source_by_id[image_id]
        source_image = source.image_path(input_root)
        image_name = image_id + source_image.suffix
        destination = images_dir / image_name
        if not destination.is_file():
            shutil.copy2(source_image, destination)
        image_digest = sha256_file(destination)
        if image_digest != source.image_sha256:
            raise ValueError(f"source image changed: {image_id}")

        for condition in TEXT_FILES:
            text_tables[condition][image_id] = case["text_conditions"][condition]
        for task in ("recognition", "verification", "reasoning"):
            qa_tables[task][image_id] = case["qa"][task]

        variant_record = None
        variant = entry.get("variant")
        variant_qa = entry.get("variant_qa")
        if variant:
            variant_source = Path(str(variant["path"]))
            if not variant_source.is_file():
                raise FileNotFoundError(variant_source)
            variant_name = image_id + variant_source.suffix
            variant_destination = variants_dir / variant_name
            if not variant_destination.is_file():
                shutil.copy2(variant_source, variant_destination)
            variant_digest = sha256_file(variant_destination)
            variant_record = {
                "name": "gpt_image_2",
                "path": relative_posix(variant_destination, output),
                "image_sha256": variant_digest,
                "review_status": variant.get("review_status", "model_reviewed"),
                "scope": "reasoning_only",
                "qa": {"path": f"qa/{QA_FILES['reasoning_image_variant']}", "key": image_id},
            }
            if variant_qa is not None:
                qa_tables["reasoning_image_variant"][image_id] = variant_qa
        else:
            missing_variants.append(image_id)

        domains[case["domain"]] += 1
        forms[case["form"]] += 1
        qa_refs = {task: {"path": f"qa/{QA_FILES[task]}", "key": image_id}
                   for task in ("recognition", "verification", "reasoning")}
        if variant_qa is not None:
            qa_refs["reasoning_image_variant"] = {
                "path": f"qa/{QA_FILES['reasoning_image_variant']}", "key": image_id
            }
        samples.append({
            "image_id": image_id,
            "paper_id": case["paper_id"],
            "domain": case["domain"],
            "form": case["form"],
            "image": relative_posix(destination, output),
            "image_sha256": image_digest,
            "texts": {condition: {"path": f"texts/{TEXT_FILES[condition]}", "key": image_id}
                      for condition in TEXT_FILES},
            "qa": qa_refs,
            "image_variant": variant_record,
            "manifest": entry.get("manifest", {}),
        })
        source_rows.append(SourceRecord(
            image_id=image_id,
            paper_id=source.paper_id,
            domain=source.domain,
            form=source.form,
            image=relative_posix(destination, output),
            image_sha256=image_digest,
            caption=source.caption,
            reference=source.reference,
            origin=source.origin,
            metadata=source.metadata,
        ))

    if require_full_quota:
        if len(samples) != 720:
            raise ValueError(f"expected 720 samples, found {len(samples)}")
        for form in ("multiple_choice", "short_answer", "numeric"):
            if forms[form] != 240:
                raise ValueError(f"expected 240 {form}, found {forms[form]}")
        if len(domains) != 8:
            raise ValueError(f"expected 8 domains, found {len(domains)}")

    for condition, filename in TEXT_FILES.items():
        write_json(texts_dir / filename, text_tables[condition])
    for task, filename in QA_FILES.items():
        if qa_tables[task]:
            write_json(qa_dir / filename, qa_tables[task])

    index = {
        "schema_version": 2,
        "name": name,
        "sample_count": len(samples),
        "tasks": ["recognition", "verification", "reasoning"],
        "text_conditions": list(TEXT_FILES),
        "samples": samples,
    }
    write_json(output / "benchmark.json", index)
    write_sources(output / "source.jsonl", source_rows)

    manifest = {
        "name": name,
        "version": "1.0.0",
        "sample_count": len(samples),
        "source_count": len(source_rows),
        "domains": dict(sorted(domains.items())),
        "forms": dict(sorted(forms.items())),
        "image_variants": len(samples) - len(missing_variants),
        "missing_image_variants": missing_variants,
        "not_applicable_systematic_conflict": sum(
            1 for sample in samples
            if text_tables["systematic_conflict"][sample["image_id"]].get("status") == "not_applicable"
        ),
        "files": {
            "benchmark.json": sha256_json(index),
            "source.jsonl": sha256_file(output / "source.jsonl"),
        },
    }
    write_json(output / "MANIFEST.json", manifest)
    return manifest
