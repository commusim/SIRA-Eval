"""Resumable construction pipeline from 720 selected pairs to SIRA-Bench."""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from sira.construction.builder import BenchmarkBuilder, BuildError, ConstructionClient
from sira.construction.freeze import freeze_benchmark
from sira.construction.image_variants import ImageVariantBuilder
from sira.data.source import SourceRecord, load_sources
from sira.utils.hashing import sha256_file
from sira.utils.io import append_jsonl, latest_by_key, write_json
from sira.utils.logging import get_logger, progress
from sira.utils.resume import make_signature


class ConstructionPipeline:
    """Build QA, text variants, image variants, and freeze the benchmark."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.data_root = Path(config.get("data_root", "data/SIRA-Bench")).resolve()
        self.source_path = self.data_root / config.get("source_file", "source.jsonl")
        self.run_root = Path(config.get("run_root", "runs/build")).resolve()
        self.run_root.mkdir(parents=True, exist_ok=True)
        build_cfg = dict(config.get("construction", {}))
        self.seed = int(build_cfg.get("seed", 42))
        self.prompt_root = Path(build_cfg.get("prompt_root", "sira/prompts/construction"))
        if not self.prompt_root.is_dir():
            self.prompt_root = Path(__file__).resolve().parents[1] / "prompts" / "construction"
        self.builder_cfg = {"seed": self.seed, **build_cfg}
        self.builder = BenchmarkBuilder(
            ConstructionClient(dict(build_cfg["builder"]), self.prompt_root),
            self.builder_cfg,
        )
        image_cfg = build_cfg.get("image_variant", {})
        self.image_builder = ImageVariantBuilder({**image_cfg, "prompt_root": str(self.prompt_root)}) \
            if image_cfg.get("enabled", False) else None
        self.logger = get_logger("sira.build")

    def sources(self) -> list[SourceRecord]:
        records = load_sources(self.source_path)
        ids = {record.image_id for record in records}
        if len(ids) != len(records):
            raise ValueError("duplicate source image_id")
        return records

    def _case_checkpoint(self, image_id: str) -> Path:
        return self.run_root / "cases" / f"{image_id}.json"

    def _variant_checkpoint(self, image_id: str) -> Path:
        return self.run_root / "variants" / f"{image_id}.json"

    def _signature(self, source: SourceRecord) -> str:
        model = self.builder_cfg["builder"].get("model")
        return make_signature(source.__dict__, self.scan_build_config(), model, source.image_sha256)

    def scan_build_config(self) -> dict[str, Any]:
        """Return construction settings without credentials or endpoint noise."""
        value = dict(self.builder_cfg)
        value.pop("builder", None)
        value.pop("image_variant", None)
        return value

    def build_cases(self, limit: int | None = None, workers: int = 1) -> dict[str, Any]:
        """Generate QA and text conditions for every selected source pair."""
        sources = self.sources()
        if limit:
            sources = sources[:limit]
        donors = self.sources()

        def one(source: SourceRecord) -> dict[str, Any]:
            signature = self._signature(source)
            path = self._case_checkpoint(source.image_id)
            if path.is_file():
                previous = json.loads(path.read_text(encoding="utf-8"))
                if previous.get("signature") == signature and previous.get("status") == "ok":
                    return {**previous, "resumed": True}
            image_path = source.image_path(self.data_root)
            if sha256_file(image_path) != source.image_sha256:
                raise BuildError("source", f"source image sha256 mismatch: {source.image_id}")
            try:
                case, trace = self.builder.build_case_from_paths(source, image_path, donors)
                record = {
                    "image_id": source.image_id,
                    "signature": signature,
                    "status": "ok",
                    "source": source.__dict__,
                    "case": case,
                    "manifest": trace,
                }
            except Exception as exc:
                record = {
                    "image_id": source.image_id,
                    "signature": signature,
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                }
                append_jsonl(self.run_root / "failures.jsonl", record)
            write_json(path, record)
            append_jsonl(self.run_root / "build.jsonl", record)
            return record

        results = []
        with progress(total=len(sources), desc="build QA and text variants") as bar:
            if workers <= 1:
                for source in sources:
                    results.append(one(source))
                    bar.update(1)
            else:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    futures = {pool.submit(one, source): source for source in sources}
                    for future in as_completed(futures):
                        results.append(future.result())
                        bar.update(1)
        ok = sum(record["status"] == "ok" for record in results)
        summary = {"planned": len(sources), "ok": ok, "failed": len(results) - ok,
                   "checkpoints": str(self.run_root / "cases")}
        write_json(self.run_root / "build_summary.json", summary)
        return summary

    def build_variants(self, limit: int | None = None, workers: int = 1) -> dict[str, Any]:
        """Generate and review gpt_image_2 variants for built cases."""
        if self.image_builder is None:
            return {"enabled": False, "planned": 0, "ok": 0, "failed": 0}
        sources = {source.image_id: source for source in self.sources()}
        case_records = latest_by_key(self.run_root / "build.jsonl", "image_id")
        image_ids = [image_id for image_id, record in case_records.items() if record.get("status") == "ok"]
        if limit:
            image_ids = image_ids[:limit]

        def one(image_id: str) -> dict[str, Any]:
            source = sources[image_id]
            case_record = case_records[image_id]
            path = self._variant_checkpoint(image_id)
            if path.is_file():
                previous = json.loads(path.read_text(encoding="utf-8"))
                if previous.get("status") in {"ok", "not_applicable"}:
                    return {**previous, "resumed": True}
            try:
                result = self.image_builder.generate(source, case_record["case"],
                                                     source.image_path(self.data_root), self.run_root / "image_work")
                if result is None:
                    record = {"image_id": image_id, "status": "not_applicable", "error": "no valid edit"}
                else:
                    variant, variant_qa = result
                    record = {"image_id": image_id, "status": "ok", "variant": variant, "variant_qa": variant_qa}
            except Exception as exc:
                record = {"image_id": image_id, "status": "error", "error": f"{type(exc).__name__}: {exc}"}
            write_json(path, record)
            append_jsonl(self.run_root / "variants.jsonl", record)
            return record

        results = []
        with progress(total=len(image_ids), desc="build image variants") as bar:
            if workers <= 1:
                for image_id in image_ids:
                    results.append(one(image_id))
                    bar.update(1)
            else:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    futures = [pool.submit(one, image_id) for image_id in image_ids]
                    for future in as_completed(futures):
                        results.append(future.result())
                        bar.update(1)
        ok = sum(record["status"] == "ok" for record in results)
        summary = {"enabled": True, "planned": len(image_ids), "ok": ok,
                   "not_applicable": sum(record["status"] == "not_applicable" for record in results),
                   "failed": sum(record["status"] == "error" for record in results)}
        write_json(self.run_root / "variant_summary.json", summary)
        return summary

    def freeze(self, output_root: str | Path | None = None) -> dict[str, Any]:
        """Combine case and variant checkpoints and publish a benchmark directory."""
        sources = self.sources()
        case_records = latest_by_key(self.run_root / "build.jsonl", "image_id")
        entries = []
        for source in sources:
            record = case_records.get(source.image_id)
            if not record or record.get("status") != "ok":
                raise ValueError(f"missing successful case for {source.image_id}")
            entry = {"case": record["case"], "manifest": record["manifest"]}
            variant_path = self._variant_checkpoint(source.image_id)
            if variant_path.is_file():
                variant_record = json.loads(variant_path.read_text(encoding="utf-8"))
                if variant_record.get("status") == "ok":
                    entry["variant"] = variant_record["variant"]
                    entry["variant_qa"] = variant_record["variant_qa"]
            entries.append(entry)
        destination = Path(output_root or self.config.get("publish_root", "runs/build/SIRA-Bench"))
        manifest = freeze_benchmark(entries, sources, destination, source_root=self.data_root)
        write_json(self.run_root / "freeze.json", manifest)
        return manifest

    def run(self, stages: list[str] | None = None, limit: int | None = None, workers: int = 1) -> dict[str, Any]:
        """Run `qa`, `image`, and/or `freeze` in order."""
        stages = stages or ["qa", "image", "freeze"]
        output: dict[str, Any] = {}
        if "qa" in stages or "all" in stages:
            output["build"] = self.build_cases(limit=limit, workers=workers)
        if "image" in stages or "all" in stages:
            output["variants"] = self.build_variants(limit=limit, workers=workers)
        if "freeze" in stages or "all" in stages:
            output["freeze"] = self.freeze()
        return output
