"""Question-conditioned image-variant construction and review."""
from __future__ import annotations

import base64
import os
from pathlib import Path
from typing import Any

import httpx
from PIL import Image

from sira.construction.builder import BuildError, ConstructionClient
from sira.data.source import SourceRecord
from sira.utils.io import write_json


class ImageEditClient:
    """OpenAI-compatible image edit client."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.model = str(config.get("model", "gpt-image-2"))
        self.base_url = str(config.get("base_url", "https://api.openai.com/v1")).rstrip("/")
        key_env = str(config.get("api_key_env", "OPENAI_API_KEY"))
        self.api_key = config.get("api_key") or os.environ.get(key_env)
        if not self.api_key:
            raise ValueError(f"missing image-edit API key: set {key_env}")

    def edit(self, image_path: str | Path, instruction: str, output_path: str | Path) -> Path:
        """Edit an image and write the returned PNG to output_path."""
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with Path(image_path).open("rb") as stream:
            files = {"image": (Path(image_path).name, stream, "image/png")}
            data = {"model": self.model, "prompt": instruction, "response_format": "b64_json"}
            response = httpx.post(
                f"{self.base_url}/images/edits",
                headers={"Authorization": f"Bearer {self.api_key}"},
                files=files,
                data=data,
                timeout=float(self.config.get("timeout", 300)),
            )
        response.raise_for_status()
        payload = response.json()
        item = (payload.get("data") or [{}])[0]
        if item.get("b64_json"):
            destination.write_bytes(base64.b64decode(item["b64_json"]))
        elif item.get("url"):
            image_response = httpx.get(item["url"], timeout=120)
            image_response.raise_for_status()
            destination.write_bytes(image_response.content)
        else:
            raise RuntimeError("image edit response has neither b64_json nor url")
        return destination


def _contact_sheet(original: str | Path, edited: str | Path, destination: str | Path,
                   max_side: int = 900) -> Path:
    """Create a left-original/right-edited contact sheet for visual review."""
    left = Image.open(original).convert("RGB")
    right = Image.open(edited).convert("RGB")
    left.thumbnail((max_side, max_side))
    right.thumbnail((max_side, max_side))
    height = max(left.height, right.height)
    canvas = Image.new("RGB", (left.width + right.width + 20, height), "white")
    canvas.paste(left, (0, 0))
    canvas.paste(right, (left.width + 20, 0))
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)
    return path


class ImageVariantBuilder:
    """Plan, screen, edit, and review one image variant."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.prompt_root = Path(config.get("prompt_root", "sira/prompts/construction"))
        self.planner = ConstructionClient(dict(config["planner"]), self.prompt_root)
        self.screener = ConstructionClient(dict(config["screener"]), self.prompt_root) if config.get("screener") else self.planner
        self.reviewer = ConstructionClient(dict(config["reviewer"]), self.prompt_root) if config.get("reviewer") else self.planner
        self.editor = ImageEditClient(dict(config["editor"]))

    def generate(self, source: SourceRecord, case: dict[str, Any], image_path: str | Path,
                 work_dir: str | Path) -> tuple[dict[str, Any], dict[str, Any]] | None:
        """Return `(variant_record, variant_qa)` or None if no valid edit exists."""
        reasoning = case["qa"]["reasoning"]
        job = {
            "pair_id": f"{source.image_id}:reasoning",
            "image_id": source.image_id,
            "original_image": str(image_path),
            "qa": reasoning,
            "normal_text": case["text_conditions"]["original"],
            "domain": source.domain,
        }
        plans = self.planner.call("image_plan", image_path, {
            **job,
            "max_candidates": int(self.config.get("max_candidates", 3)),
            "operation_types": self.config.get("operation_types", ["MODIFY", "ADD", "REMOVE", "SWAP"]),
            "schema_feedback": "",
        })
        candidates = plans.get("candidates") or []
        if not isinstance(candidates, list):
            raise BuildError("image_plan", "candidates must be a list", plans)
        selected = None
        screen = None
        for candidate in candidates:
            screen = self.screener.call("image_screen", image_path, {"job": job, "plan": candidate})
            if screen.get("valid") is True:
                selected = candidate
                break
        if selected is None:
            return None
        output = Path(work_dir) / "variants" / f"{source.image_id}.png"
        edited = self.editor.edit(image_path, str(selected["surgical_instruction"]), output)
        preview = _contact_sheet(image_path, edited, Path(work_dir) / "previews" / f"{source.image_id}.png",
                                 int(self.config.get("preview_max_side", 900)))
        review = self.reviewer.call("image_review", preview, {"job": job, "plan": selected})
        if review.get("valid") is not True:
            write_json(Path(work_dir) / "rejected" / f"{source.image_id}.json",
                       {"plan": selected, "screen": screen, "review": review})
            return None
        variant = {
            "name": str(self.config.get("name", "gpt_image_2")),
            "path": str(edited),
            "image_sha256": "",
            "review_status": "model_reviewed",
            "scope": "reasoning_only",
        }
        variant_qa = {
            "original_qa": reasoning,
            "plan": selected,
            "expected_edited_answer": selected.get("expected_edited_answer"),
            "edited_answer": review.get("edited_observed_answer"),
            "answer_status": "model_observed_not_expert_verified",
            "review": review,
            "planner_model": self.config["planner"].get("model"),
            "editor_model": self.config["editor"].get("model"),
        }
        write_json(Path(work_dir) / "accepted" / f"{source.image_id}.json",
                   {"variant": variant, "variant_qa": variant_qa})
        return variant, variant_qa
