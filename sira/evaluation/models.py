"""OpenAI-compatible and local Hugging Face model adapters."""
from __future__ import annotations

import base64
import io
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image

from sira.utils.json_utils import JsonParseError, parse_object


@dataclass
class ModelResponse:
    """Normalized response and execution metadata."""

    text: str = ""
    parsed: dict[str, Any] | None = None
    status: str = "ok"
    finish_reason: str | None = None
    usage: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "parsed": self.parsed,
            "status": self.status,
            "finish_reason": self.finish_reason,
            "usage": self.usage,
            "error": self.error,
            "raw": self.raw,
        }


def _image_data_uri(image_path: str | Path, max_side: int = 2048, quality: int = 92) -> str:
    """Encode an image as a JPEG data URI, resizing only when needed."""
    with Image.open(image_path) as source:
        image = source.convert("RGB")
        image.thumbnail((max_side, max_side))
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=quality, optimize=True)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


class OpenAICompatibleModel:
    """OpenAI-compatible chat-completions adapter."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = dict(config)
        self.name = str(config.get("name", config.get("model", "model")))
        self.model = str(config.get("model", self.name))
        self.api_key_env = str(config.get("api_key_env", "OPENAI_API_KEY"))
        self.api_key = config.get("api_key") or os.environ.get(self.api_key_env)
        if not self.api_key:
            raise ValueError(f"missing API key: set {self.api_key_env} or model.api_key")
        from openai import OpenAI

        self.client = OpenAI(
            api_key=str(self.api_key),
            base_url=config.get("base_url") or "https://api.openai.com/v1",
            timeout=float(config.get("timeout", 300)),
            max_retries=0,
        )
        self.max_retries = int(config.get("max_retries", 2))

    def _request(self, messages: list[dict[str, Any]]) -> tuple[str, dict[str, Any]]:
        options: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": int(self.config.get("max_tokens", 8000)),
        }
        if self.config.get("temperature") is not None:
            options["temperature"] = float(self.config.get("temperature", 0.0))
        if self.config.get("top_p") is not None:
            options["top_p"] = float(self.config.get("top_p"))
        if self.config.get("json_mode"):
            options["response_format"] = {"type": "json_object"}
        if self.config.get("seed") is not None:
            options["seed"] = int(self.config["seed"])
        stream = bool(self.config.get("stream", False))
        if stream:
            options["stream"] = True
            options["stream_options"] = {"include_usage": True}

        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = self.client.chat.completions.create(**options)
                if stream:
                    parts: list[str] = []
                    finish_reason = None
                    usage: dict[str, Any] = {}
                    for chunk in response:
                        if getattr(chunk, "usage", None) is not None:
                            usage = {
                                key: getattr(chunk.usage, key)
                                for key in ("prompt_tokens", "completion_tokens", "total_tokens")
                                if getattr(chunk.usage, key, None) is not None
                            }
                        for choice in getattr(chunk, "choices", []):
                            content = getattr(choice.delta, "content", None)
                            if content:
                                parts.append(content)
                            if choice.finish_reason:
                                finish_reason = choice.finish_reason
                    return "".join(parts), {"finish_reason": finish_reason, "usage": usage, "stream": True}
                choice = response.choices[0]
                usage = getattr(response, "usage", None)
                usage_dict = {
                    key: getattr(usage, key)
                    for key in ("prompt_tokens", "completion_tokens", "total_tokens")
                    if usage is not None and getattr(usage, key, None) is not None
                }
                return str(choice.message.content or ""), {
                    "finish_reason": getattr(choice, "finish_reason", None),
                    "usage": usage_dict,
                    "stream": False,
                }
            except Exception as exc:  # SDK exception hierarchy varies by version/provider
                last_error = exc
                if attempt >= self.max_retries:
                    break
                time.sleep(min(2 ** attempt, 15))
        raise RuntimeError(f"model request failed after {self.max_retries + 1} attempts: {last_error}")

    def generate(self, image_path: str | Path, system_prompt: str, payload: dict[str, Any]) -> ModelResponse:
        """Call a vision chat completion and normalize the response."""
        content = [
            {"type": "text", "text": json.dumps(payload, ensure_ascii=False)},
            {"type": "image_url", "image_url": {"url": _image_data_uri(
                image_path, int(self.config.get("image_max_side", 2048)),
                int(self.config.get("jpeg_quality", 92)))}},
        ]
        messages = []
        if system_prompt.strip():
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": content})
        return self._normalize(self._request(messages))

    def generate_text(self, system_prompt: str, payload: dict[str, Any]) -> ModelResponse:
        """Call a text-only chat completion."""
        messages = []
        if system_prompt.strip():
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": json.dumps(payload, ensure_ascii=False)})
        return self._normalize(self._request(messages))

    def _normalize(self, response: tuple[str, dict[str, Any]]) -> ModelResponse:
        text, meta = response
        finish_reason = meta.get("finish_reason")
        usage = dict(meta.get("usage", {}))
        raw = {"finish_reason": finish_reason, "usage": usage, "stream": meta.get("stream", False)}
        if not text.strip():
            return ModelResponse(text=text, status="empty_answer", finish_reason=finish_reason,
                                 usage=usage, error="empty model response", raw=raw)
        if finish_reason == "length":
            return ModelResponse(text=text, status="truncated", finish_reason=finish_reason,
                                 usage=usage, error="finish_reason=length", raw=raw)
        try:
            parsed, audit = parse_object(text, allow_repair=bool(self.config.get("allow_json_repair", True)))
            raw["parse_audit"] = audit
            if not isinstance(parsed.get("answer"), str) or not parsed["answer"].strip():
                return ModelResponse(text=text, parsed=parsed, status="format_error",
                                     finish_reason=finish_reason, usage=usage,
                                     error="missing nonempty answer field", raw=raw)
            return ModelResponse(text=text, parsed=parsed, status="ok", finish_reason=finish_reason,
                                 usage=usage, raw=raw)
        except JsonParseError as exc:
            return ModelResponse(text=text, status="format_error", finish_reason=finish_reason,
                                 usage=usage, error=str(exc), raw=raw)


    def generate_raw(self, image_path: str | Path, system_prompt: str, payload: dict[str, Any]) -> ModelResponse:
        """Call a vision model for construction and parse JSON without answer-field enforcement."""
        content = [
            {"type": "text", "text": json.dumps(payload, ensure_ascii=False)},
            {"type": "image_url", "image_url": {"url": _image_data_uri(
                image_path, int(self.config.get("image_max_side", 2048)),
                int(self.config.get("jpeg_quality", 92)))}},
        ]
        messages = []
        if system_prompt.strip():
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": content})
        return self._normalize_raw(self._request(messages))

    def generate_text_raw(self, system_prompt: str, payload: dict[str, Any]) -> ModelResponse:
        """Call a text model for construction and parse JSON without answer-field enforcement."""
        messages = []
        if system_prompt.strip():
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": json.dumps(payload, ensure_ascii=False)})
        return self._normalize_raw(self._request(messages))

    def _normalize_raw(self, response: tuple[str, dict[str, Any]]) -> ModelResponse:
        text, meta = response
        finish_reason = meta.get("finish_reason")
        usage = dict(meta.get("usage", {}))
        raw = {"finish_reason": finish_reason, "usage": usage, "stream": meta.get("stream", False)}
        if not text.strip():
            return ModelResponse(text=text, status="empty_answer", finish_reason=finish_reason,
                                 usage=usage, error="empty model response", raw=raw)
        if finish_reason == "length":
            return ModelResponse(text=text, status="truncated", finish_reason=finish_reason,
                                 usage=usage, error="finish_reason=length", raw=raw)
        try:
            parsed, audit = parse_object(text, allow_repair=bool(self.config.get("allow_json_repair", True)))
            raw["parse_audit"] = audit
            return ModelResponse(text=text, parsed=parsed, status="ok", finish_reason=finish_reason,
                                 usage=usage, raw=raw)
        except JsonParseError as exc:
            return ModelResponse(text=text, status="format_error", finish_reason=finish_reason,
                                 usage=usage, error=str(exc), raw=raw)

    def close(self) -> None:
        """Compatibility no-op."""
        return None


class TransformersModel:
    """Lazy local Hugging Face multimodal model adapter."""

    _CACHE: dict[str, tuple[Any, Any]] = {}

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = dict(config)
        self.name = str(config.get("name", "local-model"))
        self.path = str(config.get("path", ""))
        if not self.path:
            raise ValueError("local model requires `path`")

    def _load(self):
        if self.path in self._CACHE:
            return self._CACHE[self.path]
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        dtype_name = str(self.config.get("torch_dtype", "bfloat16"))
        dtype = getattr(torch, dtype_name)
        processor = AutoProcessor.from_pretrained(self.path, trust_remote_code=True)
        model = AutoModelForImageTextToText.from_pretrained(
            self.path, torch_dtype=dtype, device_map=self.config.get("device_map", "auto"),
            trust_remote_code=True,
        ).eval()
        self._CACHE[self.path] = (processor, model)
        return processor, model

    def generate(self, image_path: str | Path, system_prompt: str, payload: dict[str, Any]) -> ModelResponse:
        import torch

        processor, model = self._load()
        image = Image.open(image_path).convert("RGB")
        messages = []
        if system_prompt.strip():
            messages.append({"role": "system", "content": [{"type": "text", "text": system_prompt}]})
        messages.append({"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": json.dumps(payload, ensure_ascii=False)},
        ]})
        chat = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[chat], images=[image], return_tensors="pt", padding=True)
        device = getattr(model, "device", self.config.get("device", "cuda"))
        inputs = {key: value.to(device) for key, value in inputs.items()}
        with torch.no_grad():
            generated = model.generate(**inputs, max_new_tokens=int(self.config.get("max_tokens", 8000)),
                                       do_sample=bool(self.config.get("do_sample", False)))
        output = generated[0, inputs["input_ids"].shape[1]:]
        text = str(processor.decode(output, skip_special_tokens=True))
        return self._normalize(text)

    def generate_raw(self, image_path: str | Path, system_prompt: str, payload: dict[str, Any]) -> ModelResponse:
        """Call the local model and parse JSON without answer-field enforcement."""
        import torch

        processor, model = self._load()
        image = Image.open(image_path).convert("RGB")
        messages = []
        if system_prompt.strip():
            messages.append({"role": "system", "content": [{"type": "text", "text": system_prompt}]})
        messages.append({"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": json.dumps(payload, ensure_ascii=False)},
        ]})
        chat = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[chat], images=[image], return_tensors="pt", padding=True)
        device = getattr(model, "device", self.config.get("device", "cuda"))
        inputs = {key: value.to(device) for key, value in inputs.items()}
        with torch.no_grad():
            generated = model.generate(**inputs, max_new_tokens=int(self.config.get("max_tokens", 8000)),
                                       do_sample=bool(self.config.get("do_sample", False)))
        output = generated[0, inputs["input_ids"].shape[1]:]
        text = str(processor.decode(output, skip_special_tokens=True))
        if not text.strip():
            return ModelResponse(text=text, status="empty_answer", error="empty model response")
        try:
            parsed, audit = parse_object(text, allow_repair=bool(self.config.get("allow_json_repair", True)))
            return ModelResponse(text=text, parsed=parsed, status="ok", raw={"parse_audit": audit})
        except JsonParseError as exc:
            return ModelResponse(text=text, status="format_error", error=str(exc))

    def _normalize(self, text: str) -> ModelResponse:
        if not text.strip():
            return ModelResponse(text=text, status="empty_answer", error="empty model response")
        try:
            parsed, audit = parse_object(text, allow_repair=bool(self.config.get("allow_json_repair", True)))
            if not isinstance(parsed.get("answer"), str) or not parsed["answer"].strip():
                return ModelResponse(text=text, parsed=parsed, status="format_error",
                                     error="missing nonempty answer field", raw={"parse_audit": audit})
            return ModelResponse(text=text, parsed=parsed, status="ok", raw={"parse_audit": audit})
        except JsonParseError as exc:
            return ModelResponse(text=text, status="format_error", error=str(exc))


def build_model(config: dict[str, Any]) -> OpenAICompatibleModel | TransformersModel:
    """Build a model adapter from configuration."""
    model_type = str(config.get("type", "openai")).lower()
    if model_type in {"openai", "api", "openai_compatible"}:
        return OpenAICompatibleModel(config)
    if model_type in {"local", "transformers", "hf"}:
        return TransformersModel(config)
    raise ValueError(f"unknown model type: {model_type}")
