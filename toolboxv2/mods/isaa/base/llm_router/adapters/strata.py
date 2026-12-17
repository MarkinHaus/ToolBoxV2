"""Strata adapter: local Strata server (RTX 5070) with an OpenAI-compatible API.

Inherits from the OpenAI provider. Only extension: a reasoning suffix in the
model name controls how much the model thinks.

    strata/qwen4-35b-a3b-compact:off     no thinking (fast, for tool loops)
    strata/qwen4-35b-a3b-compact:low
    strata/qwen4-35b-a3b-compact:high    Strata default when no suffix
    strata/qwen4-35b-a3b-compact:xhigh   max thinking (for planning)

The suffix is stripped before the upstream call and sent as
``chat_template_kwargs.reasoning_effort``.
"""
from __future__ import annotations

from .openai_compat import OpenAICompatAdapter
from ..types import CompletionResult

REASONING_LEVELS = ("off", "low", "high", "xhigh")


def split_reasoning(model: str) -> tuple[str, str | None]:
    """'qwen4:off' -> ('qwen4', 'off').  'qwen4' -> ('qwen4', None)."""
    base, sep, suffix = model.rpartition(":")
    if sep and suffix in REASONING_LEVELS:
        return base, suffix
    return model, None


class StrataAdapter(OpenAICompatAdapter):
    """Local Strata server (http://127.0.0.1:8080/v1). OpenAI-compatible, no API key needed."""

    DEFAULT_BASE = "http://127.0.0.1:8080/v1"

    def __init__(self, base_url: str | None = None, **kw):
        super().__init__(base_url=base_url or self.DEFAULT_BASE, **kw)

    def build_payload(self, model: str, messages: list, tools: list | None, **kwargs) -> dict:
        base, level = split_reasoning(model)
        payload = super().build_payload(base, messages, tools, **kwargs)
        if level:
            payload["chat_template_kwargs"] = {"reasoning_effort": level}
        return payload

    def _parse_response(self, raw: dict, model: str) -> CompletionResult:
        """Parse response, extracting reasoning_content if present."""
        result = super()._parse_response(raw, model)
        choices = raw.get("choices") or []
        if choices:
            reasoning = (choices[0].get("message") or {}).get("reasoning_content")
            if reasoning:
                result.raw["reasoning_content"] = reasoning
        return result