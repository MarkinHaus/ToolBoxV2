"""OpenAI-compatible adapter via raw aiohttp. Covers Groq, Gemini, Cerebras, etc."""
from __future__ import annotations
import time
from typing import AsyncIterator, TYPE_CHECKING
from ..adapter import ProviderAdapter
from ..types import (
    CompletionResult, StreamChunk, EmbedResult,
)
from ..tool_calls import ToolCallStream
from ..stream_metrics import StreamMetrics

if TYPE_CHECKING:
    import aiohttp


class OpenAICompatAdapter(ProviderAdapter):
    """Raw aiohttp adapter for any OpenAI-compatible API.

    Usage:
        groq = OpenAICompatAdapter("https://api.groq.com/openai/v1")
        gemini = OpenAICompatAdapter("https://generativelanguage.googleapis.com/v1beta/openai")
        ollama = OpenAICompatAdapter("http://localhost:11434/v1")
    """

    CHAT_PATH = "chat/completions"
    EMBED_PATH = "embeddings"

    def __init__(self, base_url: str, default_headers: dict | None = None, keeps: tuple = ()):
        super().__init__(base_url, default_headers)
        self.KEEPS = self.KEEPS | frozenset(keeps)

    async def complete(self, session: 'aiohttp.ClientSession', api_key: str,
                       model: str, messages: list, tools: list | None,
                       **kwargs) -> CompletionResult:
        url = self.build_url(self.CHAT_PATH)
        headers = self.build_headers(api_key)
        payload = self.build_payload(model, messages, tools, **kwargs)
        payload["stream"] = False

        async with session.post(url, json=payload, headers=headers) as resp:
            await self.check_status(resp, model)
            raw = await self.read_json(resp, model)

        return self._parse_response(raw, model)

    async def stream(self, session: 'aiohttp.ClientSession', api_key: str,
                     model: str, messages: list, tools: list | None,
                     metrics: StreamMetrics | None = None,
                     **kwargs) -> AsyncIterator[StreamChunk]:
        url = self.build_url(self.CHAT_PATH)
        headers = self.build_headers(api_key)
        payload = self.build_payload(model, messages, tools, **kwargs)
        payload["stream"] = True

        if metrics:
            metrics.t_start = time.perf_counter()

        async with session.post(url, json=payload, headers=headers) as resp:
            await self.check_status(resp, model)

            calls = ToolCallStream()
            async for event in self.read_events(resp, model):
                parts = self._chunk_to_stream_chunk(event, calls)

                if metrics:
                    metrics.chunk_count += 1
                    if metrics.chunk_count == 1:
                        metrics.t_first_token = time.perf_counter()
                    if (usage := parts[-1].usage) and usage.completion_tokens:
                        metrics.token_count = usage.completion_tokens

                for sc in parts:
                    yield sc

        if metrics:
            metrics.t_end = time.perf_counter()

    async def embed(self, session: 'aiohttp.ClientSession', api_key: str,
                    model: str, texts: list[str], **kwargs) -> EmbedResult:
        url = self.build_url(self.EMBED_PATH)
        headers = self.build_headers(api_key)
        payload: dict = {"model": model, "input": texts}
        if kwargs.get("dimensions"):
            payload["dimensions"] = kwargs["dimensions"]
        if kwargs.get("input_type"):
            payload["input_type"] = kwargs["input_type"]
        if kwargs.get("encoding_format"):
            payload["encoding_format"] = kwargs["encoding_format"]

        async with session.post(url, json=payload, headers=headers) as resp:
            await self.check_status(resp, model)
            raw = await self.read_json(resp, model)

        embeddings = [item["embedding"] for item in raw.get("data", [])]
        return EmbedResult(
            embeddings=embeddings,
            usage=self.parse_usage(raw.get("usage")),
            model=raw.get("model", model),
        )

    # --- Response parsing ---

    def _parse_response(self, raw: dict, model: str) -> CompletionResult:
        """Parse a non-streaming OpenAI-format response."""
        choices = raw.get("choices") or []
        if not choices:
            return CompletionResult(
                content=None, tool_calls=None, finish_reason="stop",
                usage=self.parse_usage(raw.get("usage")), model=model, raw=raw,
            )
        choice = choices[0]
        msg = choice.get("message") or {}
        return CompletionResult(
            content=msg.get("content"),
            tool_calls=self.parse_tool_calls(msg.get("tool_calls")) or None,
            finish_reason=choice.get("finish_reason") or "stop",
            usage=self.parse_usage(raw.get("usage")),
            model=raw.get("model", model),
            raw={**raw, "reasoning_content": thought} if (thought := self._reasoning(msg)) else raw,
        )

    @staticmethod
    def _reasoning(part: dict) -> str | None:
        """DeepSeek, z.ai, vLLM: reasoning_content. Ollama, OpenRouter, Groq: reasoning."""
        text = part.get("reasoning_content") or part.get("reasoning")
        return text if isinstance(text, str) and text else None

    def _chunk_to_stream_chunk(self, chunk_dict: dict, calls: ToolCallStream) -> list[StreamChunk]:
        """Convert an SSE chunk dict to StreamChunks: one per tool call part, usually exactly one."""
        usage = self.parse_usage(chunk_dict.get("usage"))
        choices = chunk_dict.get("choices") or []
        if not choices:
            # Usage-only chunk (some providers send this at the end)
            return [StreamChunk(usage=usage)]

        choice = choices[0]
        delta = choice.get("delta") or {}
        first, *more = calls.feed(delta.get("tool_calls")) or [None]
        out = [StreamChunk(content=delta.get("content"), reasoning=self._reasoning(delta), tool_call_delta=first),
               *(StreamChunk(tool_call_delta=d) for d in more)]
        out[-1].finish_reason, out[-1].usage = choice.get("finish_reason"), usage
        return out
