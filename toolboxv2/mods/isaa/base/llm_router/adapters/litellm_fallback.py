"""LiteLLM fallback adapter. Lazy-imports litellm."""
from __future__ import annotations
from typing import AsyncIterator, TYPE_CHECKING

from ..adapter import ProviderAdapter
from ..types import (
    CompletionResult, StreamChunk, EmbedResult,
    ToolCallData, UsageData, ProviderError,
)
from ..tool_calls import ToolCallStream, fit_history, whole_calls

if TYPE_CHECKING:
    import aiohttp


class LiteLLMFallbackAdapter(ProviderAdapter):
    """Lazy-imports litellm. Used when no native adapter matches."""

    def __init__(self):
        super().__init__(base_url="")
        self._litellm = None

    def _ensure(self):
        if self._litellm is None:
            try:
                import litellm
            except ImportError as e:
                # litellm is an optional emergency fallback, not a dependency.
                raise ProviderError(
                    "litellm is not installed. It is only needed as a fallback for "
                    "providers without a native adapter (model needs a known prefix "
                    "such as 'openrouter/', 'anthropic/', 'zai/'). "
                    "Install it with: pip install litellm",
                    status_code=0, body=str(e), model="",
                ) from e
            litellm.drop_params = True
            self._litellm = litellm

    def _convert_usage(self, usage) -> UsageData:
        if not usage:
            return UsageData()
        return UsageData(
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
            total_tokens=getattr(usage, "total_tokens", 0) or 0,
        )

    @staticmethod
    def _plain(tool_calls) -> list[dict]:
        """litellm-Objekte in das Format des Anbieters."""
        return [{"id": getattr(tc, "id", None), "index": getattr(tc, "index", None),
                 "function": {"name": getattr(tc.function, "name", None), "arguments": getattr(tc.function, "arguments", None)}
                 if tc.function else {}} for tc in tool_calls or []]

    def _convert_tool_calls(self, tool_calls) -> list[ToolCallData] | None:
        return whole_calls(self._plain(tool_calls)) or None

    async def complete(self, session: 'aiohttp.ClientSession', api_key: str,
                       model: str, messages: list, tools: list | None,
                       **kwargs) -> CompletionResult:
        self._ensure()
        kw = {k: v for k, v in kwargs.items() if v is not None}
        if tools:
            kw["tools"] = tools
        try:
            resp = await self._litellm.acompletion(model=model, messages=fit_history(messages, self.KEEPS), **kw)
        except Exception as e:
            raise ProviderError(str(e), status_code=getattr(e, "status_code", 0),
                                body=str(e), model=model) from e
        choice = resp.choices[0]
        msg = choice.message
        return CompletionResult(
            content=msg.content,
            tool_calls=self._convert_tool_calls(getattr(msg, "tool_calls", None)),
            finish_reason=choice.finish_reason or "stop",
            usage=self._convert_usage(resp.usage),
            model=getattr(resp, "model", model),
            raw=resp.model_dump() if hasattr(resp, "model_dump") else {},
        )

    async def stream(self, session: 'aiohttp.ClientSession', api_key: str,
                     model: str, messages: list, tools: list | None,
                     metrics=None, **kwargs) -> AsyncIterator[StreamChunk]:
        self._ensure()
        kw = {k: v for k, v in kwargs.items() if v is not None}
        if tools:
            kw["tools"] = tools
        try:
            resp = await self._litellm.acompletion(model=model, messages=fit_history(messages, self.KEEPS),
                                                    stream=True, **kw)
        except Exception as e:
            raise ProviderError(str(e), status_code=getattr(e, "status_code", 0),
                                body=str(e), model=model) from e
        calls = ToolCallStream()
        async for chunk in resp:
            delta = chunk.choices[0].delta if chunk.choices else None
            first, *more = calls.feed(self._plain(getattr(delta, "tool_calls", None))) or [None]
            out = [StreamChunk(content=getattr(delta, "content", None), reasoning=getattr(delta, "reasoning_content", None),
                               tool_call_delta=first), *(StreamChunk(tool_call_delta=d) for d in more)]
            out[-1].finish_reason = chunk.choices[0].finish_reason if chunk.choices else None
            out[-1].usage = self._convert_usage(getattr(chunk, "usage", None))
            for sc in out:
                yield sc

    async def embed(self, session: 'aiohttp.ClientSession', api_key: str,
                    model: str, texts: list[str], **kwargs) -> EmbedResult:
        self._ensure()
        try:
            resp = await self._litellm.aembedding(model=model, input=texts, **kwargs)
        except Exception as e:
            raise ProviderError(str(e), status_code=getattr(e, "status_code", 0),
                                body=str(e), model=model) from e
        embeddings = [item["embedding"] for item in resp.data]
        return EmbedResult(
            embeddings=embeddings,
            usage=self._convert_usage(resp.usage),
            model=getattr(resp, "model", model),
        )
