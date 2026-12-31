"""ProviderAdapter ABC — base class for all LLM provider adapters."""
from __future__ import annotations
import codecs
import json
import time
from abc import ABC, abstractmethod
from typing import AsyncIterator, TYPE_CHECKING

from .types import (
    CompletionResult, StreamChunk, EmbedResult,
    ToolCallData, UsageData, ProviderError,
)
from .stream_metrics import StreamMetrics
from .tool_calls import fit_history, whole_calls

if TYPE_CHECKING:
    import aiohttp


class ProviderAdapter(ABC):
    # True: UsageData.prompt_tokens enthaelt gecachte Tokens schon (OpenAI-Format,
    # cached_tokens ist eine Teilmenge). False: prompt_tokens zaehlt nur den
    # ungecachten Rest, die Kontextlast ist prompt + cache_read + cache_creation.
    PROMPT_TOKENS_INCLUDE_CACHE: bool = True

    ALLOWED_PARAMS: frozenset = frozenset({
        'temperature', 'top_p', 'max_tokens', 'stop', 'n',
        'presence_penalty', 'frequency_penalty', 'seed',
        'tools', 'tool_choice', 'response_format',
    })

    # Zusatzfelder, die dieser Anbieter im Verlauf zurueckhaben will: "reasoning_content" (an der Antwort),
    # "extra_content" (am Aufruf). Alle anderen werden vor dem Senden entfernt.
    KEEPS: frozenset = frozenset()

    def __init__(self, base_url: str, default_headers: dict | None = None):
        self.base_url = base_url.rstrip('/')
        self.default_headers = default_headers or {}

    def filter_params(self, kwargs: dict) -> dict:
        """Strip params not in ALLOWED_PARAMS. Remove tool_choice when tools absent."""
        filtered = {k: v for k, v in kwargs.items()
                    if k in self.ALLOWED_PARAMS and v is not None}
        # If tools is empty/None, drop tool_choice too
        if not filtered.get('tools'):
            filtered.pop('tools', None)
            filtered.pop('tool_choice', None)
        return filtered

    def build_url(self, path: str) -> str:
        return f"{self.base_url}/{path.lstrip('/')}"

    def build_headers(self, api_key: str) -> dict:
        """Default: Bearer token. Subclass overrides for x-api-key etc."""
        headers = {"Content-Type": "application/json", **self.default_headers}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        return headers

    def build_payload(self, model: str, messages: list,
                      tools: list | None, **kwargs) -> dict:
        """Default: OpenAI format. Subclass overrides for Anthropic etc."""
        payload = {"model": model, "messages": fit_history(messages, self.KEEPS)}
        filtered = self.filter_params(kwargs)
        if 'response_format' in filtered:
            filtered['response_format'] = self.normalize_response_format(
                filtered['response_format']
            )
        if tools:
            filtered['tools'] = tools
        payload.update(filtered)
        return payload

    def normalize_response_format(self, rf):
        """Pydantic class → OpenAI json_schema dict. Override per provider if needed."""
        if rf is None:
            return None
        # Already a dict (e.g. {"type":"json_object"} or pre-built json_schema)
        if isinstance(rf, dict):
            return rf
        # Pydantic v2 BaseModel subclass
        if isinstance(rf, type) and hasattr(rf, "model_json_schema"):
            schema = rf.model_json_schema()
            return {
                "type": "json_schema",
                "json_schema": {
                    "name": rf.__name__,
                    "schema": schema,
                    "strict": True,
                },
            }
        return rf

    @abstractmethod
    async def complete(self, session: 'aiohttp.ClientSession', api_key: str,
                       model: str, messages: list, tools: list | None,
                       **kwargs) -> CompletionResult: ...

    @abstractmethod
    async def stream(self, session: 'aiohttp.ClientSession', api_key: str,
                     model: str, messages: list, tools: list | None,
                     metrics: StreamMetrics | None = None,
                     **kwargs) -> AsyncIterator[StreamChunk]: ...

    async def embed(self, session: 'aiohttp.ClientSession', api_key: str,
                    model: str, texts: list[str], **kwargs) -> EmbedResult:
        raise NotImplementedError(f"{self.__class__.__name__} does not support embeddings")

    # --- Shared helpers (not abstract) ---

    async def check_status(self, resp, model: str, name: str = "") -> None:
        """Alles ausser 200 -> ProviderError, mit der Wartezeit aus Retry-After."""
        if resp.status == 200:
            return
        body = await resp.text()
        raise ProviderError(f"{name}HTTP {resp.status}: {body[:300]}", status_code=resp.status, body=body, model=model,
                            retry_after=self._retry_after(resp))

    @staticmethod
    def _retry_after(resp) -> float | None:
        """Sekunden oder ein HTTP-Datum."""
        value = resp.headers.get("Retry-After") if hasattr(resp.headers, "items") else None
        try:
            return max(0.0, float(value))
        except (TypeError, ValueError):
            pass
        try:
            from email.utils import parsedate_to_datetime
            return max(0.0, parsedate_to_datetime(value).timestamp() - time.time())
        except Exception:
            return None

    @staticmethod
    def raise_on_error(raw, model: str) -> None:
        """Manche Anbieter und Zwischenhaendler melden einen Ausfall mit HTTP 200 und {"error": ...}."""
        error = raw.get("error") if isinstance(raw, dict) else "no JSON object"
        if not error:
            return
        code = error.get("code") if isinstance(error, dict) else 0
        code = int(code) if str(code).isdigit() and 400 <= int(code) < 600 else 0
        body = json.dumps(raw, ensure_ascii=False, default=str)
        raise ProviderError(f"HTTP 200 with an error inside: {body[:300]}", status_code=code, body=body, model=model)

    async def read_json(self, resp, model: str) -> dict:
        """Antwort mit HTTP 200. Kein JSON (z. B. die Fehlerseite eines Proxys) ist ein Ausfall, keine Antwort."""
        try:
            raw = await resp.json()
        except ValueError as e:             # json.JSONDecodeError
            broken = e
        except Exception as e:
            if type(e).__name__ != "ContentTypeError":
                raise
            broken = e
        else:
            self.raise_on_error(raw, model)
            return raw
        raise ProviderError(f"HTTP 200 without JSON: {broken}", status_code=502, body="", model=model) from broken

    async def read_events(self, resp, model: str) -> AsyncIterator[dict]:
        """Ereignisse eines SSE-Streams. Ein Fehler darin oder ein Stream ganz ohne Inhalt ist ein ProviderError."""
        buffer, other, seen = "", "", False
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

        async def lines():
            nonlocal buffer
            async for raw_bytes in resp.content.iter_any():
                buffer += decoder.decode(raw_bytes)
                while "\n" in buffer:
                    line, buffer = buffer.split("\n", 1)
                    yield line.strip()
            if buffer.strip():              # letzte Zeile ohne Zeilenende
                yield buffer.strip()

        async for line in lines():
            event = self.parse_sse_line(line)
            if event is None:
                if not line.startswith(("data:", "event:", ":")) and len(other) < 2000:
                    other += line
                continue
            self.raise_on_error(event, model)
            seen = True
            yield event
        if seen:
            return
        try:                                # Fehler als gewoehnliches JSON statt als Ereignis
            plain = json.loads(other)
        except ValueError:
            plain = None
        if plain is not None:
            self.raise_on_error(plain, model)
        raise ProviderError(f"The stream ended without an answer. {other[:200]}".strip(), status_code=502, body=other,
                            model=model)

    def parse_sse_line(self, line: str) -> dict | None:
        """Parse 'data: {...}' → dict. Returns None for non-data/[DONE]. The space is optional (SSE spec)."""
        if not line.startswith("data:"):
            return None
        payload = line[5:].strip()
        if payload == "[DONE]" or not payload:
            return None
        try:
            return json.loads(payload)
        except json.JSONDecodeError:
            return None

    def parse_tool_calls(self, raw_tool_calls: list | None) -> list[ToolCallData]:
        """Parse OpenAI-format tool_calls. JSON string → dict."""
        return whole_calls(raw_tool_calls)

    def parse_usage(self, raw_usage: dict | None) -> UsageData:
        """Parse OpenAI-format usage dict."""
        if not raw_usage:
            return UsageData()
        details = raw_usage.get("prompt_tokens_details") or {}
        cached = [n for n in (raw_usage.get("cache_read_tokens"), details.get("cached_tokens"),
                              raw_usage.get("cached_tokens"),               # Moonshot
                              raw_usage.get("prompt_cache_hit_tokens"))     # DeepSeek
                  if n is not None]
        return UsageData(
            prompt_tokens=raw_usage.get("prompt_tokens") or 0,          # null kommt vor
            completion_tokens=raw_usage.get("completion_tokens") or 0,
            total_tokens=raw_usage.get("total_tokens") or 0,
            cache_read_tokens=max(cached, default=0),
            cache_creation_tokens=raw_usage.get("cache_creation_tokens") or 0,
            cache_reported=bool(cached),
        )
