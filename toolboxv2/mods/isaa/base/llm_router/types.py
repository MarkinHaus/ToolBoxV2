"""Unified LLM result types. No external dependencies."""
from __future__ import annotations
from dataclasses import dataclass, field


@dataclass
class UsageData:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0
    cache_reported: bool = False    # the provider says how much came from its cache, 0 included


@dataclass
class ToolCallData:
    id: str
    name: str
    arguments: dict  # already parsed, not JSON string. {"_raw": text}: the model sent broken JSON
    extra: dict | None = None   # extra_content of the provider (Gemini: thought signature), goes back unchanged


@dataclass
class CompletionResult:
    content: str | None
    tool_calls: list[ToolCallData] | None
    finish_reason: str
    usage: UsageData
    model: str
    raw: dict = field(default_factory=dict)


@dataclass
class ToolCallDelta:
    index: int
    id: str | None = None
    name: str | None = None
    arguments_delta: str = ""
    extra: dict | None = None


@dataclass
class StreamChunk:
    content: str | None = None
    tool_call_delta: ToolCallDelta | None = None
    finish_reason: str | None = None
    usage: UsageData | None = None
    reasoning: str | None = None


@dataclass
class EmbedResult:
    embeddings: list[list[float]]
    usage: UsageData
    model: str


class ProviderError(Exception):
    def __init__(self, message: str, status_code: int, body: str, model: str,
                 retry_after: float | None = None):
        super().__init__(message)
        self.retry_after = retry_after      # Sekunden, aus der Kopfzeile Retry-After
        self.status_code = status_code
        self.body = body
        self.model = model


class BudgetExceededError(Exception):
    def __init__(self, scope: str, current: int, limit: int):
        super().__init__(f"Budget exceeded for scope '{scope}': {current}/{limit} tokens")
        self.scope = scope
        self.current = current
        self.limit = limit
