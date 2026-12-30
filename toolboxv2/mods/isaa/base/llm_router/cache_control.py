"""Prompt-Caching helper — injects cache_control breakpoints for supported providers."""
from __future__ import annotations
from typing import Literal

# Min tokens per provider for caching to activate (approximate char-based heuristic)
_MIN_CHARS_FOR_CACHE = {
    "anthropic": 1024 * 3,   # ~1024 tokens
}

CacheTTL = Literal["5m", "1h"]


def supports_explicit_cache(prefix: str) -> bool:
    """True if provider needs explicit cache_control markers."""
    return prefix == "anthropic"


def supports_implicit_cache(prefix: str) -> bool:
    """True if provider auto-caches stable prefixes (no markers needed)."""
    return prefix in {
        "openrouter", "groq", "gemini", "cerebras", "deepseek",
        "xai", "together_ai", "mistral", "nvidia_nim", "9rou",
        "zai", "zglm", "minimax", "gateway",
    }


def _stable_end(messages: list[dict]) -> int | None:
    """Index behind the last message that the next request repeats, None if nothing changes per request.

    The engine puts one system message with changing content (tools, time, open files) at the very end or
    directly before the last user message. All later requests drop it, so nothing behind it can be reused."""
    for i in (len(messages) - 1, len(messages) - 2):
        if i > 0 and messages[i].get("role") == "system":
            in_front = any(m.get("role") != "system" for m in messages[:i])
            return i if in_front and (i == len(messages) - 1 or messages[-1].get("role") == "user") else None
    return None


def _history_marks(messages: list[dict]) -> list[int]:
    """Messages (at most 2) up to which the conversation is cached."""
    end = _stable_end(messages)
    if end is None:
        asked = [i for i, m in enumerate(messages) if m.get("role") in ("user", "tool")]
        return asked[-2:-1] if len(messages) >= 4 else []
    marks = [end - 1]
    # Where the previous request ended: Anthropic looks only 20 blocks back, many parallel tool calls are more.
    before = next((i for i in range(end - 1, 0, -1) if messages[i].get("role") == "assistant"), 0) - 1
    if before >= 0 and messages[before].get("role") != "system":
        marks.append(before)
    return marks


def inject_cache_breakpoints(
    messages: list[dict],
    tools: list[dict] | None,
    prefix: str,
    ttl: CacheTTL = "5m",
) -> tuple[list[dict], list[dict] | None]:
    """Adds cache_control markers for Anthropic. No-op for others.

    Anthropic supports up to 4 breakpoints and orders tools, system, messages:
      1. Last tool definition         -> the tool schemas
      2. First system message         -> the static system prompt
      3. Last message of the history in front of the block that changes with every request
      4. The same position of the request before, so that its cache is found again

    Markers sit on the message or tool itself, the adapter moves them to the last content block.
    Returns (new_messages, new_tools). Originals are not mutated.
    """
    if not supports_explicit_cache(prefix):
        return messages, tools

    marker = {"type": "ephemeral", "ttl": "1h"} if ttl == "1h" else {"type": "ephemeral"}
    enough = _MIN_CHARS_FOR_CACHE["anthropic"]
    new_messages = list(messages)
    new_tools = list(tools) if tools else None

    if new_tools and sum(len(str(t)) for t in new_tools) >= enough:
        new_tools[-1] = {**new_tools[-1], "cache_control": marker}

    marks = _history_marks(messages)
    if messages and messages[0].get("role") == "system" and len(str(messages[0].get("content", ""))) >= enough:
        marks.append(0)
    for i in marks:
        new_messages[i] = {**new_messages[i], "cache_control": marker}

    return new_messages, new_tools
