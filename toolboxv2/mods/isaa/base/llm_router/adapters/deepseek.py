"""DeepSeek: OpenAI-kompatibel, verlangt im Denkmodus aber die eigenen Gedanken zurueck."""
from __future__ import annotations

from .openai_compat import OpenAICompatAdapter


class DeepSeekAdapter(OpenAICompatAdapter):

    KEEPS = frozenset({"reasoning_content"})

    def __init__(self, base_url: str = "https://api.deepseek.com/v1", **kw):
        super().__init__(base_url, **kw)

    def build_payload(self, model: str, messages: list, tools: list | None, **kwargs) -> dict:
        """Mit Werkzeugen braucht jede Antwort im Verlauf reasoning_content, sonst HTTP 400. Bei alten Laeufen und
        nach einem Modellwechsel gibt es keins, dann steht dort ein Platzhalter."""
        payload = super().build_payload(model, messages, tools, **kwargs)
        if tools:
            payload["messages"] = [
                {**m, "reasoning_content": "(not recorded)"} if m.get("role") == "assistant" and not m.get("reasoning_content") else m
                for m in payload["messages"]]
        return payload
