"""Mistral: OpenAI-kompatibel, aber streng beim Verlauf."""
from __future__ import annotations

import hashlib
import re

from .openai_compat import OpenAICompatAdapter


def _id(call_id) -> str:
    """Mistral nimmt nur ids aus genau 9 Buchstaben und Ziffern. Fremde kommen vor, wenn das Modell im Lauf wechselt."""
    text = str(call_id or "")
    return text if re.fullmatch(r"[a-zA-Z0-9]{9}", text) else hashlib.sha256(text.encode()).hexdigest()[:9]


class MistralAdapter(OpenAICompatAdapter):

    def __init__(self, base_url: str = "https://api.mistral.ai/v1", **kw):
        super().__init__(base_url, **kw)

    def build_payload(self, model: str, messages: list, tools: list | None, **kwargs) -> dict:
        payload = super().build_payload(model, messages, tools, **kwargs)
        payload["messages"] = self._strict(payload["messages"])
        return payload

    @staticmethod
    def _strict(messages: list) -> list:
        """ids passend machen. "Unexpected role 'system' after role 'tool'": spaete Systemtexte wandern an das
        Tool-Ergebnis davor, sonst werden sie zur Nutzer-Nachricht."""
        out: list[dict] = []
        for m in messages:
            if m.get("tool_calls"):
                m = {**m, "tool_calls": [{**c, "id": _id(c.get("id"))} for c in m["tool_calls"]]}
            elif m.get("role") == "tool":
                m = {**m, "tool_call_id": _id(m.get("tool_call_id"))}
            elif m.get("role") == "system" and any(x["role"] != "system" for x in out):
                if out[-1]["role"] == "tool":
                    out[-1] = {**out[-1], "content": f"{out[-1].get('content') or ''}\n\n[System]\n{m.get('content') or ''}"}
                    continue
                m = {**m, "role": "user"}
            out.append(m)
        return out
