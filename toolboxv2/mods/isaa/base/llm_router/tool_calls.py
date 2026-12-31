"""Werkzeug-Aufrufe lesen, wie Anbieter sie wirklich schicken.

Laut OpenAI-Format hat jeder Aufruf eine Nummer (`index`) und eine id. In der Praxis fehlt die Nummer (Gemini, Mistral) oder ist
immer 0 (Ollama), mehrere Aufrufe stecken in einem Stueck (Mistral, Groq), oder die id fehlt. Hier bekommt jeder Aufruf seine
eigene Nummer und eine eindeutige id, damit dahinter niemand mehr Sonderfaelle kennt.
"""
from __future__ import annotations

import json
import uuid

from .types import ToolCallData, ToolCallDelta


def new_id() -> str:
    """9 Buchstaben und Ziffern: Mistral nimmt nichts anderes, alle uebrigen stoert es nicht."""
    return uuid.uuid4().hex[:9]


def _complete(args: str) -> bool:
    try:
        json.loads(args)
        return True
    except ValueError:
        return False


def _text(args) -> str:
    return args if isinstance(args, str) else "" if args is None else json.dumps(args, ensure_ascii=False)


class ToolCallStream:
    """Ein Stream. feed(raw) nimmt `delta.tool_calls` eines Stuecks und liefert die Teile mit eigener, fortlaufender Nummer."""

    def __init__(self):
        self.calls: list[dict] = []     # {"sent": id des Anbieters, "id", "slot": index des Anbieters, "name", "args"}
        self.bundle = 0                 # erster Aufruf des letzten Stuecks, das Aufrufe begonnen hat

    def feed(self, raw: list | None) -> list[ToolCallDelta]:
        out, begun = [], None
        for pos, tc in enumerate(raw or []):
            if not isinstance(tc, dict):
                continue
            func = tc.get("function") or {}
            sent, slot, name, args = tc.get("id") or None, tc.get("index"), func.get("name") or None, _text(func.get("arguments"))
            slot = slot if isinstance(slot, int) else None
            extra = tc.get("extra_content") or None
            if not (name or args or extra):
                continue                # Leerstueck, z. B. GLM am Ende
            i = self._find(sent, slot, name, args, pos if len(raw) > 1 else None)
            if i is None:
                i = len(self.calls)
                taken = {c["id"] for c in self.calls}
                self.calls.append({"sent": sent, "slot": slot, "name": name or "", "args": args,
                                   "id": sent if sent and sent not in taken else new_id()})
                begun = i if begun is None else begun
                out.append(ToolCallDelta(index=i, id=self.calls[i]["id"], name=name, arguments_delta=args, extra=extra))
                continue
            call = self.calls[i]
            more = None                 # den Namen nur einmal weitergeben, auch wenn der Anbieter ihn in jedem Stueck nennt
            if name and not call["args"] and name != call["name"]:
                more = name
                call["name"] += name
            call["args"] += args
            out.append(ToolCallDelta(index=i, name=more, arguments_delta=args, extra=extra))
        if begun is not None:
            self.bundle = begun
        return out

    def _find(self, sent, slot, name, args, pos) -> int | None:
        """Nummer des Aufrufs, zu dem ein Stueck gehoert. None: ein neuer beginnt."""
        if not self.calls:
            return None
        if slot is not None:
            i = next((i for i in reversed(range(len(self.calls))) if self.calls[i]["slot"] == slot), None)
        elif sent and not name:
            i = next((i for i in reversed(range(len(self.calls))) if self.calls[i]["sent"] == sent), None)
        elif name:
            i = len(self.calls) - 1
        else:
            i = None
        if not name:                    # Fortsetzung
            if i is None and pos is not None:
                i = self.bundle + pos   # gebuendelt und ohne Nummer: gleiche Stelle wie im ersten Stueck
            return i if i is not None and i < len(self.calls) else len(self.calls) - 1
        if i is None:
            return None
        call = self.calls[i]
        if sent and sent == call["sent"] and not args:
            return i                    # id und Name noch einmal, ohne etwas Neues
        if call["args"]:
            # manche nennen Name (und sogar eine neue id) in jedem Stueck: derselbe Aufruf, solange sein JSON offen ist
            return i if name == call["name"] and not _complete(call["args"]) else None
        if sent and call["sent"] and sent != call["sent"]:
            return None
        if slot is None and not (sent and sent == call["sent"]):
            return None                 # ohne Nummer und ohne gleiche id: der vorige hatte keine Argumente
        return i


def whole_calls(raw: list | None) -> list[ToolCallData]:
    """Fertige Aufrufe einer Antwort ohne Streaming. Kaputte Argumente bleiben als {"_raw": text} erkennbar."""
    out: list[ToolCallData] = []
    for tc in raw or []:
        if not isinstance(tc, dict):
            continue
        func = tc.get("function") or {}
        args = func.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args) if args.strip() else {}
            except ValueError:
                args = {"_raw": args}
        call_id = tc.get("id")
        if not call_id or call_id in {c.id for c in out}:
            call_id = new_id()
        out.append(ToolCallData(id=call_id, name=func.get("name") or "", arguments={} if args is None else args,
                                extra=tc.get("extra_content") or None))
    return out


def fit_history(messages: list, keeps: frozenset) -> list:
    """Zusatzfelder nur an Anbieter, die sie zurueckhaben wollen. Andere lehnen unbekannte Felder ab (Modellwechsel im Lauf)."""
    out = []
    for m in messages:
        if isinstance(m, dict):
            if "reasoning_content" in m and "reasoning_content" not in keeps:
                m = {k: v for k, v in m.items() if k != "reasoning_content"}
            calls = m.get("tool_calls")
            if calls and "extra_content" not in keeps and any(isinstance(c, dict) and "extra_content" in c for c in calls):
                m = {**m, "tool_calls": [{k: v for k, v in c.items() if k != "extra_content"} if isinstance(c, dict) else c
                                         for c in calls]}
        out.append(m)
    return out


def late_system_as_user(messages: list) -> list:
    """For providers with one system prompt in front of everything: system messages behind the first other message
    stay where they are and become user messages. Moved to the front they would change the start of every request,
    and the provider's prompt cache would find nothing.

    Results of one group of tool calls stay together: a text between them comes after the last one."""
    out: list = []
    waiting: list = []
    leading = True
    for m in messages:
        role = m.get("role") if isinstance(m, dict) else None
        leading = leading and role == "system"
        if role != "tool":
            out += waiting
            waiting = []
        if role != "system" or leading:
            out.append(m)
            continue
        content = m.get("content")
        if isinstance(content, list):
            content = "\n".join(p if isinstance(p, str) else p.get("text") or "" for p in content)
        if content and str(content).strip():
            m = {**m, "role": "user", "content": f"[System]\n{str(content).strip()}"}
            (waiting if out and out[-1].get("role") == "tool" else out).append(m)
    return out + waiting
