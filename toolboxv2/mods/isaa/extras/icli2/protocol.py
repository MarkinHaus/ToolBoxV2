"""Nachrichten zwischen UI und Engine.

Bewusst nur JSON-faehige Daten: so kann die Engine spaeter ohne Aenderung
der UI in einen eigenen Prozess wandern (vgl. icli_web/bridge.py).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# ── Commands: UI -> Engine ───────────────────────────────────────────────────
CHAT = "chat"          # data: query, agent, session[, tag]
STOP = "stop"          # data: run
PAUSE = "pause"        # data: run
LIST = "list"            # data: what (agents|models|sessions|mounts|jobs)[, to=side]
DO = "do"                # data: action + Argumente (siehe backend.do)
SHUTDOWN = "shutdown"
WIDGET_ANSWER = "widget_answer"  # data: id, values (UI -> Engine, Antwort des Nutzers)

# ── Events: Engine -> UI ─────────────────────────────────────────────────────
READY = "ready"            # data: agent, session, model, complex_model, mounts, user, features[, history, recap]
RUN_START = "run_start"    # data: agent, session, query, tag, origin (chat|job|…), steer (Ziel-Lauf oder "")
TEXT = "text"              # data: text            (gebuendelte Content-Deltas)
THINK = "think"            # data: text            (gebuendeltes Reasoning)
TOOL_START = "tool_start"  # data: id, name, summary, reason, detail
TOOL_END = "tool_end"      # data: id, name, ok, summary, detail, secs
STATUS = "status"          # data: msg, iter, max_iter, tokens, tokens_max, cache (Treffer in % oder None)
RUN_END = "run_end"        # data: status (done|failed|stopped|paused|limit), answer, error (roh, letzter),
                           #       errors (bis zu 3 roh), traceback, iter, max_iter
SUB = "sub"                # data: sub (id), task (voll), status, iter, max_iter, tokens, budget, timeout,
                           #       started (epoch), error, result, final
ROWS = "rows"              # data: what, title, rows=[{value, label, hint}]
DRAFT = "draft"            # data: text  -> in die Eingabe setzen (Spracheingabe)
NOTICE = "notice"          # data: level (info|warn|error), text
OMNI = "omni"              # data: active, phase (hoert|spricht|denkt|tool|antwortet|fasst|aus), text, tool,
                           #       jobs (laufende Delegationen)[, said | answered: fertiger Satz fuer den Verlauf]
ACK = "ack"                # data: qid  -> Befehl aus der Warteschlange der UI ist erledigt
BYE = "bye"                # Engine ist sauber beendet

# -- Widgets (interaktive Panels; Erzeuger ist immer ein Agent) ----------------
WIDGET_CREATE = "widget_create"  # data: id, title, template, mode, spec, creator=[agent, session], values,
                                 #       open (True: Modal auch fuer gepinnte, z. B. aus /widget)
WIDGET_UPDATE = "widget_update"  # data: wie WIDGET_CREATE (aktueller Stand inkl. values)
WIDGET_CLOSE = "widget_close"    # data: id


@dataclass(slots=True)
class Command:
    kind: str
    data: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class Event:
    kind: str
    run: str = ""
    data: dict[str, Any] = field(default_factory=dict)
