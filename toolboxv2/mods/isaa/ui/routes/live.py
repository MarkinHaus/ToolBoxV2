"""
What the agent of a chat is doing: the live run, its notes and its sub-agents.

The page polls GET /live every 1.5 s, so it only reads what is there: no agent is built
(unless load=1) and no file changes its state. REST handlers run on other loops than the
chats; whatever acts goes through the bridge onto theirs.
"""
from __future__ import annotations

import heapq
import json
import logging
import os
import re
from collections import deque
from itertools import islice
from pathlib import Path

from toolboxv2.mods.isaa.base.Agent.execution_engine import NOTES_ROOT
from toolboxv2.mods.isaa.base.Agent.sub_agent import stored_sub_agents, sub_agent_log_root, sub_agent_meta

logger = logging.getLogger("isaa.ui.live")

SUB_ID = re.compile(r"^sub_[0-9a-f]+$")
ITEM = re.compile(r"^\s*- \[([ xX])\]\s*(.*)$", re.MULTILINE)
EVENTS = 200
SUB_AGENTS = 300
NOTE_FILES = ("checklist", "findings", "open")
# A resumed sub-agent gets the same fresh token budget a new one starts with.
RESUME_BUDGET = 64000


def _text(file) -> str:
    """Content of a VFS file, without loading it into the VFS."""
    if file.is_loaded:
        return file.content
    if file.local_path and Path(file.local_path).is_file():
        return Path(file.local_path).read_text(encoding="utf-8", errors="replace")
    return ""


def _last_line(text: str, key: str) -> str:
    found = re.findall(rf"^\W*{key}:\**[ \t]*(.*)$", text, re.MULTILINE)
    return found[-1].strip() if found else ""


def read_notes(vfs) -> list[dict]:
    """The note folders under /notes/, the last changed first."""
    folders: dict[str, dict] = {}
    for path, file in list(vfs.files.items()):
        if not path.startswith(NOTES_ROOT):
            continue
        folder, _, name = path.rpartition("/")
        key = name.removesuffix(".md")
        if key in NOTE_FILES and name.endswith(".md") and folder.count("/") == 2:
            folders.setdefault(folder, {})[key] = (path, file)
    notes = []
    for folder, files in folders.items():
        text = {key: _text(files[key][1]) if key in files else "" for key in NOTE_FILES}
        items = [{"text": t.strip(), "done": mark != " "} for mark, t in ITEM.findall(text["checklist"])]
        notes.append((max(f.updated_at or "" for _, f in files.values()), {
            "path": folder, "name": folder.rsplit("/", 1)[1],
            "done": sum(i["done"] for i in items), "total": len(items), "items": items,
            "findings": text["findings"], "open": text["open"],
            "active": _last_line(text["findings"], "ACTIVE"), "next": _last_line(text["findings"], "NEXT"),
            "files": {key: files[key][0] if key in files else None for key in NOTE_FILES},
        }))
    return [note for _, note in sorted(notes, key=lambda n: n[0], reverse=True)]


def read_events(path: Path, after: int) -> tuple[list[dict], int]:
    """Lines of history.jsonl from number `after` on (0: the last ones). -> (events, next `after`)"""
    if not path.is_file():
        return [], after
    with open(path, encoding="utf-8", errors="replace") as f:
        whole = (line for line in f if line.endswith("\n"))  # the last one may be half written
        if after > 0:
            lines = list(islice(whole, after, after + EVENTS))
            end = after + len(lines)
        else:
            tail: deque = deque(maxlen=EVENTS)
            end = 0
            for line in whole:
                tail.append(line)
                end += 1
            lines = list(tail)
    events = []
    for line in lines:
        try:
            events.append(json.loads(line))
        except ValueError:
            logger.warning("[live] broken line in %s", path)
    return events, end


def register(app, ctx):
    store = ctx["store"]
    bridge = ctx["bridge"]

    def _chat(chat_id: str):
        """-> (agent name, agent or None) or None for an unknown chat"""
        meta = store.get_meta(chat_id)
        if meta is None:
            return None
        name = meta.agent or "self"
        return name, bridge.loaded_agent(name)

    def _manager(agent, chat_id: str):
        engine = getattr(agent, "_execution_engine_cache", None)
        return getattr(engine, "_sub_managers", {}).get(chat_id)

    def _known(agent, chat_id: str) -> dict[str, dict]:
        """What the process knows. Every entry carries its "result"."""
        manager, found = _manager(agent, chat_id), {}
        if manager is not None:
            for sub_id, done in list(manager._completed.items()):
                found[sub_id] = {**sub_agent_meta(done), "result": done.result or ""}
            for sub_id, state in list(manager._sub_agents.items()):
                text = state.result or (state.log.text if state.log else "")
                found[sub_id] = {**sub_agent_meta(state), "result": text}
        return found

    def _newest(agent, agent_name: str, chat_id: str) -> tuple[list[dict], int]:
        """All unfinished and the newest others, SUB_AGENTS at most. -> (sub-agents, how many there are)
        A chat can have thousands and the page polls: only what is shown is read."""
        known = _known(agent, chat_id)
        folder, stored = sub_agent_log_root(agent, agent_name, chat_id), []
        if folder.is_dir():
            with os.scandir(folder) as entries:
                stored = [(e.stat().st_mtime, e.name) for e in entries if e.name not in known and SUB_ID.match(e.name)]
        ids = [name for _, name in heapq.nlargest(SUB_AGENTS, stored)]
        subs = [*known.values(), *stored_sub_agents(folder, ids)]
        for sub in subs:
            sub.pop("result", None)
        subs.sort(key=lambda s: (s["status"] in ("running", "pending"), s.get("started_at") or 0), reverse=True)
        return subs[:SUB_AGENTS], len(known) + len(stored)

    @app.get("/api/chats/{chat_id}/live")
    async def live(chat_id: str, request):
        chat = _chat(chat_id)
        if chat is None:
            return (404, {"error": "Not found"})
        name, agent = chat
        session = agent.session_manager.get(chat_id) if agent is not None else None
        load = request.query_params.get("load", "0")
        if session is None and (load[0] if isinstance(load, list) else load) == "1":
            async def build():
                built = await bridge.agent(name)
                return built, await built.session_manager.get_or_create(chat_id)
            agent, session = await bridge._on_loop(build(), bridge._loop)

        subs, total = _newest(agent, name, chat_id)
        return {
            "running": bridge.is_running(chat_id),
            "loaded": session is not None,
            "resumable": bridge.resumable(chat_id),
            "live": bridge.live(chat_id),
            "notes": read_notes(session.vfs) if session is not None else [],
            "sub_agents": subs,
            "sub_agents_total": total,
        }

    @app.get("/api/chats/{chat_id}/sub_agents/{sub_id}")
    async def sub_agent(chat_id: str, sub_id: str, request):
        chat = _chat(chat_id)
        if chat is None or not SUB_ID.match(sub_id):
            return (404, {"error": "Not found"})
        after = request.query_params.get("after", "0")
        try:
            after = int(after[0] if isinstance(after, list) else after)
        except ValueError:
            return (400, {"error": "after must be a number"})
        folder = sub_agent_log_root(chat[1], chat[0], chat_id)
        sub = _known(chat[1], chat_id).get(sub_id) or next(iter(stored_sub_agents(folder, [sub_id])), None)
        if sub is None:
            return (404, {"error": "Not found"})
        summary = folder / sub_id / "summary.md"
        events, next_after = read_events(folder / sub_id / "history.jsonl", after)
        return {
            **sub,
            "summary": summary.read_text(encoding="utf-8", errors="replace") if summary.is_file() else "",
            "events": events,
            "next_after": next_after,
        }

    @app.post("/api/chats/{chat_id}/sub_agents/{sub_id}/stop")
    async def stop_sub_agent(chat_id: str, sub_id: str):
        chat = _chat(chat_id)
        if chat is None or not SUB_ID.match(sub_id):
            return (404, {"error": "Not found"})
        manager = _manager(chat[1], chat_id)

        async def stop() -> bool:
            return manager is not None and manager.cancel(sub_id)
        if not await bridge._on_loop(stop(), bridge._loop):
            return (409, {"error": "not_running"})
        return {"ok": True}

    @app.post("/api/chats/{chat_id}/sub_agents/{sub_id}/resume")
    async def resume_sub_agent(chat_id: str, sub_id: str, request):
        chat = _chat(chat_id)
        if chat is None or not SUB_ID.match(sub_id):
            return (404, {"error": "Not found"})
        body = request.json_data or {}
        iterations = body.get("iterations", 20)
        if not isinstance(iterations, int) or iterations < 1:
            return (400, {"error": "iterations must be a positive number"})
        manager = _manager(chat[1], chat_id)

        async def resume() -> str | None:
            if manager is None:
                return "not_resumable"
            try:
                await manager.resume(sub_id, iterations, RESUME_BUDGET, str(body.get("context") or "") or None,
                                     wait=False)
            except ValueError as e:
                logger.info("[live] resume of %s refused: %s", sub_id, e)
                return "not_resumable"
            return None
        if error := await bridge._on_loop(resume(), bridge._loop):
            return (409, {"error": error})
        return {"ok": True}
