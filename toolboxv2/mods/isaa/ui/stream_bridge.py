"""
stream_bridge.py — FlowAgent.a_stream → WS frames.

Each chunk yielded by `agent.a_stream(...)` is:
  1. Assigned step_id (stable across reconnects, per chat).
  2. Persisted to chat_store (gets seq).
  3. Broadcast to all WS connections subscribed to this chat.

Concurrency: one running stream per chat. Cancel/pause via tracker.
"""
from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
import uuid
from concurrent.futures import Future
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional

logger = logging.getLogger("isaa.ui.bridge")

# Chat of the run the current task belongs to. `agent.active_session` is one value per
# agent: with two chats on the same agent it names the one started last, not the caller.
_run_chat: ContextVar[str | None] = ContextVar("isaa_ui_run_chat", default=None)

# An engine that ignores a cancel (hanging model call) is stopped hard after this time.
CANCEL_GRACE_S = 5.0


def _ui_templates_dir(store, agent_name: str) -> Path:
    """Per-agent dir for persisted custom widget templates (sibling of chats dir)."""
    return Path(store.root).parent / "templates" / (agent_name or "_")


def _load_agent_templates(store, agent_name: str) -> list[dict]:
    """Read persisted templates → list of template_register frames."""
    d = _ui_templates_dir(store, agent_name)
    frames: list[dict] = []
    if not d.exists():
        return frames
    for fp in d.glob("*.json"):
        try:
            spec = json.loads(fp.read_text(encoding="utf-8"))
        except Exception:
            continue
        frames.append({
            "type": "template_register",
            "template_id": spec.get("template_id") or fp.stem,
            "name": spec.get("name", fp.stem),
            "adapter": spec.get("adapter", "html"),
            "schema": spec.get("schema", {}),
            "render_js": spec.get("render_js"),
        })
    return frames

# Frame types that are turn-terminal (close the running stream tracker).
TERMINAL_TYPES = frozenset({"done", "max_iterations", "cancelled", "paused"})


def make_step_id(run_id: str, iteration: int, sub_idx: int = 0) -> str:
    """Stable step id for navigation/rollback."""
    return f"{run_id}:{iteration}:{sub_idx}"


@dataclass
class RunningStream:
    chat_id: str
    agent_name: str
    task: asyncio.Task | None = None
    run_id: str | None = None
    current_iter: int = 0
    sub_idx: int = 0
    started_at: float = 0.0  # wall clock, shown in the footer
    agent: Any = None
    loop: asyncio.AbstractEventLoop | None = None  # REST handlers run on other loops
    status: str = "running"  # last terminal frame type, or "error"
    answer: str = ""
    error: str = ""


@dataclass
class BridgeBroadcaster:
    """Callable that pushes a frame to all WS clients of this chat."""
    send: Callable[[str, dict], Awaitable[Any]]


class StreamBridge:
    """Owns the running streams. One running stream per chat allowed."""

    def __init__(self, isaa_mod, chat_store, broadcaster: BridgeBroadcaster):
        self.isaa = isaa_mod
        self.store = chat_store
        self.broadcast = broadcaster.send
        self._running: dict[str, RunningStream] = {}
        self._builds: dict[str, Future] = {}
        self._builds_lock = threading.Lock()
        self._taking: set[str] = set()
        self._loop: asyncio.AbstractEventLoop | None = None  # the chats run here
        self._tasks: set[asyncio.Task] = set()

    def is_running(self, chat_id: str) -> bool:
        rs = self._running.get(chat_id)
        return rs is not None and rs.task is not None and not rs.task.done()

    def get_run_id(self, chat_id: str) -> str | None:
        rs = self._running.get(chat_id)
        return rs.run_id if rs else None

    def running(self) -> list[RunningStream]:
        """Snapshot of the live runs; safe to call from another thread."""
        return [rs for rs in list(self._running.values()) if rs.task is not None and not rs.task.done()]

    async def agent(self, name: str):
        """The agent instance. One build per name: two chats starting at once on an agent
        that is not built yet would otherwise get two instances with separate sessions.
        No asyncio lock: REST handlers and chats ask from different loops."""
        while True:
            with self._builds_lock:
                other = self._builds.get(name)
                if other is None:
                    mine = self._builds[name] = Future()
            if other is None:
                break
            await asyncio.shield(asyncio.wrap_future(other))
        try:
            return await self.isaa.get_agent(name)
        finally:
            with self._builds_lock:
                del self._builds[name]
            mine.set_result(None)

    async def start(
        self,
        chat_id: str,
        agent_name: str,
        text: str,
        attachments: list[dict] | None = None,
        source: str = "",
    ) -> bool:
        """Start a new stream for this chat. Returns False if one is already running."""
        if self.is_running(chat_id):
            return False
        self._loop = asyncio.get_running_loop()
        rs = RunningStream(chat_id=chat_id, agent_name=agent_name, started_at=time.time(),
                           loop=asyncio.get_running_loop())
        user_frame = {"type": "user_msg", "text": text, "attachments": attachments or [], "agent": agent_name}
        if source:
            user_frame["source"] = source
        # No await between the check and the registration: nobody else can slip in.
        user_frame["seq"] = self.store.append(chat_id, user_frame)
        rs.task = asyncio.create_task(self._run(rs, text, attachments or [], user_frame))
        self._running[chat_id] = rs
        return True

    async def to_background(self, chat_id: str):
        """Hand the running answer of this chat to a background worker. -> its run"""
        from toolboxv2.mods.isaa.agent_run import hand_over
        rs = self._running.get(chat_id)
        if rs is None or rs.agent is None or not rs.run_id:
            raise KeyError("nothing is running in this chat")

        async def ended() -> str:
            await asyncio.wait({rs.task})
            return rs.status
        return await self._on_loop(hand_over(rs.agent, rs.run_id, chat_id, ended()), rs.loop)

    async def take_back(self, run) -> None:
        """A paused background run goes on in this process, with the next message of its chat."""
        from toolboxv2.mods.isaa.agent_run import take_back
        with self._builds_lock:
            if run.id in self._taking:
                raise RuntimeError(f"run {run.id} is being taken back already")
            self._taking.add(run.id)

        async def go():
            await take_back(await self.agent(run.args["agent"]), run)
        try:
            await self._on_loop(go(), self._loop)
        finally:
            self._taking.discard(run.id)

    @staticmethod
    async def _on_loop(coro, loop):
        """REST handlers run on other loops than the chats and their agents."""
        if loop is None or loop is asyncio.get_running_loop() or not loop.is_running():
            return await coro
        return await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(coro, loop))

    async def run_and_wait(self, chat_id: str, agent_name: str, text: str, source: str = "") -> RunningStream:
        """Start a run as soon as the chat is free and return it when it has ended."""
        while not await self.start(chat_id, agent_name, text, source=source):
            await asyncio.wait({self._running[chat_id].task})
        rs = self._running[chat_id]
        await asyncio.wait({rs.task})
        return rs

    async def _run(self, rs: RunningStream, text: str, attachments: list[dict], user_frame: dict) -> None:
        chat_id = rs.chat_id
        _run_chat.set(chat_id)
        ended = False
        try:
            await self._send(chat_id, user_frame)
            agent = rs.agent = await self.agent(rs.agent_name)
            await self._prepare(chat_id, rs.agent_name, agent)

            # Build query — append upload paths if any.
            query = text
            for att in attachments:
                vfs_path = att.get("vfs_path")
                if vfs_path:
                    query += f"\n\n[Attached: {vfs_path}]"

            engine = agent._get_execution_engine() if hasattr(agent, "_get_execution_engine") else None
            async for chunk in agent.a_stream(query=query, session_id=chat_id):
                # The engine map names the run of THIS session. It is read every time: the
                # first chunk can still show the previous (paused) run of the chat.
                last_run = getattr(engine, "_session_last_run", None) or {}
                rs.run_id = last_run.get(chat_id) or rs.run_id or chunk.get("run_id") or None

                # Track iter for step_id
                if "iter" in chunk:
                    try:
                        rs.current_iter = int(chunk["iter"])
                    except (TypeError, ValueError):
                        logger.debug("[bridge] iter is not a number: %r", chunk["iter"])

                # Assign step_id (only for chunks that have content the UI will anchor to)
                ctype = chunk.get("type", "")
                if rs.run_id and ctype in (
                    "iteration_start", "content", "reasoning",
                    "tool_start", "tool_result", "final_answer",
                    "max_iterations", "paused", "cancelled", "done",
                ):
                    chunk.setdefault("step_id", make_step_id(rs.run_id, rs.current_iter, rs.sub_idx))
                    if ctype == "tool_start":
                        rs.sub_idx += 1
                    if ctype == "iteration_start":
                        rs.sub_idx = 0

                self._note(rs, ctype, chunk)
                ended = ended or ctype in TERMINAL_TYPES
                await self._emit(chat_id, chunk)

        except asyncio.CancelledError:
            rs.status = "cancelled"
            if not ended:
                await self._emit(chat_id, {"type": "cancelled", "run_id": rs.run_id or "", "answer": ""})
            await self._end(rs, ended)
            raise
        except Exception as e:
            logger.exception("[bridge] stream failed")
            rs.status, rs.error = "error", str(e)
            await self._emit(chat_id, {"type": "error", "error": str(e)})
        await self._end(rs, ended)

    async def _end(self, rs: RunningStream, ended: bool) -> None:
        if rs.status == "running":
            rs.status = "done"
        if not ended:  # a stream without an end would leave the chat spinning forever
            await self._emit(rs.chat_id, {"type": "done", "success": rs.status == "done",
                                          "final_answer": rs.answer if rs.status == "done" else ""})
        # Persist run_id pointer on meta for future pause/resume.
        if rs.run_id:
            try:
                self.store.update_meta(rs.chat_id, run_id=rs.run_id)
            except OSError:
                logger.exception("[bridge] run_id of chat %s not saved", rs.chat_id)
        if self._running.get(rs.chat_id) is rs:
            del self._running[rs.chat_id]

    @staticmethod
    def _note(rs: RunningStream, ctype: str, chunk: dict) -> None:
        """Keep the outcome of the run for callers that wait for it (voice)."""
        if ctype == "error":
            rs.status, rs.error = "error", str(chunk.get("error") or "")
        elif ctype in TERMINAL_TYPES:
            if ctype != "done" or rs.status == "running":
                rs.status = "error" if chunk.get("success") is False and ctype == "done" else ctype
            rs.answer = str(chunk.get("final_answer") or chunk.get("answer") or rs.answer)
        elif ctype == "final_answer":
            rs.answer = str(chunk.get("answer") or rs.answer)

    async def _prepare(self, chat_id: str, agent_name: str, agent) -> None:
        """Things around the run; a failure here is reported but does not stop the run."""
        try:
            from toolboxv2.mods.isaa.extras.live_obs_server import register_agent_obs
            register_agent_obs(agent)
        except Exception as e:
            logger.exception("[bridge] live_obs_server failed")
            await self._emit(chat_id, {"type": "warning", "message": f"register_agent_obs: {e}"})

        # Register UI tools (idempotent per agent instance)
        try:
            _register_ui_tools(agent, self, self.store)
        except Exception as e:
            logger.exception("[bridge] register_ui_tools failed")
            await self._emit(chat_id, {"type": "warning", "message": f"UI tools: {e}"})

        # Re-broadcast persisted custom templates so they survive across chats.
        try:
            _ag_name = getattr(getattr(agent, "amd", None), "name", "") or agent_name
            for _tf in _load_agent_templates(self.store, _ag_name):
                await self.broadcast(chat_id, _tf)
        except Exception:
            logger.exception("[bridge] template replay failed (non-fatal)")

    async def _emit(self, chat_id: str, frame: dict) -> None:
        """Persist + broadcast a single frame."""
        frame = dict(frame)
        frame["seq"] = self.store.append(chat_id, frame)
        await self._send(chat_id, frame)

    async def _send(self, chat_id: str, frame: dict) -> None:
        try:
            await self.broadcast(chat_id, frame)
        except Exception:
            logger.exception("[bridge] broadcast failed")

    async def _on_run_loop(self, rs: RunningStream, action) -> bool:
        """Run `action(rs)` on the loop the run lives on. Tasks and engine state must not be
        touched from the loop of a REST handler."""
        if rs.loop is None or rs.loop is asyncio.get_running_loop():
            return await action(rs)
        if not rs.loop.is_running():
            return False
        return await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(action(rs), rs.loop))

    async def pause(self, chat_id: str) -> bool:
        rs = self._running.get(chat_id)
        if not self.is_running(chat_id) or not rs.run_id or rs.agent is None:
            return False
        return await self._on_run_loop(rs, self._pause)

    @staticmethod
    async def _pause(rs: RunningStream) -> bool:
        try:
            await rs.agent.pause_execution(rs.run_id)
            return True
        except Exception:
            logger.exception("[bridge] pause failed")
            return False

    async def cancel(self, chat_id: str, wait: bool = False) -> bool:
        """Stop the run of this chat. wait=True returns only once it writes nothing more."""
        rs = self._running.get(chat_id)
        if not self.is_running(chat_id):
            return False

        async def stop(rs: RunningStream) -> bool:
            if rs.run_id and rs.agent is not None:
                try:
                    await rs.agent.cancel_execution(rs.run_id)
                except Exception:
                    logger.exception("[bridge] engine cancel failed; falling back to task cancel")
                    rs.task.cancel()
            else:
                rs.task.cancel()
            end = asyncio.create_task(self._finish(rs))
            self._tasks.add(end)
            end.add_done_callback(self._tasks.discard)
            if wait:
                await end
            return True

        return await self._on_run_loop(rs, stop)

    @staticmethod
    async def _finish(rs: RunningStream) -> None:
        done, _ = await asyncio.wait({rs.task}, timeout=CANCEL_GRACE_S)
        if not done:
            rs.task.cancel()
            await asyncio.wait({rs.task}, timeout=CANCEL_GRACE_S)

    async def shutdown(self) -> None:
        for rs in self.running():
            rs.loop.call_soon_threadsafe(rs.task.cancel)
        self._running.clear()


# ============================================================================
# UI Tools on the agent (tasks 20, 21, 22)
# ============================================================================

def _calling_chat(agent, bridge: "StreamBridge", store) -> str | None:
    """Chat a UI tool call belongs to."""
    chat_id = _run_chat.get()
    if chat_id:
        return chat_id
    # Called outside a UI run (job, other frontend). A chat with a live run of its own would
    # have been named above, so it cannot be meant here.
    chat_id = getattr(agent, "active_session", None)
    if not chat_id or bridge.is_running(chat_id) or not store.exists(chat_id):
        return None
    return chat_id


def _register_ui_tools(agent, bridge: "StreamBridge", store) -> None:
    """Register create_widget / update_widget / close_widget / set_var / get_var
    / define_template on the agent. Idempotent — flag-guarded per instance.

    `_calling_chat` decides which chat a call belongs to.
    """
    if getattr(agent, "_isaa_ui_tools_registered", False):
        return
    if not hasattr(agent, "add_tool"):
        return  # not a FlowAgent

    agent_name = getattr(getattr(agent, "amd", None), "name", "") or ""

    async def create_widget(template_id: str, props: dict, pin: dict | None = None) -> str:
        """Create a UI widget visible in the chat. Returns widget_id.

        template_id: built-in adapter ('markdown', 'vega', 'code', 'table', 'form')
                     or a previously registered custom template id.
        props: data for the adapter (e.g. {'spec': <vega-lite>} or {'md': '...'}).
        pin: optional {x, y, w, h} to fix size/position (also makes it non-draggable).
        """
        chat_id = _calling_chat(agent, bridge, store)
        if not chat_id:
            return "error: no active session"
        wid = uuid.uuid4().hex[:12]
        frame = {
            "type": "widget_create",
            "widget_id": wid,
            "template": template_id,
            "props": props or {},
            "pin": pin,
        }
        await bridge._emit(chat_id, frame)
        return wid

    async def update_widget(widget_id: str, props_patch: dict) -> bool:
        """Update a previously created widget with patched props."""
        chat_id = _calling_chat(agent, bridge, store)
        if not chat_id:
            return False
        await bridge._emit(chat_id, {
            "type": "widget_update",
            "widget_id": widget_id,
            "props_patch": props_patch or {},
        })
        return True

    async def close_widget(widget_id: str) -> bool:
        """Close a widget and remove it from the chat UI."""
        chat_id = _calling_chat(agent, bridge, store)
        if not chat_id:
            return False
        await bridge._emit(chat_id, {
            "type": "widget_close",
            "widget_id": widget_id,
        })
        return True

    async def set_var(scope: str, key: str, value) -> bool:
        """Set a variable. scope is 'agent' (per chat) or 'global' (cross-chat).
        Broadcast to all widgets so they can re-render.
        """
        chat_id = _calling_chat(agent, bridge, store)
        if not chat_id:
            return False
        scope_key = "vars_" + ("agent" if scope == "agent" else "global")
        meta = store.get_meta(chat_id)
        if meta:
            current = dict(meta.ui.get(scope_key, {}))
            current[key] = value
            store.update_meta(chat_id, ui={scope_key: current})
        await bridge._emit(chat_id, {
            "type": "var_set", "scope": scope, "key": key, "value": value,
        })
        return True

    async def get_var(scope: str, key: str):
        """Read a variable. scope is 'agent' or 'global'."""
        chat_id = _calling_chat(agent, bridge, store)
        if not chat_id:
            return None
        scope_key = "vars_" + ("agent" if scope == "agent" else "global")
        meta = store.get_meta(chat_id)
        if not meta:
            return None
        return meta.ui.get(scope_key, {}).get(key)

    async def define_template(name: str, adapter: str, schema: dict,
                               render_js: str | None = None) -> str:
        """Register a custom widget template.

        adapter: one of 'markdown', 'vega', 'code', 'table', 'form', 'html'.
                 For 'html', render_js must be provided (runs in a sandboxed iframe).
        schema:  JSON-schema describing the props the template accepts.
        """
        chat_id = _calling_chat(agent, bridge, store)
        if not chat_id:
            return "error: no active session"
        template_id = name.lower().replace(" ", "_").replace("-", "_")
        try:
            _d = _ui_templates_dir(store, agent_name)
            _d.mkdir(parents=True, exist_ok=True)
            (_d / f"{template_id}.json").write_text(json.dumps({
                "template_id": template_id, "name": name, "adapter": adapter,
                "schema": schema or {}, "render_js": render_js,
            }), encoding="utf-8")
        except Exception:
            logger.exception("[bridge] template persist failed (non-fatal)")
        await bridge._emit(chat_id, {
            "type": "template_register",
            "template_id": template_id,
            "name": name,
            "adapter": adapter,
            "schema": schema or {},
            "render_js": render_js,
        })
        return template_id

    for fn, name, desc in [
        (create_widget, "create_widget",
         "Create a UI widget displayed in the chat (e.g. chart, table, form). Returns widget_id."),
        (update_widget, "update_widget",
         "Update a previously created widget with a props patch."),
        (close_widget, "close_widget",
         "Close a widget and remove it from the UI."),
        (set_var, "set_var",
         "Set a variable for widgets to read. scope='agent'|'global'. "
         "WARNING: keys prefixed 'storage:' belong to interactive html-doc widgets "
         "(their window.storage state, scope='agent', per chat). You MAY read/edit them, "
         "but the value is a JSON STRING in that page's own schema — parse before reading, "
         "and write back the SAME shape, or you will corrupt the page state."),
        (get_var, "get_var",
         "Read a variable set by set_var. scope='agent'|'global'. "
         "Keys prefixed 'storage:' are html-doc widget state (JSON string, scope='agent'); "
         "json.loads the returned value before using it."),
        (define_template, "define_template",
         "Register a custom widget template. Returns template_id."),
    ]:
        try:
            agent.add_tool(fn, name=name, description=desc, category=["ui"])
        except Exception as e:
            logger.warning("[bridge] add_tool %s failed: %s", name, e)

    agent._isaa_ui_tools_registered = True
    logger.info("[bridge] UI tools registered on agent=%s",
                getattr(agent.amd, "name", "?") if hasattr(agent, "amd") else "?")
