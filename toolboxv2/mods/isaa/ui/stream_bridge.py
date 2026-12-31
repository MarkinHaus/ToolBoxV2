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
from datetime import datetime
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional

logger = logging.getLogger("isaa.ui.bridge")

# Chat of the run the current task belongs to. `agent.active_session` is one value per
# agent: with two chats on the same agent it names the one started last, not the caller.
_run_chat: ContextVar[str | None] = ContextVar("isaa_ui_run_chat", default=None)

# An engine that ignores a cancel (hanging model call) is stopped hard after this time.
CANCEL_GRACE_S = 5.0
# A rollback waits this long for the engine to finish writing about ended runs.
FINALIZE_WAIT_S = 120.0
RESUMABLE = ("paused", "max_iterations")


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
    resume: bool = False  # goes on with run_id instead of starting from a message
    ctx: Any = None  # the engine's ExecutionContext, once there is one
    steering: list[str] = field(default_factory=list)  # hints the engine does not have yet
    pausing: bool = False
    # What /live shows, collected from the chunks of this chat: engine.live is shared by all chats
    phase: str = "start"
    tool: str = ""
    narrator: str = ""
    reasoning: str = ""
    status_msg: str = ""
    plan: str = ""
    max_iter: int = 0
    tokens_used: int = 0
    tokens_max: int = 0
    cache_pct: int | None = None  # prompt cache hits of the run, None: the provider reports nothing
    cache_last_pct: int | None = None
    skills: list[str] = field(default_factory=list)
    persona: str = "default"

    def observe(self, ctype: str, chunk: dict) -> None:
        for key, attr in (("status_msg", "status_msg"), ("narrator_mini_plan", "plan"), ("max_iter", "max_iter"),
                          ("tokens_used", "tokens_used"), ("tokens_max", "tokens_max"), ("skills", "skills"),
                          ("cache_pct", "cache_pct"), ("cache_last_pct", "cache_last_pct"),
                          ("persona", "persona")):
            if key in chunk:
                setattr(self, attr, chunk[key])
        if chunk.get("narrator_msg"):
            self.narrator = str(chunk["narrator_msg"])
        if ctype == "iteration_start":
            self.phase, self.tool, self.reasoning = "thinking", "", ""
        elif ctype == "reasoning":
            self.phase, self.reasoning = "thinking", (self.reasoning + str(chunk.get("chunk", "")))[-300:]
        elif ctype == "tool_result":
            self.phase, self.tool = "thinking", ""
        elif ctype == "content":
            self.phase, self.tool = "writing", ""
        elif ctype == "tool_start":
            self.phase, self.tool = "tool", str(chunk.get("name", ""))
        elif ctype == "post_processing":
            self.phase, self.tool = "saving", ""

    def waiting(self) -> int:
        return len(self.steering) + len(getattr(self.ctx, "steering", ()))

    def take_steering(self) -> list[str]:
        """Every hint no model call has seen, oldest first; they are removed from the run."""
        queued = getattr(self.ctx, "steering", None)
        texts = [*(queued or ()), *self.steering]
        self.steering.clear()
        if queued:
            queued.clear()
        return texts


def history_from_frames(frames: list[dict]) -> list[dict]:
    """Session history that says what the chat shows: the messages of the user, and per turn one
    assistant message with the visible text, the answers and one line per tool call."""
    history: list[dict] = []
    parts: list = []  # str, or [name, args, result, id] of a tool call
    text: list[str] = []

    def end_text():
        if joined := "".join(text).strip():
            parts.append(joined)
        text.clear()

    def short(value) -> str:
        value = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
        return value if len(value) <= 500 else value[:500] + "..."

    def end_turn():
        end_text()
        lines = [p if isinstance(p, str) else
                 f"[tool {short(p[0])}({short(p[1])})" + ("]" if p[2] is None else f" -> {short(p[2])}]")
                 for p in parts]
        if lines:
            history.append({"role": "assistant", "content": "\n".join(lines)})
        parts.clear()

    for f in frames:
        kind = f.get("type")
        if kind in ("user_msg", "steering"):
            end_turn()
            content = f.get("text", "")
            for att in f.get("attachments") or []:
                if att.get("vfs_path"):
                    content += f"\n\n[Attached: {att['vfs_path']}]"
            history.append({"role": "user", "content": content})
        elif kind == "content":
            text.append(str(f.get("chunk", "")))
        elif kind == "tool_start" and f.get("name") != "final_answer":
            end_text()
            parts.append([f.get("name", ""), f.get("args", ""), None, f.get("id")])
        elif kind == "tool_result":
            calls = [p for p in parts if not isinstance(p, str) and p[2] is None]
            call = next((p for p in calls if f.get("id") and p[3] == f.get("id")), None) or next(
                (p for p in calls if p[0] == f.get("name")), None)
            if call:
                call[2] = f.get("result", "")
        elif kind in ("final_answer", "max_iterations"):
            answer = str(f.get("answer") or "").strip()
            end_text()
            if answer and not any(isinstance(p, str) and answer in p for p in parts):
                parts.append(answer)
    end_turn()
    return history


def _revert_files(vfs, mark: int) -> tuple[int, list[str]]:
    """Undo every VFS change from `mark` on, newest first. -> (files reverted, paths that failed)
    Engine files (dot folders) are reverted too but not reported: the user never sees them."""
    done: set[int] = set()
    reverted: set[str] = set()
    failed: set[str] = set()
    for delta in reversed([d for d in vfs._change_log if d.index >= mark]):
        # A shadow file that was never loaded has no recorded content; reverting would delete it.
        unknown = delta.before_content is None and (
            delta.action == "delete" or (delta.action in ("write", "edit", "append") and delta.before_meta is not None))
        result = {"success": False} if unknown else vfs.revert_delta(delta.index)
        hidden = "/." in delta.path
        if result.get("success"):
            done.add(delta.index)
            if not hidden and delta.action not in ("mkdir", "rmdir"):
                reverted.add(delta.path)
        else:
            logger.warning("[bridge] rollback: %s of %s not reverted: %s",
                           delta.action, delta.path, result.get("error", "old content unknown"))
            if not hidden:
                failed.add(delta.path)
    vfs._change_log[:] = [d for d in vfs._change_log if d.index not in done]
    return len(reverted - failed), sorted(failed)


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
        self._kept: dict[str, list[str]] = {}  # hints of a paused run, for its resume
        self._marks: dict[str, tuple[Any, dict[str, int]]] = {}  # chat -> (vfs, step_id -> delta counter)
        self._rolling: set[str] = set()
        self._paused_on_disk: dict[str, tuple[str, dict | None]] = {}  # chat -> (run_id, answer)
        self._paused_in_store: dict[str, tuple[int, str, dict | None]] = {}  # chat -> (seq, run_id, answer)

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
        if self.is_running(chat_id) or chat_id in self._rolling:
            return False
        self._loop = asyncio.get_running_loop()
        rs = RunningStream(chat_id=chat_id, agent_name=agent_name, started_at=time.time(),
                           loop=asyncio.get_running_loop())
        user_frame = {"type": "user_msg", "text": text, "attachments": attachments or [], "agent": agent_name}
        if source:
            user_frame["source"] = source
        # No await between the check and the registration: nobody else can slip in.
        user_frame["seq"] = self.store.append(chat_id, user_frame)
        self._register(rs, self._run(rs, text, attachments or [], user_frame))
        return True

    def _register(self, rs: RunningStream, run) -> None:
        rs.steering = self._kept.pop(rs.chat_id, [])
        self._paused_on_disk.pop(rs.chat_id, None)
        rs.task = asyncio.create_task(run)
        self._running[rs.chat_id] = rs

    async def resume(self, chat_id: str) -> bool:
        """Go on with the paused (or step-limited) run of this chat. False: nothing was started."""
        if self.is_running(chat_id) or chat_id in self._rolling:  # a second click
            return False
        meta = self.store.get_meta(chat_id)
        if meta is None or not meta.run_id:
            await self._send(chat_id, {"type": "notice", "code": "not_resumable"})
            return False
        self._loop = asyncio.get_running_loop()
        rs = RunningStream(chat_id=chat_id, agent_name=meta.agent or "self", run_id=meta.run_id,
                           resume=True, started_at=time.time(), loop=self._loop)
        # No await between the check and the registration: nobody else can slip in.
        self._register(rs, self._run(rs, "", [], None))
        return True

    async def _resume_stream(self, rs: RunningStream):
        """The chunks of the resumed run, or None if it cannot go on."""
        try:
            engine = rs.agent._get_execution_engine()
            ctx = getattr(engine, "_active_executions", {}).get(rs.run_id)
            if ctx is not None and ctx.status not in RESUMABLE:
                return None
            stored = self._stored_pause(rs.chat_id, rs.run_id)
            reason = ctx.status if ctx is not None else (stored or {}).get("reason", "paused")
            got = await rs.agent.resume_execution(rs.run_id, stream=True)
            if isinstance(got, str):
                logger.info("[bridge] resume of %s refused: %s", rs.run_id, got)
                return None
            stream, rs.ctx = got
        except Exception:
            logger.exception("[bridge] resume of %s failed", rs.run_id)
            return None
        self._to_context(rs, rs.ctx)  # before the first iteration reads the queue
        await self._emit(rs.chat_id, {"type": "resumed", "reason": reason})
        return stream(rs.ctx)

    @staticmethod
    def _to_context(rs: RunningStream, ctx) -> None:
        if rs.steering and hasattr(ctx, "steering"):
            ctx.steering.extend(rs.steering)
            rs.steering.clear()
            rs.ctx = ctx

    @staticmethod
    def _hand_over_steering(rs: RunningStream) -> None:
        """Give waiting hints to the engine as soon as it has a context for this run."""
        steer = getattr(rs.agent, "steer", None)
        while steer and rs.steering and steer(rs.chat_id, rs.steering[0]):
            rs.steering.pop(0)

    async def steer(self, chat_id: str, text: str) -> bool:
        """A hint for the running agent. False: nothing runs in this chat."""
        if not self.is_running(chat_id):
            return False

        async def add(rs: RunningStream) -> bool:
            if self._running.get(chat_id) is not rs:
                return False
            rs.steering.append(text)
            self._hand_over_steering(rs)
            await self._emit(chat_id, {"type": "steering", "text": text})
            return True

        return await self._on_run_loop(self._running[chat_id], add)

    def live(self, chat_id: str) -> dict | None:
        """State of the running answer; safe to call from another thread."""
        rs = self._running.get(chat_id)
        if rs is None or not self.is_running(chat_id):
            return None
        return {
            "phase": rs.phase, "tool": rs.tool, "thought": rs.narrator or rs.reasoning,
            "status_msg": rs.status_msg, "plan": rs.plan,
            "iteration": rs.current_iter, "max_iterations": rs.max_iter,
            "tokens_used": rs.tokens_used, "tokens_max": rs.tokens_max,
            "context_pct": round(100 * rs.tokens_used / rs.tokens_max, 1) if rs.tokens_max else 0.0,
            "cache_pct": rs.cache_pct, "cache_last_pct": rs.cache_last_pct,
            "skills": list(rs.skills), "persona": rs.persona,
            "started_at": rs.started_at, "pausing": rs.pausing, "steering_waiting": rs.waiting(),
        }

    def loaded_agent(self, name: str):
        """The agent if it is built already, else None."""
        return getattr(self.isaa, "config", {}).get(f"agent-instance-{name}")

    def resumable(self, chat_id: str) -> dict | None:
        """{"run_id", "reason", "iteration"} if resume() can go on; only reads."""
        meta = self.store.get_meta(chat_id)
        if self.is_running(chat_id) or meta is None or not meta.run_id:
            return None
        agent = self.loaded_agent(meta.agent or "self")
        if agent is None:
            return self._stored_pause(chat_id, meta.run_id)
        if getattr(getattr(agent, "amd", None), "engine", None) == "page":
            return None
        engine = getattr(agent, "_execution_engine_cache", None)
        ctx = getattr(engine, "_active_executions", {}).get(meta.run_id)
        if ctx is not None:
            if ctx.status not in RESUMABLE:
                return None
            reason = "error" if getattr(ctx, "error", "") else ctx.status
            return {"run_id": meta.run_id, "reason": reason, "iteration": ctx.current_iteration}
        cached = self._paused_on_disk.get(chat_id)
        if cached is None or cached[0] != meta.run_id:  # reading the run files on every poll is too much
            obs = getattr(agent, "obs", None)
            hit = next((r for r in (obs.get_interrupted_runs() if obs else [])
                        if r["run_id"] == meta.run_id and r["has_snapshot"]), None)
            answer = None
            if hit:
                stored = self._stored_pause(chat_id, meta.run_id)
                answer = {"run_id": meta.run_id, "reason": (stored or {}).get("reason", "paused"),
                          "iteration": hit["last_step_id"]}
            cached = self._paused_on_disk[chat_id] = (meta.run_id, answer)
        return cached[1]

    def _stored_pause(self, chat_id: str, run_id: str) -> dict | None:
        """What the frames of the chat say about its last run."""
        seq = self.store.last_seq(chat_id)
        cached = self._paused_in_store.get(chat_id)
        if cached is None or cached[:2] != (seq, run_id):
            found = None
            for f in self.store.replay(chat_id):
                if f.get("type") in RESUMABLE:  # the "done" behind it does not change that
                    found = {"run_id": run_id, "reason": f["type"], "iteration": f.get("iter", 0)}
                elif f.get("type") in ("user_msg", "resumed", "final_answer", "cancelled", "error"):
                    found = None
            cached = self._paused_in_store[chat_id] = (seq, run_id, found)
        return cached[2]

    def forget(self, chat_id: str) -> None:
        for cache in (self._kept, self._marks, self._paused_on_disk, self._paused_in_store):
            cache.pop(chat_id, None)

    # ------------------------------------------------------------------ rollback
    def is_rolling_back(self, chat_id: str) -> bool:
        return chat_id in self._rolling

    async def rollback(self, chat_id: str, step_id: str) -> dict | None:
        """Cut the chat before step_id: end the run, take back its files, give the session the history
        that is left. Broadcasts rollback_done and returns its fields; None: unknown step_id."""
        if chat_id in self._rolling or not any(f.get("step_id") == step_id for f in self.store.replay(chat_id)):
            return None
        self._rolling.add(chat_id)
        try:
            return await self._on_loop(self._rollback(chat_id, step_id), self._loop)
        finally:
            self._rolling.discard(chat_id)

    async def _rollback(self, chat_id: str, step_id: str) -> dict:
        await self.cancel(chat_id, wait=True)  # else the run writes on behind the cut
        meta = self.store.get_meta(chat_id)
        agent = session = None
        settled = False
        try:
            # Built if need be: a session that is loaded later would bring the cut turns back.
            agent = await self.agent((meta.agent if meta else "") or "self")
            session = await agent.session_manager.get_or_create(chat_id)
            settled = await self._end_runs(agent._get_execution_engine(), chat_id)
            if meta and meta.run_id and getattr(agent, "obs", None):
                agent.obs.forget_paused(meta.run_id)
        except Exception:
            logger.exception("[bridge] rollback: agent of chat %s not reachable", chat_id)

        frames = self.store.read_all(chat_id)
        cut = next(i for i, f in enumerate(frames) if f.get("step_id") == step_id)
        steps = [f.get("step_id") for f in frames[cut:] if f.get("type") == "iteration_start"]
        if frames[cut].get("type") != "iteration_start":  # the cut lies inside an iteration
            for f in reversed(frames[:cut]):
                if f.get("type") == "user_msg":
                    break
                if f.get("type") == "iteration_start":
                    steps.insert(0, f.get("step_id"))
                    break
        vfs = getattr(session, "vfs", None)
        marked, marks = self._marks.get(chat_id, (None, {}))
        reverted, failed = None, []
        if steps and steps[0] in marks and vfs is marked:
            try:
                reverted, failed = _revert_files(vfs, marks[steps[0]])
            except Exception:
                logger.exception("[bridge] rollback: files of chat %s not reverted", chat_id)

        new_last = self.store.truncate_after(chat_id, step_id)
        self.store.update_meta(chat_id, run_id=None)
        left = {f.get("step_id") for f in frames[:cut]}
        for gone in [s for s in marks if s not in left]:
            del marks[gone]
        self._kept.pop(chat_id, None)
        self._paused_on_disk.pop(chat_id, None)
        self._paused_in_store.pop(chat_id, None)

        turn = next((f for f in reversed(frames[:cut]) if f.get("type") == "user_msg"), None)
        since = datetime.fromisoformat(turn["ts"]).timestamp() if turn and turn.get("ts") else None
        if agent is not None:
            manager = getattr(agent._get_execution_engine(), "_sub_managers", {}).get(chat_id)
            if manager is not None:
                manager.discard_since(since)

        memory = False
        if session is not None:
            try:
                chat = session._chat_session
                # not add_message: that would write every entry to the long-term memory again
                chat.history = history_from_frames(self.store.read_all(chat_id))[-chat.max_length:]
                if since is not None:
                    # The memory holds one summary per turn, so the whole cut turn goes.
                    await asyncio.to_thread(chat.forget_since, since)
                memory = settled and since is not None
                await agent.save()
            except Exception:
                logger.exception("[bridge] rollback: history of chat %s not rebuilt", chat_id)
        result = {"new_last_seq": new_last, "files_reverted": reverted, "files_failed": failed, "memory": memory}
        await self._send(chat_id, {"type": "rollback_done", **result})
        return result

    async def _end_runs(self, engine, chat_id: str) -> bool:
        """Nothing of the chat's runs may go on or be resumed. False: the engine still writes."""
        manager = getattr(engine, "_sub_managers", {}).get(chat_id)
        if manager is not None:
            tasks = [s._task for s in list(manager._sub_agents.values()) if s._task and not s._task.done()]
            for sub_id in list(manager._sub_agents):
                manager.cancel(sub_id, "the chat was rolled back")
            if tasks:
                await asyncio.wait(tasks, timeout=CANCEL_GRACE_S)
        late = set()
        # A finalize writes its summary into the session history after the run has ended.
        if pending := list(getattr(engine, "_pending_finalize_tasks", {}).values()):
            _, late = await asyncio.wait(pending, timeout=FINALIZE_WAIT_S)
        # Else the next message resumes the old run with everything it knew.
        runs = getattr(engine, "_active_executions", {})
        for run_id in [r for r, c in list(runs.items()) if c.session_id == chat_id]:
            runs.pop(run_id, None)
        getattr(engine, "_session_last_run", {}).pop(chat_id, None)
        return not late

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

    async def _run(self, rs: RunningStream, text: str, attachments: list[dict], user_frame: dict | None) -> None:
        chat_id = rs.chat_id
        _run_chat.set(chat_id)
        ended = False
        try:
            if user_frame:
                await self._send(chat_id, user_frame)
            agent = rs.agent = await self.agent(rs.agent_name)
            await self._prepare(chat_id, rs.agent_name, agent)
            engine = agent._get_execution_engine() if hasattr(agent, "_get_execution_engine") else None

            if rs.resume:
                stream = await self._resume_stream(rs)
                if stream is None:
                    await self._not_resumed(rs)
                    return
            else:
                # Build query — append upload paths if any.
                query = text
                for att in attachments:
                    vfs_path = att.get("vfs_path")
                    if vfs_path:
                        query += f"\n\n[Attached: {vfs_path}]"
                # A new message resumes a paused run by itself: its kept hints go with it.
                last = getattr(engine, "_active_executions", {}).get(
                    getattr(engine, "_session_last_run", {}).get(chat_id))
                if last is not None and last.status in RESUMABLE:
                    self._to_context(rs, last)
                stream = agent.a_stream(query=query, session_id=chat_id)

            try:
                async for chunk in stream:
                    # A sub-agent's chunks neither belong into the chat nor end its run.
                    if "_sub_agent_id" in chunk:
                        continue
                    # The engine map names the run of THIS session. It is read every time: the
                    # first chunk can still show the previous (paused) run of the chat.
                    last_run = getattr(engine, "_session_last_run", None) or {}
                    rs.run_id = last_run.get(chat_id) or rs.run_id or chunk.get("run_id") or None
                    rs.ctx = getattr(engine, "_active_executions", {}).get(rs.run_id) or rs.ctx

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
                            self._mark(rs, chunk["step_id"])

                    crash = getattr(rs.ctx, "error", "") if ctype == "done" else ""
                    if crash and rs.status != "error":  # the engine reports it only as a failed "done"
                        rs.status, rs.error = "error", crash
                        await self._emit(chat_id, {"type": "error", "error": crash, "step_id": chunk.get("step_id")})
                    rs.observe(ctype, chunk)
                    self._note(rs, ctype, chunk)
                    ended = ended or ctype in TERMINAL_TYPES
                    if rs.steering:
                        self._hand_over_steering(rs)
                    await self._emit(chat_id, chunk)
            finally:
                if rs.resume:  # a_stream saves by itself
                    await self._save(agent)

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

    def _mark(self, rs: RunningStream, step_id: str) -> None:
        """Where the file changes of this iteration begin, for a rollback."""
        sessions = getattr(rs.agent, "session_manager", None)
        vfs = getattr(sessions.get(rs.chat_id) if sessions else None, "vfs", None)
        if not hasattr(vfs, "_delta_counter"):
            return
        marked, marks = self._marks.get(rs.chat_id, (None, {}))
        if marked is not vfs:  # a new session counts from the start again
            marks = {}
            self._marks[rs.chat_id] = (vfs, marks)
        marks.setdefault(step_id, vfs._delta_counter)

    @staticmethod
    async def _save(agent) -> None:
        try:
            await agent.save()
        except Exception:
            logger.exception("[bridge] agent state not saved")

    async def _not_resumed(self, rs: RunningStream) -> None:
        rs.status = "not_resumable"
        if self._running.get(rs.chat_id) is rs:
            del self._running[rs.chat_id]
        if rs.steering:
            self._kept[rs.chat_id] = rs.steering  # they go with the next message
        await self._send(rs.chat_id, {"type": "notice", "code": "not_resumable"})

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
        if self._running.get(rs.chat_id) is not rs:
            return
        # No await from here to the next start: steer() sees either this run or the next one.
        del self._running[rs.chat_id]
        self._paused_on_disk.pop(rs.chat_id, None)
        waiting = rs.take_steering()
        if not waiting:
            return
        if rs.status == "done":  # the run was faster than the hint: it is the next message
            await self.start(rs.chat_id, rs.agent_name, "\n".join(waiting), source="steering")
        else:  # paused, failed or cancelled: the chat shows the hint, so the next model call gets it
            self._kept[rs.chat_id] = waiting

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

    async def _pause(self, rs: RunningStream) -> bool:
        try:
            if await rs.agent.pause_execution(rs.run_id) is None:
                return False
        except Exception:
            logger.exception("[bridge] pause failed")
            return False
        rs.pausing = True
        await self._send(rs.chat_id, {"type": "pausing"})  # it takes effect after this step
        return True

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
               form: {'title', 'submit_label', 'fields': [{'id', 'label', 'type': 'text'|'textarea'|'number'|'select',
               'options': [...], 'default'}]}. The answers arrive as the next message of the user: end your turn, do not wait.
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
                 Plain elements (h2, p, table, label > input, button, button.main, .card, .row, .pill) already have
                 the look of the UI in dark and light: write no CSS for them. Other colours only as
                 var(--text-main), --soft, --accent, --good, --bad, --amber, --edge, --lift.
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
         "Create a UI widget displayed in the chat (e.g. chart, table, form). Returns widget_id. "
         "Answers of a form arrive as a message of the user."),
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
         "Register a custom widget template. Returns template_id. HTML in it already has the look of the UI, "
         "dark and light: use plain elements and var(--accent), var(--soft), var(--good), var(--bad), no fixed colours."),
    ]:
        try:
            agent.add_tool(fn, name=name, description=desc, category=["ui"])
        except Exception as e:
            logger.warning("[bridge] add_tool %s failed: %s", name, e)

    agent._isaa_ui_tools_registered = True
    logger.info("[bridge] UI tools registered on agent=%s",
                getattr(agent.amd, "name", "?") if hasattr(agent, "amd") else "?")
