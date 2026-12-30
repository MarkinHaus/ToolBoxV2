"""
Sub-Agent System - Parallel Task Execution for FlowAgent

One flow for both engines (V3 = default, page via isaa.engine.sub_agent_engine in the manifest;
ISAA_SUB_AGENT_ENGINE and amd.sub_agent_engine override it): spawn -> wait_for / sub_agents_status -> resume_sub_agent.

- Every sub runs in its own task; a wait timeout only ends the waiting.
- LLM errors and empty replies: 1 + len(RETRY_DELAYS) attempts, then "paused" with the
  reason. Everything that did not complete keeps its context and can be resumed.
- A sub sees the parent's VFS through SubAgentVFS and writes only to its output_dir.
- Steps and summary of every sub lie read-only in the parent's VFS: /.sub/<id>/.
- Finished subs release session, tools and engine.
- Max depth = 1 (NO sub-sub-agents!)

Author: FlowAgent V3
"""

import asyncio
import contextvars
import json
import os
import posixpath
import time
import uuid
from dataclasses import dataclass, field, replace
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, AsyncIterator, Iterable, Optional

from toolboxv2 import get_logger
from toolboxv2.mods.isaa.base.Agent.vfs_v2 import (
    FileBackingType,
    PathIndexDict,
    ShadowMount,
    VFSDirectory,
    VFSFile,
    VirtualFileSystemV2,
)

logger = get_logger()

# Pauses between the attempts of one LLM call of a sub-agent (n pauses = n + 1 attempts)
RETRY_DELAYS: tuple[float, ...] = (2.0, 10.0)
# Main agent: the router already waits out a provider failure, except when half of the reply is there.
# Only the engine can drop that half and ask again.
BROKEN_REPLY_DELAYS: tuple[float, ...] = (1.0, 5.0)
# Chunks of subs nobody is waiting for; beyond that the oldest go (never the end messages)
CHUNK_QUEUE_MAX = 2000
CONTEXT_ROOT = "/.sub"
_RESULT_CHARS = 6000

# Sub-agent the current task works for; FlowAgent books the token usage of each LLM call on it
current_sub: contextvars.ContextVar[Optional["SubAgentState"]] = contextvars.ContextVar(
    "isaa_current_sub_agent", default=None)


# =============================================================================
# LLM RETRY (both engines)
# =============================================================================

class EmptyReplyError(RuntimeError):
    """The model answered with neither text nor a tool call."""


def is_permanent_error(err: BaseException) -> bool:
    """Errors that the same request will produce again (bad request, key, rights, model name)."""
    return (getattr(err, "status_code", None) in (400, 401, 403, 404) and not is_outage(err)
            or isinstance(err, (AttributeError, NotImplementedError, TypeError)))


def is_outage(err: BaseException) -> bool:
    """The provider failed (connection, overload, rate limit), not the request."""
    from toolboxv2.mods.isaa.base.IntelligentRateLimiter.intelligent_rate_limiter import classify_error
    return classify_error(err) is not None


class RetryingLLM:
    """LLM port of the page engine with the retry rule of the sub-agents."""

    def __init__(self, llm: Any):
        self._llm = llm

    async def complete(self, messages: list[dict], tools: list[dict]):
        for delay in (*RETRY_DELAYS, None):
            try:
                return await self._llm.complete(messages, tools)
            except Exception as e:
                if delay is None or is_permanent_error(e):
                    raise
                logger.warning("Sub-agent LLM call failed (%s), next attempt in %ss", e, delay)
            await asyncio.sleep(delay)

    async def stream(self, messages: list[dict], tools: list[dict]) -> AsyncIterator:   # text, at the end a Reply
        for delay in (*RETRY_DELAYS, None):
            try:
                # the engine shows the text after the call anyway, so a failed half never gets out
                chunks = [c async for c in self._llm.stream(messages, tools)]
                if not any(c.strip() if isinstance(c, str) else c.calls for c in chunks):
                    raise EmptyReplyError("the model returned an empty reply")
                break
            except Exception as e:
                if delay is None or is_permanent_error(e):
                    raise
                logger.warning("Sub-agent LLM call failed (%s), next attempt in %ss", e, delay)
            await asyncio.sleep(delay)
        for c in chunks:
            yield c


# =============================================================================
# DATA STRUCTURES
# =============================================================================

class SubAgentStatus(Enum):
    """Sub-agent execution status"""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    TIMEOUT = "timeout"
    MAX_ITERATIONS = "max_iterations"  # Hit max iterations
    PAUSED = "paused"  # Stopped by an LLM error or by the parent; can be resumed


@dataclass
class SubAgentConfig:
    """Configuration for sub-agent execution"""
    max_tokens: int = int(os.getenv("SUB_AGENT_MAX_TOKENS", "512000"))  # Token budget for this sub-agent
    max_iterations: int = int(os.getenv("SUB_AGENT_MAX_ITERATIONS", "120"))  # Max execution iterations
    timeout_seconds: int = int(os.getenv("SUB_AGENT_MAX_TIMEOUT", "1800"))  # Timeout in seconds

    # Inherited from parent (set at spawn time)
    model_preference: str = "fast"


@dataclass
class SubAgentState:
    """Runtime state of a sub-agent"""
    id: str
    task: str
    output_dir: str
    config: SubAgentConfig

    # Status
    status: SubAgentStatus = SubAgentStatus.PENDING
    started_at: datetime | None = None
    completed_at: datetime | None = None

    # Results
    result: str | None = None
    error: str | None = None
    tokens_used: int = 0
    iterations_used: int = 0
    files_written: list[str] = field(default_factory=list)

    # Async handling
    _task: asyncio.Task | None = field(default=None, repr=False)

    # Resume support
    execution_context: Optional['ExecutionContext'] = None  # V3: preserved context (page keeps it in the engine)
    resumable: bool = False  # Can this be resumed?
    session_id: str = ""  # Session ID
    engine: Optional[Any] = None  # Sub-agent engine instance
    runtime: str = "v3"  # "v3" = ExecutionEngine, "page" = PageEngine (native)
    iteration_limit: int = 0  # iterations_used at which the current run stops
    cancel_reason: str = ""
    started: bool = False  # the current task has entered _run
    log: Optional["SubAgentLog"] = field(default=None, repr=False)  # steps + summary for the parent


@dataclass
class SubAgentResult:
    """Result returned from wait_for"""
    id: str
    success: bool
    status: SubAgentStatus
    result: str | None
    error: str | None
    output_dir: str
    files_written: list[str]
    tokens_used: int
    duration_seconds: float
    task: str = ""  # NEW: Original task
    token_budget: int = 0  # Fix R2 09.11.2026: Budget im Result (state wird nach completed geloescht)
    context_path: str = ""  # read-only folder with summary.md + history.jsonl in the parent's VFS

    # Resume support fields
    max_iterations_reached: bool = False  # Hit max iterations?
    resumable: bool = False  # Can be resumed?
    iterations_used: int = 0  # Total iterations used
    runtime: str = "v3"
    max_iterations: int = 0
    started_at: datetime | None = None
    completed_at: datetime | None = None


# =============================================================================
# CONTEXT OF A SUB-AGENT FOR ITS PARENT
# =============================================================================

class SubAgentLog:
    """Steps and summary of one sub-agent on disk, readable for the parent under /.sub/<id>/.

    Only the last steps stay in RAM; history.jsonl gets one line per event."""

    def __init__(self, state: "SubAgentState", root: Path, vfs: Any):
        self.state, self.vfs = state, vfs
        self.path = f"{CONTEXT_ROOT}/{state.id}"
        self.dir = root / state.id
        self.steps: list[str] = []          # last tool calls, one line each
        self.text = ""                      # last text of the sub-agent
        self._pending: list[str] = []
        self._content: list[str] = []
        self.dir.mkdir(parents=True, exist_ok=True)
        self._mount(root)
        self._add("task", content=state.task)
        self.flush()

    # -- parent's VFS ------------------------------------------------------
    def _mount(self, root: Path) -> None:
        """Index entries instead of vfs.mount(): one read-only, short-listed folder for all subs, no polling."""
        if not hasattr(self.vfs, "mounts"):
            return
        if CONTEXT_ROOT not in self.vfs.mounts:
            self.vfs.mounts[CONTEXT_ROOT] = ShadowMount(
                vfs_path=CONTEXT_ROOT, local_path=str(root), readonly=True, auto_sync=False, brief=True)
            self.vfs.directories[CONTEXT_ROOT] = VFSDirectory(name=CONTEXT_ROOT[1:], readonly=True)
        self._show(self.dir, self.path, ("summary.md", "history.jsonl"))

    def _show(self, local: Path, path: str, names) -> None:
        self.vfs.directories.setdefault(path, VFSDirectory(name=local.name, readonly=True))
        for name in names:
            if f"{path}/{name}" not in self.vfs.files:
                self.vfs.files[f"{path}/{name}"] = VFSFile(
                    filename=name, backing_type=FileBackingType.SHADOW,
                    local_path=str(local / name), readonly=True)
        self.vfs._dirty = True

    def show_page(self) -> None:
        """page engine: its state and offloaded texts under <path>/page/ (reference '<sid>/x' = page/x)."""
        if self.state.runtime != "page" or self.state.engine is None or not hasattr(self.vfs, "mounts"):
            return
        root = Path(self.state.engine.root) / self.state.session_id
        for folder, _dirs, files in os.walk(root):
            rel = Path(folder).relative_to(root).as_posix()
            self._show(Path(folder), f"{self.path}/page" + ("" if rel == "." else f"/{rel}"), files)

    # -- events --------------------------------------------------------------
    def _add(self, kind: str, **data) -> None:
        self._pending.append(json.dumps({"step": self.state.iterations_used, "type": kind, **data},
                                        ensure_ascii=False, default=str))

    def _end_text(self) -> None:
        text = "".join(self._content).strip()
        self._content.clear()
        if text:
            self.text = text
            self._add("text", content=text)

    def feed(self, chunk: dict) -> None:
        kind = chunk.get("type")
        if kind in ("content", "content_chunk"):
            self._content.append(chunk.get("chunk", ""))
        elif kind == "tool_start":
            self._end_text()
            args = str(chunk.get("args", ""))
            self.steps = [*self.steps[-14:],
                          f"{self.state.iterations_used}. {chunk.get('name', '')} {' '.join(args.split())[:200]}"]
            self._add("tool_call", name=chunk.get("name", ""), args=chunk.get("args", ""))
        elif kind == "tool_result":
            self._add("tool_result", name=chunk.get("name", ""), result=str(chunk.get("result", "")))
        elif kind == "iteration_start":
            self._end_text()
            self.flush(summary=self.state.iterations_used % 10 == 1)
        elif kind in ("error", "warning"):
            self._add(kind, message=str(chunk.get("error") or chunk.get("message") or ""))

    def flush(self, summary: bool = True) -> None:
        """Write what is pending. A full disk must not stop the sub-agent."""
        if summary:
            self._end_text()
        lines, self._pending = self._pending, []
        try:
            if lines:
                with open(self.dir / "history.jsonl", "a", encoding="utf-8") as f:
                    f.write("\n".join(lines) + "\n")
            if summary:
                (self.dir / "summary.md").write_text(self._summary(), encoding="utf-8")
                meta = {**sub_agent_meta(self.state), "result": self.state.result or self.text}
                tmp = self.dir / "meta.json.tmp"
                tmp.write_text(json.dumps(meta, ensure_ascii=False, default=str), encoding="utf-8")
                os.replace(tmp, self.dir / "meta.json")
        except OSError as e:
            logger.warning("Sub-agent %s: context not written: %s", self.state.id, e)

    def _summary(self) -> str:
        s = self.state
        parts = [f"# Sub-Agent {s.id}: {s.status.value}", f"## Task\n{s.task}",
                 f"## State\n- iterations: {s.iterations_used}\n- tokens: {s.tokens_used}\n"
                 f"- output: {s.output_dir}\n- resumable: {'yes' if s.resumable else 'no'}"]
        if s.error:
            parts.append(f"## Reason\n{s.error}")
        if s.files_written:
            parts.append("## Files\n" + "\n".join(f"- {f}" for f in s.files_written[:50]))
        if s.result:
            parts.append(f"## Result\n{s.result}")
        elif self.text:
            parts.append(f"## Last text\n{self.text}")
        if self.steps:
            parts.append("## Last steps (all: history.jsonl)\n" + "\n".join(self.steps))
        return "\n\n".join(parts) + "\n"


# =============================================================================
# WHAT UIS READ ABOUT A SUB-AGENT (also after the process ended)
# =============================================================================

def sub_agent_meta(s: "SubAgentState | SubAgentResult") -> dict:
    """One sub-agent as plain data, from a live state or a finished result."""
    state = s if isinstance(s, SubAgentState) else None
    return {
        "id": s.id,
        "task": s.task,
        "status": s.status.value,
        "runtime": s.runtime,
        "iterations_used": s.iterations_used,
        "max_iterations": (state.iteration_limit or state.config.max_iterations) if state else s.max_iterations,
        "tokens_used": s.tokens_used,
        "token_budget": state.config.max_tokens if state else s.token_budget,
        "started_at": s.started_at.timestamp() if s.started_at else None,
        "completed_at": s.completed_at.timestamp() if s.completed_at else None,
        "narrator_msg": getattr(getattr(state.engine, "live", None), "narrator_msg", "") if state else "",
        "reason": s.error or "",
        "resumable": s.resumable,
        "files_written": list(s.files_written),
        "output_dir": s.output_dir,
    }


def sub_agent_log_root(agent: Any, agent_name: str, session_id: str) -> Path:
    """Folder with one sub-folder per sub-agent of this session. agent may be None (not built yet)."""
    obs = getattr(agent, "obs", None)
    if obs is None:
        from toolboxv2 import get_app
        base = Path(get_app().data_dir) / "Agents" / (agent.amd.name if agent is not None else agent_name)
    else:
        base = Path(obs.obs_dir).parent
    name = "".join(c if c.isalnum() or c in "-_." else "_" for c in session_id)
    return base / "sub_agents" / name


def stored_sub_agents(folder: Path, sub_ids: Iterable[str]) -> list[dict]:
    """meta.json of these sub-agents below `folder`. Meant for those the process does not know:
    one that was still running is "lost", and none can go on, because its context died with the process."""
    found = []
    for path in (Path(folder) / sub_id / "meta.json" for sub_id in sub_ids):
        if not path.is_file():
            continue
        try:
            meta = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            logger.warning("Sub-agent meta %s not readable: %s", path, e)
            continue
        if meta.get("status") in (SubAgentStatus.RUNNING.value, SubAgentStatus.PENDING.value):
            meta["status"] = "lost"
        meta["resumable"] = False
        found.append(meta)
    return found


class ChunkQueue(asyncio.Queue):
    """Chunks of all subs for the parent's stream. Full: the oldest chunk goes, never an end message."""

    def put_nowait(self, item: dict) -> None:
        if self.qsize() >= CHUNK_QUEUE_MAX:
            for i, old in enumerate(self._queue):
                if not (old.get("_sub_agent_meta") or {}).get("final"):
                    del self._queue[i]
                    break
        super().put_nowait(item)


# =============================================================================
# SUB-AGENT MANAGER
# =============================================================================

class SubAgentManager:
    """
    Manages sub-agent lifecycle and execution.

    Responsibilities:
    - Spawn sub-agents with isolated contexts
    - Track running sub-agents
    - Handle wait_for logic (single or multiple)
    - Enforce token budgets
    - Collect and report results

    CRITICAL: Enforces max_depth=1 (no sub-sub-agents)
    """

    def __init__(
        self,
        parent_engine: Any,  # ExecutionEngine
        parent_session: Any,  # AgentSessionV2
        is_sub_agent: bool = False
    ):
        """
        Initialize SubAgentManager.

        Args:
            parent_engine: Parent ExecutionEngine instance
            parent_session: Parent session for VFS access
            is_sub_agent: If True, spawn is DISABLED (prevents sub-sub-agents)
        """
        self.parent_engine = parent_engine
        self.parent_session = parent_session
        self.is_sub_agent = is_sub_agent

        # Active sub-agents
        self._sub_agents: dict[str, SubAgentState] = {}

        # Completed results (kept for reference)
        self._completed: dict[str, SubAgentResult] = {}
        # Shared queue for forwarding sub-agent chunks to parent stream
        self._chunk_queue: asyncio.Queue = ChunkQueue()
        self._release_tasks: set[asyncio.Task] = set()

    def can_spawn(self) -> bool:
        """Check if spawning is allowed (False if already a sub-agent)"""
        return not self.is_sub_agent

    async def spawn(
        self,
        task: str,
        output_dir: str,
        wait: bool = True,
        budget: int = 64000,
        max_iterations: int = 120,
        timeout: int = 1800
    ) -> str | SubAgentResult:
        """
        Spawn a new sub-agent.

        Args:
            task: Task description for the sub-agent
            output_dir: VFS directory where sub-agent can write (e.g., /sub/research)
            wait: If True, wait for the end. If False, return immediately with ID.
            budget: Token budget for this sub-agent
            timeout: Seconds to wait with wait=True; the sub-agent keeps running afterwards

        Returns:
            If wait=True: SubAgentResult
            If wait=False: sub_agent_id (str)

        Raises:
            RuntimeError: If called from a sub-agent (depth > 1)
        """
        if self.is_sub_agent:
            raise RuntimeError(
                "Sub-agents cannot spawn other sub-agents! "
                "Max depth is 1 to prevent infinite delegation."
            )

        # Generate unique ID
        sub_id = f"sub_{uuid.uuid4().hex[:8]}"

        # Normalize output_dir
        if not output_dir.startswith("/"):
            output_dir = f"/{output_dir}"
        if output_dir.startswith("/sub/"):
            output_dir = f"/global{output_dir}"
        if not output_dir.startswith("/global/sub/"):
            # Force sub-agent outputs under /global/sub/ (disk-backed via global mount)
            output_dir = f"/global/sub{output_dir}"

        # Create config
        config = SubAgentConfig(
            max_tokens=budget,
            timeout_seconds=timeout,
            max_iterations=max_iterations,
            model_preference=getattr(self.parent_engine, 'model_preference', 'fast')
        )


        # Create state
        state = SubAgentState(
            id=sub_id,
            task=task,
            output_dir=output_dir,
            config=config
        )

        self._sub_agents[sub_id] = state
        self._start(state, task)
        if wait:
            return (await self.wait_for(sub_id, timeout))[sub_id]
        return sub_id

    async def resume(
        self, sub_id: str, additional_iterations: int = 10, additional_budget: int = 3000,
        context: str | None = None, wait: bool = True,
    ) -> SubAgentResult:
        """Continue a stopped sub-agent in its old context. Raises ValueError if that is not possible."""
        state = self._sub_agents.get(sub_id)
        if state is None or not state.resumable:
            known = self._result(state) if state else self._completed.get(sub_id)
            if known is None:
                raise ValueError(f"unknown sub-agent '{sub_id}'")
            if known.status == SubAgentStatus.RUNNING:
                raise ValueError(f"'{sub_id}' is still running; use wait_for('{sub_id}')")
            raise ValueError(f"'{sub_id}' cannot be resumed (status: {known.status.value}). Its result is in "
                             f"{known.output_dir}, its steps in {known.context_path}/. "
                             f"For further work start a new one with spawn_sub_agent")
        state.config.max_tokens += additional_budget
        state.config.max_iterations = max(1, int(additional_iterations))
        self._completed.pop(sub_id, None)
        query = "Continue the task where you stopped; your previous steps are intact."
        if context:
            query += f"\n\nADDITIONAL CONTEXT FROM MAIN AGENT:\n{context}"
        self._start(state, f"{query}\n\nOriginal task: {state.task}")
        if wait:
            return (await self.wait_for(sub_id, state.config.timeout_seconds))[sub_id]
        return self._result(state)

    async def wait_for(
        self,
        sub_agent_ids: str | list[str],
        timeout: int = 300
    ) -> dict[str, SubAgentResult]:
        """
        Wait for one or more sub-agents to end. After the timeout the subs keep running
        and are reported with status "running".

        Args:
            sub_agent_ids: Single ID or list of IDs
            timeout: Timeout in seconds (applies to all)

        Returns:
            Dict mapping sub_agent_id to SubAgentResult
        """
        if isinstance(sub_agent_ids, str):
            ids = json.loads(sub_agent_ids) if '[' in sub_agent_ids else [sub_agent_ids]
        else:
            ids = list(sub_agent_ids)

        tasks = [st._task for st in map(self._sub_agents.get, ids) if st and st._task and not st._task.done()]
        if tasks:
            try:
                await asyncio.wait(tasks, timeout=timeout)
            except asyncio.CancelledError:          # the parent was stopped: its subs stop too, resumable
                for sub_id in ids:
                    self.cancel(sub_id, "stopped by the main agent")
                raise

        results = {}
        for sub_id in ids:
            if sub_id in self._completed:
                results[sub_id] = self._completed[sub_id]
            elif sub_id in self._sub_agents:
                results[sub_id] = self._result(self._sub_agents[sub_id])
            else:
                results[sub_id] = SubAgentResult(
                    id=sub_id, success=False, status=SubAgentStatus.FAILED, result=None,
                    error=f"Unknown sub-agent ID: {sub_id}", output_dir="", files_written=[],
                    tokens_used=0, duration_seconds=0)
        return results

    def cancel(self, sub_id: str, reason: str = "stopped by the user") -> bool:
        """Stop one running sub-agent; it ends as "paused" and can be resumed. False: it is not running."""
        state = self._sub_agents.get(sub_id)
        if state is None or state._task is None or state._task.done() or state.status != SubAgentStatus.RUNNING:
            return False
        state.cancel_reason = reason
        # A task cancelled before it started never runs its handler, and one cancelled during the
        # setup has no engine to resume: both see the reason in _run and stop there.
        if state.started and state.engine is not None:
            state._task.cancel()
        return True

    def cancel_all(self) -> None:
        """Stop all running subs; they end as "paused"."""
        for sub_id in list(self._sub_agents):
            self.cancel(sub_id, "stopped by the main agent")

    def discard_since(self, since: float | None) -> None:
        """The chat was cut at `since` (None: at its start): stopped subs from after it cannot go on."""
        for state in list(self._sub_agents.values()):
            running = state._task is not None and not state._task.done()
            if running or (since is not None and state.started_at and state.started_at.timestamp() < since):
                continue
            state.resumable = False
            if state.log:
                state.log.flush()
            self._completed[state.id] = self._result(state)
            del self._sub_agents[state.id]
            self._release_later(state)

    def _release_later(self, state: SubAgentState) -> None:
        task = asyncio.create_task(self._release(state))
        self._release_tasks.add(task)
        task.add_done_callback(self._release_tasks.discard)

    def _result(self, state: SubAgentState) -> SubAgentResult:
        end = state.completed_at or datetime.now()
        return SubAgentResult(
            id=state.id,
            success=state.status == SubAgentStatus.COMPLETED,
            status=state.status,
            result=state.result or (state.log.text if state.log else None),
            error=state.error,
            output_dir=state.output_dir,
            files_written=state.files_written,
            tokens_used=state.tokens_used,
            duration_seconds=(end - state.started_at).total_seconds() if state.started_at else 0.0,
            task=state.task,
            token_budget=state.config.max_tokens,
            context_path=self.context_path(state.id) if state.log else "",
            max_iterations_reached=state.status == SubAgentStatus.MAX_ITERATIONS,
            resumable=state.resumable,
            iterations_used=state.iterations_used,
            runtime=state.runtime,
            max_iterations=state.iteration_limit or state.config.max_iterations,
            started_at=state.started_at,
            completed_at=state.completed_at,
        )

    @staticmethod
    def context_path(sub_id: str) -> str:
        """Read-only folder in the parent's VFS with summary.md and history.jsonl of this sub-agent."""
        return f"{CONTEXT_ROOT}/{sub_id}"

    # ------------------------------------------------------------------
    # Engine selection: v3 (default) | page
    # ------------------------------------------------------------------
    def _sub_engine_kind(self) -> str:
        """"v3" (default) | "page" from the manifest (isaa.engine.sub_agent_engine). Optional overrides:
        ``ISAA_SUB_AGENT_ENGINE`` before ``amd.sub_agent_engine`` (one agent) before the manifest.
        Faellt auf v3 zurueck, wenn die Page-Engine nicht importierbar ist."""
        from toolboxv2.mods.isaa.base.Agent.execution_engine import get_engine_config  # circular at the top

        agent = getattr(self.parent_engine, "agent", None)
        kind = (os.getenv("ISAA_SUB_AGENT_ENGINE")
                or getattr(getattr(agent, "amd", None), "sub_agent_engine", None)
                or get_engine_config().sub_agent_engine)
        kind = str(kind).strip().lower()
        if kind != "page":
            if kind != "v3":
                logger.warning("Sub-agent: unknown engine %r (v3 | page) -> using V3", kind)
            return "v3"
        try:
            from toolboxv2.mods.isaa.base.Agent.page.isaa import make_page_sub_engine  # noqa: F401
        except Exception as e:
            logger.warning("Sub-agent: page engine unavailable (%s) -> falling back to V3", e)
            return "v3"
        if not hasattr(agent, "session_manager"):
            logger.warning("Sub-agent: parent agent has no session_manager -> falling back to V3")
            return "v3"
        return "page"

    # ------------------------------------------------------------------
    # One run of a sub-agent (first or resumed), same flow for both engines
    # ------------------------------------------------------------------
    def _start(self, state: SubAgentState, query: str) -> None:
        state.status, state.resumable = SubAgentStatus.RUNNING, False
        state.error = state.result = state.completed_at = None
        state.started_at = state.started_at or datetime.now()
        state.iteration_limit = state.iterations_used + state.config.max_iterations
        state.cancel_reason, state.started = "", False
        if state.log:
            state.log.flush()                       # resumed: the stored state says "running" again
        state._task = asyncio.create_task(self._run(state, query))

    async def _run(self, state: SubAgentState, query: str) -> None:
        current_sub.set(state)
        state.started = True
        try:
            if state.engine is None:
                await self._setup(state)
            if state.cancel_reason:
                raise asyncio.CancelledError
            await self._consume(state, query)
        except asyncio.CancelledError:
            state.status, state.error = SubAgentStatus.PAUSED, state.cancel_reason or "stopped by the main agent"
        except Exception as e:
            logger.warning("Sub-agent %s stopped: %s: %s", state.id, type(e).__name__, e)
            state.error = f"{type(e).__name__}: {e}"
            state.status = SubAgentStatus.PAUSED if state.engine is not None else SubAgentStatus.FAILED
        self._finish(state)

    async def _setup(self, state: SubAgentState) -> None:
        """Own session (own history and open files) on the parent's VFS, then the engine."""
        agent, parent = self.parent_engine.agent, self.parent_session
        state.runtime = self._sub_engine_kind()
        state.session_id = f"{parent.session_id}__sub__{state.id}"
        state.log = SubAgentLog(state, self._log_root(), parent.vfs)
        vfs = RestrictedVFSWrapper(
            SubAgentVFS(parent.vfs, state.session_id), state.output_dir,
            # engine internals: offloads, archive + task map, page store
            extra_write_dirs=("/.overflow", "/global/.memory", f"/.page/{state.session_id}"))
        session = await agent.session_manager.get_or_create(state.session_id, vfs=vfs, parent=parent)
        agent.init_session_tools(session)

        if state.runtime == "page":
            from toolboxv2.mods.isaa.base.Agent.page.isaa import make_page_sub_engine
            engine = make_page_sub_engine(
                agent, output_dir=state.output_dir, task=state.task,
                max_steps=state.config.max_iterations, budget=state.config.max_tokens)
            engine.llm = RetryingLLM(engine.llm)
            # /global-Mount-Root: _do_code_run stellt ihn Sub-Agent-Code als __VFS_ROOT__ bereit
            mount = parent.vfs.mounts.get("/global")
            engine.vfs_global_root = str(getattr(mount, "local_path", "") or "")
        else:
            from toolboxv2.mods.isaa.base.Agent.execution_engine import ExecutionEngine
            # CRITICAL: is_sub_agent=True prevents spawn_sub_agent from being available
            engine = ExecutionEngine(
                agent=agent, human_online=False, is_sub_agent=True,
                sub_agent_output_dir=state.output_dir, sub_agent_budget=state.config.max_tokens)
            engine.sub_agent_id = state.id
        state.engine = engine

    def _log_root(self) -> Path:
        return sub_agent_log_root(self.parent_engine.agent, "", self.parent_session.session_id)

    async def _stream(self, state: SubAgentState, query: str) -> AsyncIterator[dict]:
        """Chunks of the engine for one run of config.max_iterations more steps."""
        engine, steps = state.engine, state.config.max_iterations
        if state.runtime == "page":
            engine.cfg = replace(engine.cfg, max_steps=steps)
            done = state.iterations_used
            async for chunk in engine.stream(query, session=state.session_id):
                if chunk.get("type") == "iteration_start":
                    state.iterations_used = done + chunk.get("iteration", 0)
                    engine.live.narrator_msg = f"[{state.iterations_used}]"
                elif chunk.get("type") == "tool_start":
                    engine.live.narrator_msg = f"[{state.iterations_used}] {chunk.get('name', '')}"
                elif chunk.get("type") == "content_chunk":
                    chunk = {**chunk, "type": "content"}                   # V3 name for the CLI renderer
                elif chunk.get("type") == "final_answer" and not chunk.get("success") \
                        and str(chunk.get("answer", "")).startswith("Stopped after"):
                    chunk = {**chunk, "type": "max_iterations"}
                yield chunk
            return

        ctx = state.execution_context
        engine.sub_agent_budget = state.config.max_tokens
        if ctx is not None:                                                # resumed
            ctx.max_iterations = ctx.current_iteration + steps
            ctx.error, ctx.answered = "", False
            ctx.resume_count += 1
            _answer_open_tool_calls(ctx.working_history)
            ctx.working_history.append({"role": "user", "content": query})
        stream, state.execution_context = await engine.execute_stream(
            query=state.task, session_id=state.session_id, max_iterations=steps, ctx=ctx)
        ctx = state.execution_context
        async for chunk in stream(ctx):
            state.iterations_used = ctx.current_iteration
            state.iteration_limit = ctx.max_iterations           # `think` and tool loading extend it
            yield chunk
        if ctx.error:
            raise RuntimeError(ctx.error)

    async def _consume(self, state: SubAgentState, query: str) -> None:
        """Run the stream, pass its chunks on and take the end from them."""
        end = None                                   # (status, text, reason)
        async for chunk in self._stream(state, query):
            kind = chunk.get("type")
            if kind == "final_answer":
                ok = chunk.get("success", True)
                end = (SubAgentStatus.COMPLETED if ok else SubAgentStatus.FAILED, chunk.get("answer", ""),
                       None if ok else "the sub-agent itself reported that it could not finish (success=false)")
            elif kind == "max_iterations":
                end = (SubAgentStatus.MAX_ITERATIONS, chunk.get("answer", ""),
                       f"iteration limit reached after {state.iterations_used} iterations")
            elif kind in ("paused", "cancelled"):
                end = (SubAgentStatus.PAUSED, "", "stopped by the main agent")
            state.log.feed(chunk)
            self._chunk_queue.put_nowait(self._tag(chunk, state))
        state.status, state.result, state.error = end or (
            SubAgentStatus.PAUSED, "", "the engine ended without an answer")

    def _finish(self, state: SubAgentState) -> None:
        """Same end for every outcome: files, summary, end message; then free or keep the context."""
        state.completed_at = datetime.now()
        state.resumable = state.engine is not None and state.status != SubAgentStatus.COMPLETED
        vfs = self.parent_session.vfs
        if state.result is None or not state.result.strip():
            state.result = state.log.text if state.log else ""
        try:
            self._write_result_file(state, vfs)
            listing = vfs.ls(state.output_dir, recursive=True)
            state.files_written = [f["path"] for f in listing.get("contents", []) if f.get("type") == "file"]
            if state.log:
                state.log.show_page()
        except Exception as e:                       # the result itself must still reach the main agent
            logger.warning("Sub-agent %s: output folder not completed: %s", state.id, e)
        if state.log:
            state.log.flush()
        self._completed[state.id] = self._result(state)
        if not state.resumable:
            del self._sub_agents[state.id]
        self._forward_final(state)
        if not state.resumable:
            self._release_later(state)

    @staticmethod
    def _write_result_file(state: SubAgentState, vfs: Any) -> None:
        """result.md (or _result.md if the sub-agent wrote its own), error.log on errors."""
        text = (f"# Sub-Agent Result\n\n**Task:** {state.task}\n\n**Status:** {state.status.value}\n\n"
                f"**Result:**\n{state.result}\n")
        path = f"{state.output_dir}/result.md"
        existing = vfs.read(path)
        if existing.get("success") and existing.get("content", "").strip() \
                and not existing["content"].startswith("# Sub-Agent Result\n"):
            path = f"{state.output_dir}/_result.md"
        if path.endswith("/result.md") or not vfs.read(path).get("success"):
            vfs.write(path, text)
        if state.error and state.status in (SubAgentStatus.PAUSED, SubAgentStatus.FAILED):
            vfs.write(f"{state.output_dir}/error.log",
                      f"# Sub-Agent Error\n\n**Task:** {state.task}\n\n**Error:** {state.error}\n")

    async def _release(self, state: SubAgentState) -> None:
        """Give back session, tools and engine of a finished sub-agent."""
        agent, engine = self.parent_engine.agent, state.engine
        try:
            if state.runtime == "page" and engine is not None:
                from toolboxv2.mods.isaa.base.Agent.page.isaa import close_page_sub_engine
                await close_page_sub_engine(engine)
            elif engine is not None:
                await engine.wait_all_pending_finalizes()
            agent.tool_manager.drop_session(state.session_id)
            await agent.session_manager.close_session(state.session_id)
        except Exception as e:
            logger.warning("Sub-agent %s: release failed: %s", state.id, e)
        state.engine = state.execution_context = state._task = None

    @staticmethod
    def _tag(chunk: dict, state: SubAgentState) -> dict:
        """Chunk fuer den Parent-Stream markieren. `_sub_agent_meta` traegt die volle Aufgabe und den
        Rahmen (Budget, Zeitlimit, Start, Verbrauch) - fuer Oberflaechen; aeltere ignorieren es."""
        chunk["_sub_agent_id"] = state.id
        chunk["_sub_agent_task"] = state.task[:60]
        chunk["_sub_agent_meta"] = {
            "task": state.task, "status": state.status.value, "error": state.error or "",
            "iter": state.iterations_used, "max_iter": state.config.max_iterations,
            "tokens": state.tokens_used, "budget": state.config.max_tokens,
            "timeout": state.config.timeout_seconds,
            "started": state.started_at.timestamp() if state.started_at else None,
        }
        return chunk

    def _forward_final(self, state: SubAgentState) -> None:
        """Abschlussmeldung mit Endstatus und Fehler (auch bei Ausnahme/Abbruch)."""
        msg = {SubAgentStatus.COMPLETED: "Sub-Agent fertig",
               SubAgentStatus.MAX_ITERATIONS: "Sub-Agent: Iterationslimit erreicht",
               SubAgentStatus.PAUSED: f"Sub-Agent pausiert: {state.error}",
               SubAgentStatus.FAILED: f"Sub-Agent fehlgeschlagen: {state.error}"}[state.status]
        chunk = self._tag({"type": "status", "status_msg": msg}, state)
        chunk["_sub_agent_meta"]["final"] = True
        chunk["_sub_agent_meta"]["result"] = state.result or ""
        self._chunk_queue.put_nowait(chunk)

    def get_status(self, sub_id: str) -> dict | None:
        """Get status of a sub-agent"""
        state = self._sub_agents.get(sub_id)
        if state is not None:
            result = self._result(state)
            if state.log and state.status == SubAgentStatus.RUNNING:
                state.log.flush()
        elif sub_id in self._completed:
            result = self._completed[sub_id]
        else:
            return None
        info = {
            "id": sub_id,
            "status": result.status.value,
            "success": result.success,
            "task": result.task,
            "output_dir": result.output_dir,
            "files_written": result.files_written,
            "iterations_used": result.iterations_used,
            "tokens_used": result.tokens_used,
            "token_budget": result.token_budget,
            "duration_seconds": round(result.duration_seconds, 1),
            "context_path": result.context_path,
            "narrator_msg": "",
            "runtime": result.runtime,
            "resumable": result.resumable,
            "max_iterations": result.max_iterations,
            "completed_at": result.completed_at.isoformat() if result.completed_at else None,
        }
        if state is not None:
            info["started_at"] = state.started_at.isoformat() if state.started_at else None
            info["narrator_msg"] = getattr(getattr(state.engine, "live", None), "narrator_msg", "")
        if result.error:
            info["reason"] = result.error
        info["next"] = self._next_step(result)
        return info

    def get_all_status(self) -> dict:
        """Get status of all sub-agents"""
        running = {sid for sid, st in self._sub_agents.items()
                   if st.status in (SubAgentStatus.RUNNING, SubAgentStatus.PENDING)}
        return {
            "running": {sid: self.get_status(sid) for sid in running},
            "completed": {sid: self.get_status(sid) for sid in {**self._completed, **self._sub_agents}
                          if sid not in running},
        }

    # ------------------------------------------------------------------
    # What the main agent reads (one text for spawn, wait_for and resume)
    # ------------------------------------------------------------------
    @staticmethod
    def _next_step(r: SubAgentResult) -> str:
        if r.status == SubAgentStatus.RUNNING:
            return f"still working: wait_for('{r.id}') waits again, sub_agents_status('{r.id}') shows progress"
        if r.resumable:
            return (f"resume_sub_agent('{r.id}', additional_iterations=20, context='<hint>') continues "
                    f"with all previous steps intact")
        if r.success:
            return "done; for further work start a new one with spawn_sub_agent"
        return "start a new one with spawn_sub_agent"

    def describe(self, r: SubAgentResult) -> str:
        icon = {SubAgentStatus.COMPLETED: "✅", SubAgentStatus.RUNNING: "🏃", SubAgentStatus.PAUSED: "⏸️",
                SubAgentStatus.MAX_ITERATIONS: "⏱️"}.get(r.status, "❌")
        lines = [f"{icon} [{r.id}] status: {r.status.value}"
                 f" ({r.iterations_used} iterations, {r.tokens_used} tokens)"]
        if r.error:
            lines.append(f"  Reason: {r.error}")
        if r.result:
            text = r.result if len(r.result) <= _RESULT_CHARS else (
                f"{r.result[:_RESULT_CHARS]}\n  [... {len(r.result)} characters, full text in "
                f"{r.context_path}/summary.md]")
            lines.append(f"  {'Result' if r.success else 'So far'}: {text}")
        if r.output_dir:
            more = f" (+{len(r.files_written) - 10})" if len(r.files_written) > 10 else ""
            lines.append(f"  Output: {r.output_dir}  Files: {', '.join(r.files_written[:10]) or '-'}{more}")
        if r.context_path:
            lines.append(f"  Context (read-only, vfs_shell cat): {r.context_path}/summary.md = state and last steps, "
                         f"{r.context_path}/history.jsonl = every step")
        lines.append(f"  Next: {self._next_step(r)}")
        return "\n".join(lines)

    def format_results_for_auto_focus(self, results: dict[str, SubAgentResult]) -> str:
        """Sub-agent results as tool answer for the main agent"""
        return "\n\n".join(["SUB-AGENT ERGEBNISSE:", *(self.describe(r) for r in results.values())])


def _answer_open_tool_calls(history: list[dict], text: str = "[interrupted before this tool returned - check its effect "
                                                            "before repeating it]") -> None:
    """A run stopped inside a tool leaves calls without an answer, which providers reject."""
    for i in range(len(history) - 1, -1, -1):
        calls = history[i].get("tool_calls")
        if calls:
            answered = {m.get("tool_call_id") for m in history[i + 1:] if m.get("role") == "tool"}
            history[i + 1:i + 1] = [
                {"role": "tool", "tool_call_id": c["id"], "name": c["function"]["name"],
                 "content": text}
                for c in calls if c["id"] not in answered]
            return


# =============================================================================
# TOOL DEFINITIONS
# =============================================================================

SUB_AGENT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "spawn_sub_agent",
            "description": """Spawn a sub-agent to handle a focused task in parallel.

USE WHEN:
- Task can be split into independent parts
- You want to run multiple searches/analyses in parallel
- A sub-task needs focused attention without context pollution

SUB-AGENT LIMITATIONS:
- Can READ entire VFS
- Can ONLY WRITE to its output_dir (e.g., /global/sub/research_x/)
- CANNOT spawn further sub-agents (max depth = 1)
- Has fixed token budget
- Gets task in query, no access to current conversation

RESULT: the answer text, the files in the output_dir and a status:
- completed: done
- max_iterations, paused (LLM error after 3 attempts), failed: the reason and what was reached so far.
  Its context is kept: resume_sub_agent continues exactly there.
- running: only your waiting ended; wait_for waits again.

LOOK INSIDE WHEN NEEDED (also while it runs, read-only via vfs_shell cat):
- /.sub/<sub_agent_id>/summary.md: task, state, result, last steps
- /.sub/<sub_agent_id>/history.jsonl: every step with tool arguments and results

PROVIDE CLEAR TASKS: Sub-agents cannot ask clarifying questions!""",
            "parameters": {
                "type": "object",
                "properties": {
                    "task": {
                        "type": "string",
                        "description": "Clear, complete task description. Include ALL context needed."
                    },
                    "output_dir": {
                        "type": "string",
                        "description": "Directory for sub-agent output (e.g., 'research_topic1'). Will be created under /global/sub/"
                    },
                    "wait": {
                        "type": "boolean",
                        "description": "True = wait for completion. False = run async, use wait_for later.",
                        "default": True
                    },
                    "budget": {
                        "type": "integer",
                        "description": "Token budget for sub-agent (default: 64000)",
                        "default": 64000
                    },
                    "max_iterations": {
                        "type": "integer",
                        "description": "Max execution iterations for sub-agent (default: 120)",
                        "default": 120
                    }
                },
                "required": ["task", "output_dir"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "wait_for",
            "description": """Wait for one or more sub-agents to complete.

Use after spawning sub-agents with wait=False.
Returns results from all specified sub-agents.
The timeout only ends your waiting: unfinished sub-agents keep running, call wait_for again.
Results are automatically added to your context.""",
            "parameters": {
                "type": "object",
                "properties": {
                    "sub_agent_ids": {
                        "anyOf": [
                            {"type": "string"},
                            {"type": "array", "items": {"type": "string"}}
                        ],
                        "description": "Single sub-agent ID or list of IDs to wait for"
                    },
                    "timeout": {
                        "type": "integer",
                        "description": "Timeout in seconds (default: 300)",
                        "default": 300
                    }
                },
                "required": ["sub_agent_ids"]
            }
        }
    },
{
        "type": "function",
        "function": {
            "name": "sub_agents_status",
            "description": """Check the current status, token usage, and narrator progress of sub-agents.
Use this to monitor running sub-agents without blocking your execution; it names the folder with
summary.md and history.jsonl of the sub-agent and the next possible step. If no ID is provided, returns an overview of all.""",
            "parameters": {
                "type": "object",
                "properties": {
                    "sub_agent_id": {
                        "type": "string",
                        "description": "Optional: The specific ID of a sub-agent. Omit to get an overview of all active and completed sub-agents."
                    }
                }
            }
        }
    },
]


# =============================================================================
# VFS OF A SUB-AGENT
# =============================================================================

class _FileView(VFSFile):
    """File of the parent as one sub-agent sees it: shared content, own open/closed state and window."""

    __slots__ = ("_target", "_views", "_path")
    OWN = frozenset(("state", "view_start", "view_end", "mini_summary", "show_full"))

    def __init__(self, target: VFSFile, views: dict, path: str):
        put = object.__setattr__
        put(self, "_target", target)
        put(self, "_views", views)
        put(self, "_path", path)
        for name, value in (("state", "closed"), ("view_start", 0), ("view_end", -1),
                            ("mini_summary", ""), ("show_full", False)):
            put(self, name, value)

    def __getattr__(self, name):                    # fields left unset above: ask the shared file
        return getattr(object.__getattribute__(self, "_target"), name)

    def __setattr__(self, name, value):
        if name in self.OWN:
            object.__setattr__(self, name, value)
            self._views[self._path] = self          # only views with a state of their own are kept
        else:
            setattr(self._target, name, value)


class _LayeredIndex(PathIndexDict):
    """Index of the parent plus own entries for private paths; everything else is written to the parent's."""

    def __init__(self, base: PathIndexDict, private, views: dict | None = None):
        super().__init__()
        self.base, self.private, self.views = base, private, views

    def _see(self, key, value):
        if self.views is None or not isinstance(value, VFSFile):
            return value
        view = self.views.get(key)
        if view is None or view._target is not value:
            view = _FileView(value, self.views, key)
        return view

    def __contains__(self, key):
        return dict.__contains__(self, key) or (key in self.base and not self.private(key))

    def __getitem__(self, key):
        if dict.__contains__(self, key):
            return dict.__getitem__(self, key)
        if self.private(key):
            raise KeyError(key)
        return self._see(key, self.base[key])

    def get(self, key, default=None):
        try:
            return self[key]
        except KeyError:
            return default

    def __setitem__(self, key, value):
        if self.private(key):
            super().__setitem__(key, value)
        else:
            self.base[key] = value._target if isinstance(value, _FileView) else value

    def __delitem__(self, key):
        if dict.__contains__(self, key):
            super().__delitem__(key)
        elif self.private(key):
            raise KeyError(key)
        else:
            del self.base[key]
            if self.views is not None:
                self.views.pop(key, None)

    def pop(self, key, *default):
        if key not in self and default:
            return default[0]
        value = self[key]
        del self[key]
        return value

    def __iter__(self):
        yield from list(dict.keys(self))
        yield from [k for k in list(self.base) if not self.private(k)]

    def __len__(self):
        return sum(1 for _ in self)

    def __bool__(self):
        return bool(dict.__len__(self) or self.base)

    def keys(self):
        return list(self)

    def values(self):
        return [self[k] for k in self if k in self]

    def items(self):
        return [(k, self[k]) for k in self if k in self]

    def clear(self):
        """Own entries only; the rest belongs to the parent."""
        super().clear()

    def copy(self):
        return PathIndexDict(self.items())

    def children(self, path: str) -> list[str]:
        own = super().children(path)
        if self.private(path):
            return own
        return own + [k for k in self.base.children(path) if not self.private(k)]

    def sorted_children(self, path: str) -> list[str]:
        if self.private(path):
            return super().sorted_children(path)
        if path == "/" or path in self._kids():
            return sorted(self.children(path), key=self.basename)
        return self.base.sorted_children(path)

    def stamp(self, folder: str) -> int:
        return super().stamp(folder) if self.private(folder) else self.base.stamp(folder)

    def own_items(self, state: str | None = None) -> list:
        """What parent and sub-agent hold themselves, without the files that are only in a SharedMount."""
        found = list(dict.items(self))
        found += [(k, self._see(k, v)) for k, v in self.base.own_items() if not self.private(k)]
        return [(k, v) for k, v in found if state is None or v.state == state]

    def only_shared(self, folder: str):
        return None if self.private(folder) else self.base.only_shared(folder)

    def attach(self, shared, base) -> None:
        self.base.attach(shared, base)

    def detach(self) -> None:
        self.base.detach()


class SubAgentVFS(VirtualFileSystemV2):
    """The parent's VFS as one sub-agent sees it - a view, not a copy.

    Shared: files, folders, mounts. Own: open files, system files, change log, engine
    offloads (/.overflow, /.page) and folders the sub-agent mounts itself."""

    def __init__(self, parent: VirtualFileSystemV2, session_id: str):
        self._parent = getattr(parent, "_vfs", parent)
        self._views: dict[str, _FileView] = {}
        self._private_dirs: tuple[str, ...] = ("/.overflow", "/.page")
        self._private_prefixes = ("/.overflow/", "/.page/")
        super().__init__(session_id=session_id, agent_name=parent.agent_name,
                         max_window_lines=parent.max_window_lines, summarizer=parent._summarizer,
                         lsp_manager=parent._lsp_manager, private_global=self._parent.private_global)

    def _private(self, path: str) -> bool:
        return (path.startswith(self._private_prefixes) or path in self._private_dirs
                or path in ("/vfs_guide.md", "/active_rules.md"))

    def _init_root(self):
        p = self._parent
        self.files = _LayeredIndex(p.files, self._private, self._views)
        self.directories = _LayeredIndex(p.directories, self._private)
        # p.mounts is a plain dict: same lookups, no child index needed
        self.mounts = _LayeredIndex(p.mounts, self._private)
        self._shadow_index = _LayeredIndex(p._shadow_index, self._private)
        self._tree_cache = p._tree_cache                      # same folders, same text

    @property
    def _dirty(self) -> bool:                       # the parent may change files at any time: never cached
        return True

    @_dirty.setter
    def _dirty(self, value: bool) -> None:
        if value:
            self._parent._dirty = True

    def _open_files(self):
        own = [(p, f) for p, f in dict.items(self.files) if f.state == "open"]
        for p in list(self._views):
            f = self.files.get(p)
            if f is not None and f.state == "open":
                own.append((p, f))
        base = self._parent.files                             # hidden: what the parent has at private paths
        hidden = sum(p in base for p in ("/vfs_guide.md", "/active_rules.md"))
        folders = list(self._private_dirs)
        while folders:
            d = folders.pop()
            hidden += len(base.children(d))
            folders += self._parent.directories.children(d)
        return own, dict.__len__(self.files) + len(base) - hidden - len(own)

    def _special_paths(self) -> list[str]:
        return super()._special_paths() + [d + "/" for d in self._private_dirs]

    def _emit_delta(self, path, action, *args, **kwargs):
        delta = super()._emit_delta(path, action, *args, **kwargs)
        if delta is not None and not self._private(path):    # so that a revert in the parent covers its subs
            p = self._parent
            p._change_log.append(replace(delta, index=p._delta_counter, step_id=p._current_step_id))
            p._delta_counter += 1
            p._store_old_delta()
        return delta

    def mount(self, local_path: str, vfs_path: str = "/project", *args, **kwargs) -> dict:
        path = self._normalize_path(vfs_path)
        if self._path_exists(path) and not self._private(path):
            return {"success": False, "error": f"Path belongs to the main agent: {path}"}
        if not self._private(path):
            self._private_dirs += (path,)
            self._private_prefixes += (path + "/",)
        kwargs.setdefault("poll", not path.startswith("/.page"))         # only the engine itself writes there
        return super().mount(local_path, vfs_path, *args, **kwargs)


class RestrictedVFSWrapper:
    """
    Wraps VFS to restrict write operations to a specific directory.

    Used by sub-agents to enforce output isolation.
    """

    # method -> (what it does, positions of the paths it changes)
    _GUARDED = {
        "write": ("write to", (0,)), "create": ("create files in", (0,)), "append": ("write to", (0,)),
        "edit": ("edit files in", (0,)), "delete": ("delete files in", (0,)),
        "mkdir": ("create directories in", (0,)), "rmdir": ("remove directories in", (0,)),
        "mv": ("move files within", (0, 1)), "revert_file": ("revert files in", (0,)),
        "revert_dir": ("revert files in", (0,)),
    }
    _ARG_NAMES = {"mv": ("source", "destination"), "revert_dir": ("prefix",)}

    def __init__(self, vfs: Any, allowed_write_dir: str, extra_write_dirs: tuple = ()):
        """
        Args:
            vfs: Original VFS instance
            allowed_write_dir: Only directory where writes are allowed
            extra_write_dirs: weitere Schreib-Praefixe fuer Engine-Interna (Page-Store: /.page/<sid>)
        """
        self.__dict__.update(_vfs=vfs, _allowed_dir=allowed_write_dir.rstrip("/"),
                             _extra_dirs=tuple(d.rstrip("/") for d in extra_write_dirs))

    def _is_write_allowed(self, path: str) -> bool:
        """Check if write to path is allowed"""
        path = posixpath.normpath("/" + str(path).removeprefix("vfs:").lstrip("/"))

        # Allow writes only under allowed_dir (+ engine-internal extra dirs)
        return any(
            path.startswith(d + "/") or path == d
            for d in (self._allowed_dir, *self._extra_dirs)
        )

    def _refuse(self, what: str, path: Any) -> dict:
        return {"success": False,
                "error": f"Sub-agent can only {what} {self._allowed_dir}. Attempted: {path}"}

    def load_from_local(self, local_path: str, vfs_path: str | None = None, *args, **kwargs) -> dict:
        target = vfs_path or f"/{os.path.basename(local_path)}"
        if not self._is_write_allowed(target):
            return self._refuse("write to", target)
        return self._vfs.load_from_local(local_path, vfs_path, *args, **kwargs)

    def unmount(self, vfs_path: str, *args, **kwargs) -> dict:
        if not self._vfs._private(self._vfs._normalize_path(vfs_path)):
            return self._refuse("unmount its own mounts, not those of the main agent; writes go to", vfs_path)
        return self._vfs.unmount(vfs_path, *args, **kwargs)

    def _no_global_revert(self, *_args, **_kwargs) -> dict:
        return self._refuse("revert its own files: use mode 'file' or 'dir' with a path in", "whole change log")

    revert_all = revert_step = revert_delta = wipe = _no_global_revert

    # Pass through other methods; writing ones check their paths first
    def __getattr__(self, name: str):
        attr = getattr(self._vfs, name)
        if name not in self._GUARDED:
            return attr
        what, positions = self._GUARDED[name]
        names = self._ARG_NAMES.get(name, ("path",))

        def guarded(*args, **kwargs):
            for i in positions:
                path = args[i] if i < len(args) else kwargs.get(names[i], "")
                if not self._is_write_allowed(path):
                    return self._refuse(what, path)
            return attr(*args, **kwargs)
        return guarded

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(self._vfs, name, value)


# =============================================================================
# SKILL FOR SUB-AGENT USAGE
# =============================================================================

PARALLEL_SUBTASKS_SKILL = {
    "id": "parallel_subtasks",
    "name": "Parallel Sub-Task Execution",
    "triggers": [
        "parallel", "gleichzeitig", "recherchiere mehrere",
        "vergleiche", "sammle von verschiedenen", "und dann zusammen",
        "mehrere quellen", "verschiedene aspekte"
    ],
    "instruction": """Für parallelisierbare Aufgaben:
1. Identifiziere UNABHÄNGIGE Teilaufgaben (die nicht aufeinander warten)
2. Für jede Teilaufgabe:
   spawn_sub_agent(
     task="KLARE, VOLLSTÄNDIGE Beschreibung - Sub-Agent kann nicht nachfragen!",
     output_dir="aufgabe_name",
     wait=False
   )
3. Sammle alle sub_agent_ids
4. wait_for([alle_ids]) - wartet auf alle parallel
5. Lese Ergebnisse aus /global/sub/[name]/result.md
   Status max_iterations, paused oder failed: resume_sub_agent(id) setzt genau dort fort
   Arbeitsweg ansehen: /.sub/[id]/summary.md und /.sub/[id]/history.jsonl
6. Kombiniere/Vergleiche die Ergebnisse

WICHTIG:
- Sub-Agents können NUR in ihren output_dir schreiben
- Sub-Agents können NICHT zurückfragen - gib ALLE Infos mit
- Sub-Agents können KEINE weiteren Sub-Agents spawnen
- Bei Fehlern: Prüfe /global/sub/[name]/error.log""",
    "tools_used": ["think", "spawn_sub_agent", "wait_for", "vfs_read", "final_answer"],
    "tool_groups": ["vfs"],
    "source": "predefined"
}
