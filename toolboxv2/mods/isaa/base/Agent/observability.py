"""
ObservabilityLayer - Step-granular profiling, audit, and persistence for ISAA agents.

Provides:
- Per-step timing (LLM TTFT, tool duration, token throughput)
- VFS delta tracking per step
- Ring-buffer persistence of last N runs (configurable, default 3)
- AuditLogger integration (via app.audit_logger)
- Custom async callback for external streaming (SSE/WS/etc.)
- Step-granular ctx snapshots enabling resume from any persisted step

Storage layout:
    {obs_dir}/
        live_{run_id}.jsonl     # append-only during execution, one step per line
        live_{run_id}.ctx.json  # latest ctx snapshot (cold resume)
        run_{run_id}.json       # completed run (replaces live file)
        _index.json             # ring buffer: ordered list of run_ids

Every step is on disk as soon as it ends; RAM keeps only the last KEEP_STEPS of
them in full, so memory does not grow with the length of a run. On disk a step
names its prompt by reference: llm.new_messages holds the messages the previous
step did not have yet, llm.input_refs the numbers of all of them. Readers get
the full input_messages back through iter_steps()/expand_steps().

Author: Observability V1
"""

from __future__ import annotations

import asyncio
import contextvars
import json
import logging
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Awaitable, Callable, Iterable, Iterator, Optional

from toolboxv2 import get_logger

logger = get_logger()

# Type alias for the external streaming callback
OnStepCallback = Callable[[dict], Awaitable[None]]

# Active run_id for the current async context. Each run (parent or sub-agent)
# runs in its own asyncio context, so this var routes every record_* call to
# the correct slot WITHOUT changing any call-site signature. Sub-agent tasks
# inherit a copied context at creation, so setting this inside a sub-agent run
# never leaks into the parent — proven by the parallel no-crosstalk test.
_active_run_id: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "obs_active_run_id", default=None
)


@dataclass
class _RunSlot:
    """All per-run mutable state, isolated per run_id.

    One slot per concurrently-active run. The observer keeps a dict of these
    keyed by run_id; the active run is resolved via the _active_run_id
    ContextVar. This is what makes parallel sub-agents safe: each gets its
    own slot, and every record_* method routes through self._slot().
    """
    run: RunRecord | None = None
    step: StepRecord | None = None
    llm: LLMCallRecord | None = None
    tools: dict[str, ToolCallRecord] = field(default_factory=dict)
    live_file: str | None = None                      # reopened per step: no file handle per agent
    vfs: Any = None                                   # VFS of this run (step ids for its deltas)
    msg_ids: dict = field(default_factory=dict)       # messages of the previous prompt -> number on disk
    msg_next: int = 0


# Steps kept in full in RAM per active run (older ones are read from the live file)
KEEP_STEPS = 3

# VFS set up last in the current async context (see hook_vfs / begin_run)
_active_vfs: contextvars.ContextVar[Any] = contextvars.ContextVar("obs_active_vfs", default=None)


def _message_key(m: Any) -> Any:
    """Hashable identity of a chat message, cheap for the common role/content case."""
    if not isinstance(m, dict):
        return repr(m)
    content = m.get("content")
    rest = {k: v for k, v in m.items() if k not in ("role", "content", "tool_call_id")}
    return (m.get("role"), content if isinstance(content, str) else repr(content),
            m.get("tool_call_id"), repr(rest) if rest else "")


def expand_steps(steps: Iterable[dict]) -> Iterator[dict]:
    """Stored step dicts in file order -> steps with full llm.input_messages.
    Files written before input_refs existed pass through unchanged."""
    known: dict[int, Any] = {}
    for sd in steps:
        llm = sd.get("llm")
        if llm and "input_refs" in llm:
            refs = llm.pop("input_refs")
            known.update((int(k), m) for k, m in llm.pop("new_messages", []))
            known = {i: known[i] for i in refs if i in known}     # a step refers only to the step before it
            llm["input_messages"] = [known[i] for i in refs if i in known]
        yield sd


def iter_steps(live_path: str) -> Iterator[dict]:
    """Steps of a live_*.jsonl, one at a time; half-written lines are skipped."""
    def raw():
        with open(live_path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    sd = json.loads(line)
                except json.JSONDecodeError:
                    continue
                yield sd
    return expand_steps(raw())


# =============================================================================
# DATA MODEL
# =============================================================================


@dataclass(slots=True)
class ToolCallRecord:
    name: str = ""
    args_summary: str = ""          # first 200 chars
    t_start: float = 0.0
    t_end: float = 0.0
    duration_s: float = 0.0
    result_summary: str = ""        # first 200 chars
    status: str = "ok"              # ok | error
    error: str = ""


@dataclass(slots=True)
class LLMCallRecord:
    model: str = ""
    t_start: float = 0.0
    t_first_token: float = 0.0
    t_end: float = 0.0
    ttft_s: float = 0.0            # time to first token
    duration_s: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    tokens_per_sec: float = 0.0     # output tokens / duration
    # Content capture (viewer reads these via input_messages / output)
    input_messages: list | None = None   # messages sent to LLM
    output_text: str | None = None       # assistant response text


@dataclass
class StepRecord:
    """One iteration of the execution loop."""
    step_id: int = 0  # iteration number
    t_start: float = 0.0
    t_end: float = 0.0
    duration_s: float = 0.0

    llm: LLMCallRecord | None = None
    tool_calls: list[ToolCallRecord] = field(default_factory=list)

    # VFS changes detected this step
    vfs_deltas: list[dict] = field(default_factory=list)
    # e.g. {"path": "/project/x.py", "action": "write", "lines_added": 12, "lines_removed": 3}

    # Compression stats if triggered
    compression: dict | None = None  # {"kept": N, "summarized": N, "dropped": N}

    # ExecutionContext snapshot for resume (only every N steps)
    ctx_snapshot: dict | None = None

    # NEU: Marker für einen Resume-Punkt
    is_resume_point: bool = False

    def to_dict(self) -> dict:
        d = {
            "step_id": self.step_id,
            "t_start": self.t_start,
            "t_end": self.t_end,
            "duration_s": self.duration_s,
            "llm": asdict(self.llm) if self.llm else None,
            "tool_calls": [asdict(tc) for tc in self.tool_calls],
            "vfs_deltas": self.vfs_deltas,
            "compression": self.compression,
        }
        if self.is_resume_point:
            d["is_resume_point"] = True
        # ctx_snapshot only in live file, not in summary dicts
        return d

    @classmethod
    def from_dict(cls, sd: dict) -> StepRecord:
        return cls(
            step_id=sd.get("step_id", 0),
            t_start=sd.get("t_start", 0),
            t_end=sd.get("t_end", 0),
            duration_s=sd.get("duration_s", 0),
            llm=LLMCallRecord(**sd["llm"]) if sd.get("llm") else None,
            tool_calls=[ToolCallRecord(**tc) for tc in sd.get("tool_calls", [])],
            vfs_deltas=sd.get("vfs_deltas", []),
            compression=sd.get("compression"),
            is_resume_point=sd.get("is_resume_point", False),
        )


@dataclass
class RunRecord:
    """Complete record of one execute() invocation."""
    run_id: str = ""
    agent_name: str = ""
    query: str = ""
    session_id: str = ""
    t_start: float = 0.0
    t_end: float = 0.0
    duration_s: float = 0.0

    steps: list[StepRecord] = field(default_factory=list)

    # Aggregated metrics (computed on end_run)
    total_llm_time_s: float = 0.0
    total_tool_time_s: float = 0.0
    total_tokens_in: int = 0
    total_tokens_out: int = 0
    total_iterations: int = 0
    tool_call_count: int = 0
    avg_ttft_s: float = 0.0

    # Outcome
    success: bool = False
    final_answer_summary: str = ""  # first 500 chars

    # VFS summary: {path: {"actions": [...], "net_lines_delta": N}}
    files_modified: dict = field(default_factory=dict)

    persona: str = ""
    skills_matched: list[str] = field(default_factory=list)

    # Sub-agent lineage (captured live at begin_run, not at cleanup)
    parent_run_id: str = ""              # spawning parent's run_id ("" = top-level)
    sub_agent_runs: list[dict] = field(default_factory=list)
    # each: {"run_id": str, "task": str, "output_dir": str, "status": "running"|...}

    # Steps already counted by add_step (None = steps holds the whole run)
    _counted: int | None = field(default=None, repr=False)
    _ttft: list = field(default_factory=lambda: [0.0, 0], repr=False)     # [sum, count]

    def add_step(self, step: StepRecord):
        """Append a finished step, count it and forget all but the last KEEP_STEPS."""
        self._counted = (self._counted or 0) + 1
        self._count(step)
        self.steps.append(step)
        del self.steps[:-KEEP_STEPS]

    def _count(self, s: StepRecord):
        if s.llm:
            self.total_llm_time_s += s.llm.duration_s
            self.total_tokens_in += s.llm.tokens_in
            self.total_tokens_out += s.llm.tokens_out
            if s.llm.ttft_s > 0:
                self._ttft[0] += s.llm.ttft_s
                self._ttft[1] += 1
        for tc in s.tool_calls:
            self.total_tool_time_s += tc.duration_s
            self.tool_call_count += 1
        for vd in s.vfs_deltas:
            p = vd.get("path", "?")
            entry = self.files_modified.setdefault(p, {"actions": [], "net_lines_delta": 0})
            entry["actions"].append(vd.get("action", "?"))
            entry["net_lines_delta"] += vd.get("lines_added", 0) - vd.get("lines_removed", 0)

    def aggregate(self):
        """Compute aggregated metrics. Call once after all steps recorded."""
        if self._counted is None:
            for s in self.steps:
                self._count(s)
        self.total_iterations = len(self.steps) if self._counted is None else self._counted
        self.avg_ttft_s = round(self._ttft[0] / self._ttft[1], 4) if self._ttft[1] else 0.0
        self.duration_s = round(self.t_end - self.t_start, 3) if self.t_end else 0.0

    def to_dict(self) -> dict:
        return {**self.summary(), "steps": [s.to_dict() for s in self.steps]}

    def summary(self) -> dict:
        return {
            "run_id": self.run_id,
            "agent_name": self.agent_name,
            "query": self.query,
            "session_id": self.session_id,
            "t_start": self.t_start,
            "t_end": self.t_end,
            "duration_s": self.duration_s,
            "total_llm_time_s": round(self.total_llm_time_s, 3),
            "total_tool_time_s": round(self.total_tool_time_s, 3),
            "total_tokens_in": self.total_tokens_in,
            "total_tokens_out": self.total_tokens_out,
            "total_iterations": self.total_iterations,
            "tool_call_count": self.tool_call_count,
            "avg_ttft_s": self.avg_ttft_s,
            "success": self.success,
            "final_answer_summary": self.final_answer_summary,
            "files_modified": self.files_modified,
            "persona": self.persona,
            "skills_matched": self.skills_matched,
            "parent_run_id": self.parent_run_id,
            "sub_agent_runs": self.sub_agent_runs,
        }

    @classmethod
    def from_dict(cls, d: dict) -> RunRecord:
        r = cls(
            run_id=d.get("run_id", ""),
            agent_name=d.get("agent_name", ""),
            query=d.get("query", ""),
            session_id=d.get("session_id", ""),
            t_start=d.get("t_start", 0),
            t_end=d.get("t_end", 0),
            duration_s=d.get("duration_s", 0),
            total_llm_time_s=d.get("total_llm_time_s", 0),
            total_tool_time_s=d.get("total_tool_time_s", 0),
            total_tokens_in=d.get("total_tokens_in", 0),
            total_tokens_out=d.get("total_tokens_out", 0),
            total_iterations=d.get("total_iterations", 0),
            tool_call_count=d.get("tool_call_count", 0),
            avg_ttft_s=d.get("avg_ttft_s", 0),
            success=d.get("success", False),
            final_answer_summary=d.get("final_answer_summary", ""),
            files_modified=d.get("files_modified", {}),
            persona=d.get("persona", ""),
            skills_matched=d.get("skills_matched", []),
            parent_run_id=d.get("parent_run_id", ""),
            sub_agent_runs=d.get("sub_agent_runs", []),
        )
        # Steps without ctx_snapshot (those are only in live files)
        r.steps = [StepRecord.from_dict(sd) for sd in expand_steps(d.get("steps", []))]
        return r


# =============================================================================
# OBSERVABILITY LAYER
# =============================================================================


class ObservabilityLayer:
    """
    Instruments ExecutionEngine runs with step-granular profiling.

    Owned by FlowAgent. Instantiated once per agent lifetime.
    Engine calls begin_run/begin_step/record_*/end_step/end_run hooks.

    Args:
        agent_name:         Agent identifier (used for audit + file naming)
        obs_dir:            Directory for ring-buffer persistence
        max_runs:           How many completed runs to keep on disk (ring buffer)
        snapshot_interval:  Persist ExecutionContext every N steps (for resume)
        audit_logger:       app.audit_logger instance (or None to skip audit)
        on_step:            Async callback invoked after each step with step dict
    """

    def __init__(
        self,
        agent_name: str,
        obs_dir: str,
        max_runs: int = 3,
        snapshot_interval: int = 5,
        audit_logger: Any = None,
        on_step: OnStepCallback | None = None,
    ):
        self.agent_name = agent_name
        self.obs_dir = obs_dir
        self.max_runs = max_runs
        self.snapshot_interval = snapshot_interval
        self.audit_logger = audit_logger
        self.on_step = on_step

        # Ensure dir exists
        os.makedirs(obs_dir, exist_ok=True)

        # Per-run state, keyed by run_id. The active run is resolved via the
        # _active_run_id ContextVar (set in begin_run). This makes parallel
        # sub-agents safe: each run has its own _RunSlot.
        self._slots: dict[str, _RunSlot] = {}
        # Context-independent fallback anchor. When a run is driven from a
        # DIFFERENT asyncio task than the one that recorded it (e.g. the page
        # engine: begin_run runs in the emit callback task, while the FlowAgent's
        # record_llm_* fire inside a separate streaming task where the
        # _active_run_id ContextVar is NOT propagated), _slot() would resolve to
        # None and the records would be dropped. A sticky run id lets those
        # records still find their slot. Only used as a last-resort fallback.
        self._sticky_run_id: str | None = None
        self._begun = 0                   # runs begun, see _cleanup_stale_live_files

    def _live_path(self, run_id: str) -> str:
        return os.path.join(self.obs_dir, f"live_{run_id}.jsonl")

    def _ctx_path(self, run_id: str) -> str:
        return os.path.join(self.obs_dir, f"live_{run_id}.ctx.json")

    def _paused_path(self, run_id: str) -> str:
        """Last ctx of a run that ended paused or at its step limit."""
        return os.path.join(self.obs_dir, f"paused_{run_id}.ctx.json")

    def _run_path(self, run_id: str) -> str:
        return os.path.join(self.obs_dir, f"run_{run_id}.json")

    def active_run_dicts(self) -> list[dict]:
        """active_runs() as dicts with ALL steps (RAM only holds the last ones)."""
        out = []
        for run in self.active_runs():
            path = self._live_path(run.run_id)
            try:
                steps = list(iter_steps(path))
            except OSError:
                steps = [s.to_dict() for s in run.steps]
            for sd in steps:
                sd.pop("ctx_snapshot", None)
            out.append({**run.summary(), "steps": steps})
        return out

    def set_sticky_run(self, run_id: str | None):
        """Set/clear the context-independent fallback run (see _slot)."""
        self._sticky_run_id = run_id

    def _slot(self, run_id: str | None = None) -> _RunSlot | None:
        """Return the slot for the active run (or a given run_id).

        The ONE uniform line every record_* method starts with. Returns None
        when no run is active in this context, so callers guard with `if slot`.

        Resolution order: explicit run_id -> _active_run_id ContextVar ->
        _sticky_run_id fallback (for cross-task drivers like the page engine).
        """
        rid = run_id if run_id is not None else _active_run_id.get()
        if rid is None:
            rid = self._sticky_run_id
        if rid is None:
            return None
        return self._slots.get(rid)

    def active_runs(self) -> list[RunRecord]:
        """All currently-active runs (parent + any live sub-agents).

        Public accessor for external consumers (live obs server, UI). Never
        touch _slots / the old _current_run from outside — with parallel
        sub-agents there can be several active runs at once.
        """
        return [s.run for s in self._slots.values() if s.run is not None]

    def active_run(self, run_id: str | None = None) -> RunRecord | None:
        """The active run for a given run_id, or the context-active one.

        With no argument returns the run active in the current async context
        (the top-level run for the main thread). Returns None if none active.
        """
        slot = self._slot(run_id)
        return slot.run if slot else None

    def top_level_active_run(self) -> RunRecord | None:
        """The active run with no parent (the user-facing top-level run).

        live_obs_server / UI want 'the run the user started', not whichever
        sub-agent happens to be active in some task's context.
        """
        for s in self._slots.values():
            if s.run is not None and not s.run.parent_run_id:
                return s.run
        return None

    def needs_first_token(self) -> bool:
        """True if the active run has an in-flight LLM call without a TTFT yet.

        Lets external callers (the stream loop) decide whether to call
        record_llm_first_token() without touching internal slot state.
        """
        slot = self._slot()
        return bool(slot and slot.llm and slot.llm.t_first_token == 0)

    # =========================================================================
    # RUN LIFECYCLE
    # =========================================================================

    def begin_run(self, run_id: str, query: str, session_id: str = "",
                  persona: str = "", skills: list[str] | None = None,
                  is_resume: bool = False, parent_run_id: str = ""):

        slot = _RunSlot(vfs=_active_vfs.get())
        self._slots[run_id] = slot
        _active_run_id.set(run_id)
        live_path = self._live_path(run_id)

        resume_step = None
        earlier: list[StepRecord] = []
        if is_resume:
            # Bisherige Schritte nachzaehlen, um die Historie zu behalten
            from_file = not os.path.exists(live_path)
            resumable = self.get_resumable_run(run_id)
            if resumable and resumable[0]:
                slot.run, steps = resumable[0], resumable[0].steps
                slot.run.steps, slot.run._counted = [], 0
                slot.run.files_modified, slot.run._ttft = {}, [0.0, 0]
                slot.run.total_llm_time_s = slot.run.total_tool_time_s = 0.0
                slot.run.total_tokens_in = slot.run.total_tokens_out = slot.run.tool_call_count = 0
                if from_file:
                    earlier = steps               # Lauf war beendet: seine Schritte zurueck ins Live-Log
                for step in steps:
                    slot.run.add_step(step)

                # Marker-Step hinzufügen
                resume_step = StepRecord(
                    step_id=steps[-1].step_id if steps else 0,
                    is_resume_point=True,
                    t_start=time.time(),
                    t_end=time.time()
                )
                slot.run.add_step(resume_step)
            else:
                is_resume = False  # Fallback falls nicht gefunden

        if not is_resume:
            slot.run = RunRecord(
                run_id=run_id,
                agent_name=self.agent_name,
                query=query,
                session_id=session_id,
                t_start=time.time(),
                persona=persona,
                skills_matched=skills or [],
                parent_run_id=parent_run_id,
            )

        # Live lineage: register this run with its parent's slot RIGHT NOW,
        # so the parent (still running, waiting on its sub-agents) sees the
        # child immediately — not at cleanup. Status starts "running".
        if parent_run_id:
            parent_slot = self._slots.get(parent_run_id)
            if parent_slot and parent_slot.run:
                parent_slot.run.sub_agent_runs.append({
                    "run_id": run_id,
                    "task": query[:200],
                    "session_id": session_id,
                    "status": "running",
                })

        # Open live JSONL file ("a" = append-only, crash-safe log)
        try:
            with open(live_path, "a", encoding="utf-8") as f:
                if resume_step and f.tell():
                    f.write("\n")                # letzte Zeile kann bei einem Absturz halb geschrieben sein
            slot.live_file = live_path
            for step in earlier:
                self._write_live_step(step, sync=False)
            # Wenn es ein Resume war, den Marker-Step direkt ins live File pushen
            if resume_step:
                self._write_live_step(resume_step)
        except OSError as e:
            logger.warning(f"[Obs] Cannot open live file: {e}")
            slot.live_file = None

        self._audit("RUN_RESUME" if is_resume else "RUN_START", run_id, details={
            "query": query, "session_id": session_id, "persona": persona,
            "parent_run_id": parent_run_id,
        })

        # Cap stale live files to max_runs
        self._cleanup_stale_live_files(exclude_run_id=run_id)

    def _cleanup_stale_live_files(self, exclude_run_id: str = ""):
        """Remove oldest live files of dead runs if their count exceeds max_runs.

        Only a crashed or killed process leaves live files behind, so looking at the
        first and then every 100th run is enough. Runs of this layer that are still
        active, and files another process touched within the last hour, stay."""
        self._begun += 1
        if self._begun % 100 != 1 or not os.path.exists(self.obs_dir):
            return

        live_files = []
        for fname in os.listdir(self.obs_dir):
            if not fname.startswith("live_") or not fname.endswith(".jsonl"):
                continue
            rid = fname[len("live_"):-len(".jsonl")]
            if rid == exclude_run_id or rid in self._slots:
                continue
            # Skip if already completed (has a run_*.json)
            if os.path.exists(self._run_path(rid)):
                self._remove_live(rid)
                continue
            try:
                live_files.append((os.path.getmtime(self._live_path(rid)), rid))
            except OSError:
                continue

        live_files.sort()
        for mtime, rid in live_files[: max(0, len(live_files) - self.max_runs + 1)]:
            if time.time() - mtime > 3600:
                self._remove_live(rid)

    def _remove_live(self, run_id: str):
        for path in (self._live_path(run_id), self._ctx_path(run_id)):
            self._remove_file(path)

    def forget_paused(self, run_id: str):
        """The paused run must not be resumed any more."""
        self._remove_file(self._paused_path(run_id))

    @staticmethod
    def _remove_file(path: str):
        try:
            os.remove(path)
        except FileNotFoundError:
            pass
        except OSError as e:
            logger.warning(f"[Obs] file not removable: {e}")

    def end_run(self, success: bool, final_answer: str = "", resume_ctx: dict | None = None):
        """`resume_ctx`: checkpoint of a run that is paused or at its step limit, kept for get_resumable_run."""
        slot = self._slot()
        if slot is None or slot.run is None:
            return
        run = slot.run

        if slot.step is not None:
            self.end_step()

        run.t_end = time.time()
        run.success = success
        run.final_answer_summary = final_answer
        run.aggregate()

        # Live lineage: flip our entry in the parent's slot to the final status,
        # so the parent sees the child finished without re-reading from disk.
        if run.parent_run_id:
            parent_slot = self._slots.get(run.parent_run_id)
            if parent_slot and parent_slot.run:
                for entry in parent_slot.run.sub_agent_runs:
                    if entry.get("run_id") == run.run_id:
                        entry["status"] = "completed" if success else "failed"
                        break

        slot.live_file = None

        # Persist completed run
        self._persist_run(run)
        # Remove live file (data is now in run file)
        if resume_ctx is not None:
            path = self._paused_path(run.run_id)
            try:
                with open(path + ".tmp", "w", encoding="utf-8") as f:
                    json.dump(resume_ctx, f, ensure_ascii=False, default=str)
                os.replace(path + ".tmp", path)
            except OSError as e:
                logger.warning(f"[Obs] paused run {run.run_id} not stored: {e}")
        else:
            self.forget_paused(run.run_id)
        self._remove_live(run.run_id)

        # Rotate ring buffer
        self._rotate_runs()

        self._audit("RUN_END", run.run_id, details={
            "success": success,
            "duration_s": run.duration_s,
            "iterations": run.total_iterations,
            "tokens_in": run.total_tokens_in,
            "tokens_out": run.total_tokens_out,
            "tool_calls": run.tool_call_count,
            "avg_ttft_s": run.avg_ttft_s,
        })

        # Drop this run's slot and restore the context pointer. For a sub-agent
        # awaited synchronously (wait=True) in the parent's own context, restore
        # the PARENT's run_id — not None — so the parent keeps recording after
        # the sub finishes. For a top-level run, parent_run_id is "" → None.
        self._slots.pop(run.run_id, None)
        if _active_run_id.get() == run.run_id:
            _active_run_id.set(run.parent_run_id or None)

    # =========================================================================
    # STEP LIFECYCLE
    # =========================================================================

    def begin_step(self, iteration: int):
        slot = self._slot()
        if slot is None:
            return
        slot.step = StepRecord(step_id=iteration, t_start=time.time())
        vfs = slot.vfs if slot.vfs is not None else getattr(self, "_hooked_vfs", None)
        if vfs is not None:
            vfs._current_step_id = iteration

    def end_step(self, ctx_checkpoint: dict | None = None):
        """Finalize step, persist to live file, fire callback."""
        slot = self._slot()
        if slot is None:
            return
        step = slot.step
        if step is None:
            return
        run = slot.run

        step.t_end = time.time()
        step.duration_s = round(step.t_end - step.t_start, 4)

        # P6-Fix: nachgetroffene Compression-Events an diesen Step haengen
        self._flush_pending_compression(step)

        # Attach ctx snapshot at configured interval or if explicitly provided
        if ctx_checkpoint is not None:
            step.ctx_snapshot = ctx_checkpoint
        elif run and (step.step_id % self.snapshot_interval == 0):
            pass  # caller must provide; we don't fabricate one

        # Persist step to live JSONL
        self._write_live_step(step)
        step.ctx_snapshot = None          # on disk

        if run and slot.live_file is None:  # no file: RAM is the only place left
            run.steps.append(step)
        elif run:
            run.add_step(step)

        # Async callback
        if self.on_step and run:
            step_dict = step.to_dict()
            step_dict["run_id"] = run.run_id
            step_dict["agent_name"] = run.agent_name
            try:
                loop = asyncio.get_running_loop()
                loop.create_task(self._safe_callback(step_dict))
            except RuntimeError:
                pass  # no event loop

        slot.step = None

    def discard_step(self):
        """Drop the currently open step WITHOUT appending it to the run.

        Used when a step was pre-opened to catch an upcoming LLM record but no
        record arrived (e.g. a trailing pre-opened step at run end). Unlike
        ``end_step`` this does NOT append to ``run.steps``, so it never inflates
        ``total_iterations``. Safe no-op when no step is open.
        """
        slot = self._slot()
        if slot is None or slot.step is None:
            return
        slot.step = None

    # =========================================================================
    # LLM RECORDING
    # =========================================================================

    # P5b-Fix (18.11.2026): run_*.json wuchs auf 216MB, weil jede Step-
    # History (incl. voller tool/tool-Results) verbatim serialisiert wurde.
    _MSG_CAP = 3000  # chars pro content in gespeicherten input_messages

    @staticmethod
    def _cap_messages(messages: list | None) -> list | None:
        """Kuerzt contents in gespeicherten input_messages.
        assistant bleibt EXAKT (Strategie A liest tool_calls verbatim).
        Referenz auf Volltext bleibt via ChatSession/Archive gegeben."""
        if not isinstance(messages, list):
            return messages
        cap = ObservabilityLayer._MSG_CAP
        out = []
        for m in messages:
            if not isinstance(m, dict):
                out.append(m)
                continue
            if m.get("role") == "assistant" or "tool_calls" in m:
                out.append(m)
                continue
            c = m.get("content")
            if not isinstance(c, str) or len(c) <= cap:
                out.append(m)
                continue
            m2 = dict(m)
            m2["content"] = (
                c[:cap]
                + f"... [capped, {len(c)} chars gesamt; Volltext via "
                  "ChatSession/Archive] ..."
            )
            out.append(m2)
        return out

    def record_llm_start(self, model: str = "", messages: list | None = None):
        slot = self._slot()
        if slot is None:
            return
        slot.llm = LLMCallRecord(
            model=model, t_start=time.time(),
            input_messages=self._cap_messages(messages),
        )

    def record_llm_first_token(self):
        slot = self._slot()
        if slot and slot.llm and slot.llm.t_first_token == 0:
            slot.llm.t_first_token = time.time()
            slot.llm.ttft_s = round(
                slot.llm.t_first_token - slot.llm.t_start, 4
            )

    def record_llm_end(self, tokens_in: int = 0, tokens_out: int = 0,
                        model: str = "", output_text: str | None = None):
        slot = self._slot()
        if slot is None:
            return
        llm = slot.llm
        if llm is None:
            return
        llm.t_end = time.time()
        llm.duration_s = round(llm.t_end - llm.t_start, 4)
        llm.tokens_in = tokens_in
        llm.tokens_out = tokens_out
        if model:
            llm.model = model
        if output_text is not None:
            llm.output_text = output_text
        if llm.duration_s > 0 and tokens_out > 0:
            llm.tokens_per_sec = round(tokens_out / llm.duration_s, 2)
        if slot.step:
            slot.step.llm = llm
        slot.llm = None

    # =========================================================================
    # TOOL RECORDING
    # =========================================================================

    def record_tool_start(self, name: str, args_summary: str = "", call_id: str = ""):
        slot = self._slot()
        if slot is None:
            return ""
        key = call_id or f"{name}_{time.time()}"
        slot.tools[key] = ToolCallRecord(
            name=name,
            args_summary=args_summary,
            t_start=time.time(),
        )
        return key

    def record_tool_end(self, name: str, result_summary: str = "",
                        status: str = "ok", error: str = "", call_id: str = ""):
        slot = self._slot()
        if slot is None:
            return
        tool = slot.tools.pop(call_id, None) if call_id else None

        # Fallback: suche nach name (für alte Call-Sites ohne call_id)
        if tool is None:
            for k, t in list(slot.tools.items()):
                if t.name == name:
                    tool = slot.tools.pop(k)
                    break

        if tool is None:
            tool = ToolCallRecord(name=name, t_start=time.time())

        tool.t_end = time.time()
        tool.duration_s = round(tool.t_end - tool.t_start, 4)
        tool.result_summary = result_summary
        tool.status = status
        tool.error = error if error else ""

        if slot.step:
            slot.step.tool_calls.append(tool)

        self._audit("TOOL_CALL", name, details={
            "duration_s": tool.duration_s, "status": status,
            "run_id": slot.run.run_id if slot.run else "",
        })

    # =========================================================================
    # VFS + COMPRESSION RECORDING
    # =========================================================================

    def record_vfs_delta(self, path: str, action: str,
                         lines_added: int = 0, lines_removed: int = 0,
                         delta_dict: dict | None = None):
        """Record a VFS delta for the current step.

        If delta_dict is provided (from VFS on_change callback), it is stored
        verbatim — including before_content/after_content for revert support.
        Otherwise falls back to the legacy metadata-only format.
        """
        slot = self._slot()
        if slot is None or slot.step is None:
            return
        if delta_dict is not None:
            slot.step.vfs_deltas.append(delta_dict)
        else:
            slot.step.vfs_deltas.append({
                "path": path, "action": action,
                "lines_added": lines_added, "lines_removed": lines_removed,
            })

    def record_compression(self, stats: dict):
        slot = self._slot()
        if slot and slot.step:
            slot.step.compression = stats
        elif slot:
            # P6-Fix (19.11.2026): Compact kann vor/nach end_step feuern
            # (_loop_preamble-Timing) — Event cachen statt still verwerfen.
            pending = getattr(slot, "pending_compression", None)
            if pending is None:
                pending = slot.pending_compression = []
            pending.append(stats)

    def _flush_pending_compression(self, step) -> None:
        slot = self._slot()
        if slot is None or step is None:
            return
        pending = getattr(slot, "pending_compression", None)
        if pending:
            step.compression = pending[-1]
            slot.pending_compression = []

    def hook_vfs(self, vfs: "VirtualFileSystemV2") -> None:
        """Wire VFS on_change → obs delta recording.

        Also sets vfs._current_step_id on each begin_step so deltas
        carry the correct step association.
        """
        self._hooked_vfs = vfs
        _active_vfs.set(vfs)

        def _on_vfs_change(delta):
            # delta is a VFSDelta instance from vfs_v2
            self.record_vfs_delta(
                path=delta.path,
                action=delta.action,
                lines_added=len((delta.after_content or "").splitlines()),
                lines_removed=len((delta.before_content or "").splitlines()),
                delta_dict=delta.to_dict(),
            )

        vfs.on_change = _on_vfs_change

    def unhook_vfs(self) -> None:
        """Remove VFS hook."""
        vfs = getattr(self, "_hooked_vfs", None)
        if vfs is not None:
            vfs.on_change = None
            self._hooked_vfs = None
    # =========================================================================
    # PERSISTENCE
    # =========================================================================

    def _persist_run(self, run: RunRecord):
        """Write completed run as JSON: summary from RAM, steps copied line by line from the live file."""
        path, live_path = self._run_path(run.run_id), self._live_path(run.run_id)
        head = json.dumps(run.summary(), ensure_ascii=False, indent=1, default=str)
        try:
            with open(path + ".tmp", "w", encoding="utf-8") as f:
                f.write(head[: head.rindex("}")].rstrip() + ',\n "steps": [')
                sep = "\n"
                if run._counted is None:
                    lines = (json.dumps(s.to_dict(), ensure_ascii=False, default=str) for s in run.steps)
                else:
                    lines = self._stored_lines(live_path)
                for line in lines:
                    f.write(sep + line)
                    sep = ",\n"
                f.write("\n ]\n}")
            os.replace(path + ".tmp", path)
        except OSError as e:
            logger.warning(f"[Obs] run persist failed: {e}")
            return

        # Update index
        index = self._load_index()
        if run.run_id not in index:
            index.append(run.run_id)
        self._save_index(index)

    @staticmethod
    def _stored_lines(live_path: str) -> Iterator[str]:
        """Complete step lines of a live file, without ctx snapshots of older versions."""
        with open(live_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\n")
                if not line.endswith("}") or '"ctx_snapshot":' in line:
                    try:
                        sd = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    sd.pop("ctx_snapshot", None)
                    line = json.dumps(sd, ensure_ascii=False, separators=(",", ":"))
                yield line

    def _rotate_runs(self):
        """Keep only max_runs newest completed runs."""
        index = self._load_index()
        while len(index) > self.max_runs:
            old_id = index.pop(0)
            old_path = os.path.join(self.obs_dir, f"run_{old_id}.json")
            try:
                os.remove(old_path)
            except OSError:
                pass
            self.forget_paused(old_id)
        self._save_index(index)

    def _load_index(self) -> list[str]:
        path = os.path.join(self.obs_dir, "_index.json")
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data.get("runs", [])
        except (OSError, json.JSONDecodeError):
            return []

    def _save_index(self, runs: list[str]):
        path = os.path.join(self.obs_dir, "_index.json")
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"runs": runs, "max_runs": self.max_runs}, f)
        except OSError as e:
            logger.warning(f"[Obs] index save failed: {e}")

    # =========================================================================
    # RESUME SUPPORT
    # =========================================================================

    def get_resumable_run(self, run_id: str) -> tuple[RunRecord, dict | None] | None:
        """
        Load a run and its last ctx_snapshot for resume.

        Checks live file first (incomplete run), then completed run file.

        Returns:
            (RunRecord, ctx_snapshot_dict) or None
        """
        # 1. Try live file (run was interrupted)
        live_path = self._live_path(run_id)
        if os.path.exists(live_path):
            return self._load_from_live(run_id, live_path)

        # 2. Try completed run file
        run_path = os.path.join(self.obs_dir, f"run_{run_id}.json")
        if os.path.exists(run_path):
            try:
                with open(run_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                record = RunRecord.from_dict(data)
                # Only paused runs have one: steps don't store them
                return record, self._read_ctx(self._paused_path(run_id))
            except (OSError, json.JSONDecodeError) as e:
                logger.warning(f"[Obs] load run failed: {e}")
                return None

        return None

    def _load_from_live(self, run_id: str, live_path: str
                        ) -> tuple[RunRecord, dict | None] | None:
        """Reconstruct RunRecord from live JSONL + find last ctx_snapshot."""
        record = RunRecord(run_id=run_id, agent_name=self.agent_name)
        last_snapshot: dict | None = None
        try:
            for sd in iter_steps(live_path):
                last_snapshot = sd.get("ctx_snapshot") or last_snapshot      # files of older versions
                record.steps.append(StepRecord.from_dict(sd))
        except OSError as e:
            logger.warning(f"[Obs] live read failed: {e}")
            return None
        return record, self._read_ctx(self._ctx_path(run_id)) or last_snapshot

    @staticmethod
    def _read_ctx(path: str) -> dict | None:
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except FileNotFoundError:
            return None
        except (OSError, json.JSONDecodeError) as e:
            logger.warning(f"[Obs] ctx snapshot unreadable: {e}")
            return None

    # =========================================================================
    # INTERRUPTED RUN DISCOVERY (for cold resume)
    # =========================================================================

    def get_interrupted_runs(self) -> list[dict]:
        """
        Find runs that can go on: interrupted ones (live_*.jsonl but no run_*.json) and
        those that ended paused or at their step limit (paused_*.ctx.json).

        Returns:
            List of {run_id, step_count, last_step_id, has_snapshot, live_file}
        """
        results = []
        if not os.path.exists(self.obs_dir):
            return results

        for fname in os.listdir(self.obs_dir):
            if not fname.startswith("live_") or not fname.endswith(".jsonl"):
                continue
            run_id = fname.replace("live_", "").replace(".jsonl", "")

            # Skip if already completed
            if os.path.exists(os.path.join(self.obs_dir, f"run_{run_id}.json")):
                continue

            live_path = os.path.join(self.obs_dir, fname)
            step_count = 0
            last_step_id = 0
            has_snapshot = os.path.exists(self._ctx_path(run_id))

            try:
                with open(live_path, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            sd = json.loads(line)
                            step_count += 1
                            last_step_id = sd.get("step_id", last_step_id)
                            if sd.get("ctx_snapshot"):
                                has_snapshot = True
                        except json.JSONDecodeError:
                            continue
            except OSError:
                continue

            if step_count > 0:
                results.append({
                    "run_id": run_id,
                    "step_count": step_count,
                    "last_step_id": last_step_id,
                    "has_snapshot": has_snapshot,
                    "live_file": live_path,
                })

        for fname in os.listdir(self.obs_dir):
            if not fname.startswith("paused_") or not fname.endswith(".ctx.json"):
                continue
            run_id = fname[len("paused_"):-len(".ctx.json")]
            if os.path.exists(self._live_path(run_id)):        # goes on right now, or was cut off: listed above
                continue
            ctx = self._read_ctx(self._paused_path(run_id))
            if ctx:
                step = ctx.get("current_iteration", 0)
                results.append({"run_id": run_id, "step_count": step, "last_step_id": step,
                                "has_snapshot": True, "live_file": ""})
        return results

    # =========================================================================
    # QUERY API
    # =========================================================================

    def list_runs(self) -> list[dict]:
        """List all persisted runs (summary only, no steps)."""
        index = self._load_index()
        summaries = []
        for run_id in reversed(index):  # newest first
            path = os.path.join(self.obs_dir, f"run_{run_id}.json")
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                # Return summary without steps
                data.pop("steps", None)
                summaries.append(data)
            except (OSError, json.JSONDecodeError):
                summaries.append({"run_id": run_id, "error": "unreadable"})
        return summaries

    @staticmethod
    def _read_without_prompts(f) -> dict | None:
        """Run file (see _persist_run) step by step, dropping the prompts. None: another layout."""
        head = []
        for line in f:
            if line.strip() == '"steps": [':
                break
            head.append(line)
        try:
            data = json.loads("".join(head).rstrip().rstrip(",") + "}")
            data["steps"] = []
            for line in f:
                if line.strip() == "]":
                    return data
                step = json.loads(line.strip().rstrip(","))
                for key in ("input_refs", "new_messages", "input_messages"):
                    (step.get("llm") or {}).pop(key, None)
                data["steps"].append(step)
        except json.JSONDecodeError:
            pass
        return None

    def get_run(self, run_id: str, prompts: bool = True) -> RunRecord | None:
        """Load a completed run by ID. prompts=False leaves llm.input_messages empty: a long run
        then takes a few MB instead of hundreds."""
        path = os.path.join(self.obs_dir, f"run_{run_id}.json")
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = None if prompts else self._read_without_prompts(f)
                if data is None:
                    f.seek(0)
                    data = json.load(f)
                return RunRecord.from_dict(data)
        except (OSError, json.JSONDecodeError):
            return None

    # =========================================================================
    # REVERT API (delegates to VFS)
    # =========================================================================

    def get_run_deltas(self, run_id: str) -> list[dict]:
        """Load all VFS deltas from a persisted run. Returns flat list."""
        run = self.get_run(run_id, prompts=False)
        if run is None:
            # Try live file
            result = self.get_resumable_run(run_id)
            if result is None:
                return []
            run, _ = result
        deltas = []
        for step in run.steps:
            for vd in step.vfs_deltas:
                # Ensure step_id is set
                if "step_id" not in vd or vd["step_id"] == 0:
                    vd["step_id"] = step.step_id
                deltas.append(vd)
        return deltas

    def load_deltas_into_vfs(self, run_id: str, vfs: "VirtualFileSystemV2") -> int:
        """Load deltas from a persisted run into VFS change_log for revert.
        Returns number of deltas injected."""
        deltas = self.get_run_deltas(run_id)
        if not deltas:
            return 0
        return vfs.inject_deltas(deltas)

    def revert_from_run(
        self,
        run_id: str,
        vfs: "VirtualFileSystemV2",
        mode: str = "all",
        path: str | None = None,
        step_id: int | None = None,
        delta_index: int | None = None,
    ) -> dict:
        """Load deltas from a persisted run and revert via VFS.

        Args:
            run_id: Run to load deltas from
            vfs: VFS instance to revert on
            mode: 'all' | 'step' | 'file' | 'dir' | 'delta'
            path: Required for mode='file'/'dir'
            step_id: Required for mode='step', optional filter for file/dir/all
            delta_index: Required for mode='delta'

        Returns:
            Result dict from VFS revert methods
        """
        # Inject deltas if not already present
        existing_indices = {d.index for d in vfs._change_log}
        run_deltas = self.get_run_deltas(run_id)
        new_deltas = [d for d in run_deltas if d.get("index", -1) not in existing_indices]
        if new_deltas:
            vfs.inject_deltas(new_deltas)

        if mode == "delta":
            if delta_index is None:
                return {"success": False, "error": "delta_index required for mode='delta'"}
            return vfs.revert_delta(delta_index)
        elif mode == "step":
            if step_id is None:
                return {"success": False, "error": "step_id required for mode='step'"}
            return vfs.revert_step(step_id)
        elif mode == "file":
            if path is None:
                return {"success": False, "error": "path required for mode='file'"}
            return vfs.revert_file(path, to_step=step_id)
        elif mode == "dir":
            if path is None:
                return {"success": False, "error": "path required for mode='dir'"}
            return vfs.revert_dir(path, to_step=step_id)
        elif mode == "all":
            return vfs.revert_all(to_step=step_id)
        return {"success": False, "error": f"Unknown mode: {mode}"}

    # =========================================================================
    # AUDIT INTEGRATION
    # =========================================================================

    def _audit(self, action: str, resource: str, details: dict | None = None):
        """Send structured event to AuditLogger if available."""
        if self.audit_logger is None:
            return
        try:
            self.audit_logger.log_action(
                user_id=self.agent_name,
                action=action,
                resource=resource,
                status="SUCCESS",
                details=details or {},
            )
        except Exception as e:
            logger.debug(f"[Obs] audit log failed: {e}")

    # =========================================================================
    # CALLBACK
    # =========================================================================

    async def _safe_callback(self, step_dict: dict):
        """Invoke on_step callback with error swallowing."""
        try:
            await self.on_step(step_dict)
        except Exception as e:
            logger.debug(f"[Obs] on_step callback error: {e}")

    # =========================================================================
    # LIVE FILE I/O
    # =========================================================================

    def _write_live_step(self, step: StepRecord, sync: bool = True):
        """Append step to live JSONL; the ctx snapshot goes to its own file (only the last one counts)."""
        slot = self._slot()
        if slot is None or slot.live_file is None:
            return
        try:
            llm, step.llm = step.llm, None
            try:
                d = step.to_dict()
            finally:
                step.llm = llm
            if llm is not None:
                d["llm"] = {k: getattr(llm, k) for k in LLMCallRecord.__slots__ if k != "input_messages"}
                if isinstance(llm.input_messages, list):
                    d["llm"].update(self._reference_messages(slot, llm.input_messages))
                else:
                    d["llm"]["input_messages"] = llm.input_messages
            line = json.dumps(d, ensure_ascii=False, separators=(",", ":"), default=str) + "\n"
            with open(slot.live_file, "a", encoding="utf-8") as f:
                f.write(line)
                f.flush()
                if sync:
                    os.fsync(f.fileno())
            if step.ctx_snapshot:
                path = self._ctx_path(slot.run.run_id)
                with open(path + ".tmp", "w", encoding="utf-8") as f:
                    # dumps: the C encoder, json.dump(f) would take the slow Python one
                    f.write(json.dumps(step.ctx_snapshot, ensure_ascii=False, separators=(",", ":"), default=str))
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(path + ".tmp", path)
        except (OSError, ValueError) as e:
            logger.warning(f"[Obs] live write failed: {e}")
        except MemoryError:
            logger.warning("[Obs] live write skipped: MemoryError on json.dumps")

    @staticmethod
    def _reference_messages(slot: _RunSlot, messages: list) -> dict:
        """Prompt as numbers; messages the previous step already had are not written again."""
        ids, refs, new = {}, [], []
        for m in messages:
            key = _message_key(m)
            i = ids.get(key, slot.msg_ids.get(key))
            if i is None:
                i, slot.msg_next = slot.msg_next, slot.msg_next + 1
                new.append((i, m))
            ids[key] = i
            refs.append(i)
        slot.msg_ids = ids
        return {"input_refs": refs, "new_messages": new}

    def export_mock_messages(self, run_id: str | None = None) -> list[dict]:
        """
        Exportiert die LLM-Antworten eines Runs (live oder aus Datei) als Liste
        von Mock-Nachrichten, kompatibel mit einem MockRouter.

        Wenn run_id None ist, wird der aktuell aktive Run oder der letzte
        abgeschlossene Run verwendet.
        """
        run = None

        # 1. Run ermitteln (Live Agent, Letzter Run oder spezifizierter Run)
        if run_id is None:
            _slot = self._slot()
            if _slot and _slot.run:
                run_id = _slot.run.run_id       # RAM haelt nur die letzten Schritte
            else:
                index = self._load_index()
                if index:
                    run_id = index[-1]
                else:
                    interrupted = self.get_interrupted_runs()
                    if interrupted:
                        run_id = interrupted[-1]["run_id"]

        if run is None and run_id:
            res = self.get_resumable_run(run_id)
            if res:
                run, _ = res

        if not run:
            raise ValueError(f"Kein Run gefunden für Mock-Export (run_id={run_id}).")

        mock_messages = []

        # 2. Nachrichten Schritt für Schritt rekonstruieren
        for i, step in enumerate(run.steps):
            entry = {}

            # Strategie A: Exakte Assistant-Nachricht aus der History des nächsten Schritts holen
            # (Vorteil: Enthält die exakten, unverkürzten JSON-Argumente der Tool-Calls)
            exact_msg = None
            if i + 1 < len(run.steps):
                next_step = run.steps[i + 1]
                if next_step.llm and next_step.llm.input_messages:
                    # Wir suchen die letzte Assistant-Nachricht in der History des nächsten Schritts
                    assistant_msgs = [m for m in next_step.llm.input_messages if m.get("role") == "assistant"]
                    if assistant_msgs:
                        exact_msg = assistant_msgs[-1]

            if exact_msg:
                entry["content"] = exact_msg.get("content") or ""
                if "tool_calls" in exact_msg and exact_msg["tool_calls"]:
                    entry["tool_calls"] = []
                    for tc in exact_msg["tool_calls"]:
                        # OpenAI Format entpacken
                        if "function" in tc:
                            entry["tool_calls"].append({
                                "id": tc.get("id", f"mock_{i}_{tc['function']['name']}"),
                                "name": tc["function"]["name"],
                                "arguments": tc["function"]["arguments"]
                            })
                        else:
                            entry["tool_calls"].append({
                                "id": tc.get("id", f"mock_{i}_{tc.get('name', 'tool')}"),
                                "name": tc.get("name", ""),
                                "arguments": tc.get("arguments", "{}")
                            })
            else:
                # Strategie B: Fallback auf die aufgezeichneten Step-Daten (für den finalen Schritt)
                if step.llm:
                    entry["content"] = step.llm.output_text or ""

                if step.tool_calls:
                    entry["tool_calls"] = []
                    for idx, tc in enumerate(step.tool_calls):
                        # args_summary könnte verkürzt sein, ist aber als Fallback nützlich
                        args = tc.args_summary if tc.args_summary else "{}"
                        entry["tool_calls"].append({
                            "id": f"mock_tc_{i}_{idx}",
                            "name": tc.name,
                            "arguments": args
                        })

            # Eintrag nur hinzufügen, wenn auch Content oder Tools vorhanden sind
            if entry.get("content") or entry.get("tool_calls"):
                mock_messages.append(entry)

        return mock_messages
