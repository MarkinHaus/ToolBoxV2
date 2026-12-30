"""
Job Live State — Shared execution state between scheduler and viewer.
Written by JobScheduler during _fire_job, read by job_viewer.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import psutil

from toolboxv2 import get_logger
from toolboxv2.tb_manifest._fileio import atomic_write_text, file_lock


@dataclass
class JobLiveEntry:
    job_id: str
    name: str = ""
    agent_name: str = ""
    status: str = "idle"          # idle | running | done | failed | timeout
    iteration: int = 0
    tool_calls: list[str] = field(default_factory=list)   # rolling last-N
    last_thought: str = ""
    context_used: int = 0
    context_max: int = 200_000
    started_at: str = ""
    last_update: str = ""
    current_query: str = ""
    pid: int = 0                  # process that runs the job; 0 = written by an older version

    def context_pct(self) -> float:
        return min(100.0, self.context_used / self.context_max * 100) if self.context_max else 0.0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> JobLiveEntry:
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


class JobLiveStateWriter:
    """Written by the scheduler process."""
    MAX_TOOL_HISTORY = 12

    def __init__(self, live_file: Path):
        self._file = live_file
        self._entries: dict[str, JobLiveEntry] = {}

    def start(self, job_id: str, name: str, agent_name: str, query: str) -> None:
        self._entries[job_id] = JobLiveEntry(
            job_id=job_id, name=name, agent_name=agent_name,
            status="running", current_query=query[:300], pid=os.getpid(),
            started_at=datetime.now(timezone.utc).isoformat(),
            last_update=datetime.now(timezone.utc).isoformat(),
        )
        self._flush()

    def update_iteration(
        self,
        job_id: str,
        iteration: int,
        tool: str | None = None,
        thought: str | None = None,
        context_used: int | None = None,
        context_max: int | None = None,
    ) -> None:
        e = self._entries.get(job_id)
        if not e:
            return
        e.iteration = iteration
        if tool:
            e.tool_calls.append(tool)
            e.tool_calls = e.tool_calls[-self.MAX_TOOL_HISTORY :]
        if thought is not None:
            e.last_thought = thought[:600]
        if context_used is not None:
            e.context_used = context_used
        if context_max is not None:
            e.context_max = context_max
        e.last_update = datetime.now(timezone.utc).isoformat()
        self._flush()

    def finish(self, job_id: str, result: str = "done") -> None:
        e = self._entries.get(job_id)
        if e:
            e.status = result           # "done" | "failed" | "timeout"
            e.last_update = datetime.now(timezone.utc).isoformat()
            self._flush()
        self._entries.pop(job_id, None)
        self._flush()

    def runs_elsewhere(self, job_id: str) -> bool:
        """True if another living process runs this job right now."""
        entry = JobLiveStateReader(self._file).read().get(job_id)
        return entry is not None and entry.status == "running" and entry.pid not in (0, os.getpid())

    def _flush(self) -> None:
        """Replace the entries of this process; those of other living processes stay."""
        try:
            with file_lock(self._file):
                others = {jid: e for jid, e in JobLiveStateReader(self._file).read().items()
                          if e.pid not in (0, os.getpid())}
                atomic_write_text(self._file, json.dumps(
                    {jid: e.to_dict() for jid, e in {**others, **self._entries}.items()}, indent=2, default=str))
        except Exception as e:  # only a display: the job itself goes on
            get_logger().warning("Live state of the jobs not written: %s", e)


class JobLiveStateReader:
    """Read-only accessor used by job_viewer (separate process)."""

    def __init__(self, live_file: Path):
        self._file = live_file

    def read(self) -> dict[str, JobLiveEntry]:
        """Entries of living processes; one that was killed cannot take its entries back."""
        try:
            if self._file.exists():
                raw = json.loads(self._file.read_text(encoding="utf-8"))
                entries = {jid: JobLiveEntry.from_dict(d) for jid, d in raw.items()}
                return {jid: e for jid, e in entries.items() if not e.pid or psutil.pid_exists(e.pid)}
        except (OSError, ValueError, TypeError, AttributeError) as e:
            get_logger().warning("Live state of the jobs not readable: %s", e)
        return {}
