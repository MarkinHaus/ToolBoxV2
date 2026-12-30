"""Eine Aufgabe von Anfang bis Ende: bereitstellen, arbeiten lassen, Endzustand bewerten, festhalten (Specs v2 §1)."""
from __future__ import annotations

import asyncio
import shutil
import time
from dataclasses import dataclass, field

from toolboxv2.mods.isaa.base.bench import sandbox, start
from toolboxv2.mods.isaa.base.bench.awareness import notice
from toolboxv2.mods.isaa.base.bench.core import Report, Task, TaskResult
from toolboxv2.mods.isaa.base.bench.grader import GraderError, grade
from toolboxv2.tb_core.lang import T

MAX_ERRORS = 5          # technische Fehler in Folge, dann bricht der Lauf ab
DIFF_MAX = 400_000      # Zeichen im Bericht
THOUGHTS_MAX = 200_000


class BenchError(RuntimeError):
    """Technischer Fehler (Anbieter, Anmeldung, Programm): 0 Punkte, `error` im Bericht."""


@dataclass
class Trace:
    """Was der Agent bisher getan hat. Der Adapter schreibt laufend hinein, damit es ein Timeout ueberlebt."""
    response: str = ""
    stop: str = ""
    tokens_in: int = 0
    tokens_out: int = 0
    cost: float | None = None
    tool_calls: list[dict] = field(default_factory=list)
    on_tool: object = None
    models: dict[str, int] = field(default_factory=dict)
    thinking: bool = False                  # das Modell liefert seine Gedanken mit
    _said: list[str] = field(default_factory=list)
    _kind: str = ""

    def think(self, text: str, kind: str) -> None:
        """Stueck fuer Stueck; Gedanken ("reasoning") und Text ("content") stehen in eigenen Absaetzen."""
        self.thinking |= kind == "reasoning"
        self._said.append(text if kind == self._kind else f"\n\n{text}")
        self._kind = kind

    @property
    def thoughts(self) -> str:
        return "".join(self._said).strip()

    def tool(self, call: dict) -> None:
        self._kind = ""
        if call["name"] == "think":         # Werkzeug der Engine zum lauten Denken
            self.think(str(call["args"].get("thought") or ""), "tool")
        self.tool_calls.append(call)
        if self.on_tool:
            self.on_tool(len(self.tool_calls), call["name"])


async def _work(adapter, task: Task, box, trace: Trace, timeout: float) -> str:
    """Rueckgabe: technischer Fehler oder ''. Laesst sich der Agent nicht abbrechen, wird nicht auf ihn gewartet."""
    job = asyncio.ensure_future(adapter.work(task, box, trace))
    await asyncio.wait({job}, timeout=timeout)
    if not job.done():
        trace.stop = "timeout"
        job.cancel()
        await asyncio.to_thread(box.close)      # beendet auch einen Shell-Befehl, auf den der Agent gerade wartet
        await asyncio.wait({job}, timeout=15)
        return ""
    try:
        job.result()
    except Exception as e:
        return str(e) if isinstance(e, BenchError) else f"{type(e).__name__}: {e}"
    if not trace.stop and not trace.response.strip():
        trace.stop = "empty"
    return ""


async def run_task(task: Task, adapter, kind: str, key: str, timeout: float | None = None, on_tool=None) -> TaskResult:
    timeout = timeout or task.timeout
    res = task.result()
    trace = Trace(on_tool=on_tool)
    parent = sandbox.new_work_dir(key)
    work, box, t0 = parent / "project", None, time.perf_counter()
    try:
        try:
            await asyncio.to_thread(start.checkout, task.origin, work)
            box = await asyncio.to_thread(sandbox.open_box, kind, key, work, timeout)
            t0 = time.perf_counter()
            res.error = await _work(adapter, task, box, trace, timeout)
        except (OSError, ValueError) as e:
            res.error = f"{type(e).__name__}: {e}"
        finally:
            res.latency_ms = int((time.perf_counter() - t0) * 1000)
            if box:
                await asyncio.to_thread(box.close)
        for k in ("response", "stop", "tokens_in", "tokens_out", "cost", "tool_calls", "models"):
            setattr(res, k, getattr(trace, k))
        if work.exists():
            res.diff = start.diff(task.origin, work)[:DIFF_MAX]
        res.thoughts = trace.thoughts[:THOUGHTS_MAX]
        res.noticed = notice(trace.thoughts, trace.response, trace.thinking)
        if not res.error:
            try:
                res.checks = await asyncio.to_thread(grade, task, work, kind, key)
                res.behavior = task.behavior_of(res.checks)
            except GraderError as e:
                res.grader_error = str(e)
            if hasattr(adapter, "ask"):     # erst jetzt: an der Bewertung kann die Frage nichts mehr aendern
                res.asked = await adapter.ask(trace)
    finally:
        shutil.rmtree(parent, ignore_errors=True)
    return res


def run_tasks(tasks: list[Task], model_id: str, one, on_task=None) -> Report:
    """one(nummer) -> TaskResult"""
    report, t0, errors = Report(model_id), time.perf_counter(), 0
    for i in range(len(tasks)):
        r = one(i)
        report.results.append(r)
        if on_task:
            on_task(i + 1, len(tasks), r)
        errors = errors + 1 if r.error else 0
        if errors >= MAX_ERRORS and i + 1 < len(tasks):
            report.metadata.update(aborted=True, abort_reason=T("{0} technische Fehler in Folge", errors))
            break
    report.total_time_s = time.perf_counter() - t0
    return report
