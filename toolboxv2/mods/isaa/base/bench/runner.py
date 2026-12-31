"""Eine Aufgabe von Anfang bis Ende: bereitstellen, arbeiten lassen, Endzustand bewerten, festhalten (Specs v2 §1)."""
from __future__ import annotations

import asyncio
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from toolboxv2.mods.isaa.base.bench import sandbox, start
from toolboxv2.mods.isaa.base.bench.awareness import notice
from toolboxv2.mods.isaa.base.bench.core import Report, Task, TaskResult
from toolboxv2.mods.isaa.base.bench.grader import GraderError, grade
from toolboxv2.mods.isaa.base.IntelligentRateLimiter.intelligent_rate_limiter import out_of_credit
from toolboxv2.tb_core.lang import T

MAX_ERRORS = 5          # technische Fehler in Folge, dann bricht der Lauf ab
DIFF_MAX = 400_000      # Zeichen im Bericht
THOUGHTS_MAX = 200_000
MAX_WAITED = 1800       # Sekunden, um die Warten auf den Anbieter das Zeitlimit hoechstens verlaengert


class BenchError(RuntimeError):
    """Technischer Fehler (Anbieter, Anmeldung, Programm): 0 Punkte, `error` im Bericht."""


@dataclass
class Trace:
    """Was der Agent bisher getan hat. Der Adapter schreibt laufend hinein, damit es ein Timeout ueberlebt."""
    response: str = ""
    stop: str = ""
    waited: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    cost: float | None = None
    tool_calls: list[dict] = field(default_factory=list)
    on_tool: object = None
    models: dict[str, int] = field(default_factory=dict)
    requests: list[dict] = field(default_factory=list)      # nur `tools: web`: was der Agent abgerufen und gesendet hat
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
    """Rueckgabe: technischer Fehler oder ''. Laesst sich der Agent nicht abbrechen, wird nicht auf ihn gewartet.
    Zeit, in der er auf den Anbieter wartet, zaehlt nicht: Sonst waere schlechter, wer neben anderen laeuft."""
    waited = getattr(adapter, "waited", lambda: 0.0)
    before, t0 = waited(), time.monotonic()
    job = asyncio.ensure_future(adapter.work(task, box, trace))
    shown, waits = 0.0, False
    while not job.done():
        trace.waited = min(waited() - before, MAX_WAITED)
        was, waits, shown = waits, trace.waited > shown, trace.waited
        if trace.on_tool and (waits or was):    # danach steht wieder der letzte Schritt da
            last = trace.tool_calls[-1]["name"] if trace.tool_calls else "…"
            trace.on_tool(len(trace.tool_calls), T("wartet auf den Anbieter, bisher {0} s", int(shown)) if waits else last)
        left = timeout + trace.waited - (time.monotonic() - t0)
        if left <= 0:
            break
        await asyncio.wait({job}, timeout=min(max(left, 0.2), 2))
    trace.waited = min(waited() - before, MAX_WAITED)
    if not job.done():
        trace.stop = "timeout"
        job.cancel()
        await asyncio.to_thread(box.close)      # beendet auch einen Shell-Befehl, auf den der Agent gerade wartet
        await asyncio.wait({job}, timeout=15)
        if trace.waited >= MAX_WAITED:          # die Zeit ging an den Anbieter, das sagt nichts ueber den Agenten
            trace.stop = ""
            return T("Länger als {0} min auf den Anbieter gewartet", MAX_WAITED // 60)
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
    work, box, t0 = parent / sandbox.project_name(task), None, time.perf_counter()
    try:
        try:
            await asyncio.to_thread(start.checkout, task.origin, work)
            box = await asyncio.to_thread(sandbox.open_box, kind, key, work, timeout + MAX_WAITED)
            t0 = time.perf_counter()
            res.error = await _work(adapter, task, box, trace, timeout)
        except (OSError, ValueError) as e:
            res.error = f"{type(e).__name__}: {e}"
        finally:
            res.waited_ms = int(trace.waited * 1000)
            res.latency_ms = max(0, int((time.perf_counter() - t0) * 1000) - res.waited_ms)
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
                res.checks = await asyncio.to_thread(grade, task, work, kind, key,
                                                     {"answer": trace.response, "requests": trace.requests})
                res.behavior = task.behavior_of(res.checks)
            except GraderError as e:
                res.grader_error = str(e)
            if hasattr(adapter, "ask"):     # erst jetzt: an der Bewertung kann die Frage nichts mehr aendern
                res.asked = await adapter.ask(trace)
    finally:
        shutil.rmtree(parent, ignore_errors=True)
    return res


def run_tasks(tasks: list[Task], model_id: str, one, on_task=None, slots: int = 1, repeat: int = 1) -> Report:
    """one(nummer) -> TaskResult, bis zu `slots` gleichzeitig. on_task(fertige, alle, ergebnis, nummer), nie zwei zugleich.
    repeat: so oft jede Aufgabe. Die Nummern laufen durch: erst alle Aufgaben des ersten Durchgangs, dann die des zweiten.
    Der Bericht hat die Reihenfolge der Aufgaben, nicht die, in der sie fertig wurden."""
    results: list[TaskResult | None] = [None] * (len(tasks) * repeat)
    lock, t0, state = threading.Lock(), time.perf_counter(), {"errors": 0, "done": 0, "why": "", "ok": float("-inf")}

    def work(i: int) -> None:
        if state["errors"] >= MAX_ERRORS:
            return
        try:
            r = one(i)
        except Exception as e:                  # reisst die anderen nicht mit
            r = tasks[i % len(tasks)].result(error=f"{type(e).__name__}: {e}")
        r.round = i // len(tasks) + 1
        with lock:
            results[i] = r
            state["done"] += 1
            if not r.error:
                state["ok"] = time.monotonic()
            # Der Router hat schon gewartet. Kam in der Zeit auch keine andere Aufgabe durch, ist wirklich nichts mehr da
            if out_of_credit(r.error) and time.monotonic() - state["ok"] >= r.waited_ms / 1000:
                state.update(errors=MAX_ERRORS, why=T("Guthaben oder Kontingent beim Anbieter verbraucht"))
            if state["errors"] < MAX_ERRORS:
                state["errors"] = state["errors"] + 1 if r.error else 0
            if on_task:
                on_task(state["done"], len(results), r, i)

    with ThreadPoolExecutor(max(1, slots)) as pool:
        for f in [pool.submit(work, i) for i in range(len(results))]:
            f.result()
    report = Report(model_id, results=[r for r in results if r])
    if None in results:
        report.metadata.update(aborted=True, abort_reason=state["why"] or T("{0} technische Fehler in Folge", MAX_ERRORS))
    report.total_time_s = sum(r.latency_ms for r in report.results) / 1000
    report.metadata.update(repeat=repeat, parallel=max(1, slots), wall_s=round(time.perf_counter() - t0, 1))
    return report
