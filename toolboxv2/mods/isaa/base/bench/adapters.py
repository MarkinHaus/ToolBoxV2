"""
Adapter: was gemessen wird. Jeder liefert `_call(prompt) -> (antwort, info)` und wirft bei technischen Fehlern.

    row     Modell direkt ueber den CompletionRouter
    agent   FlowAgent.a_run      (V3-Engine)
    stream  FlowAgent.a_stream   (V3-Engine)
    page    FlowAgent.a_stream   (Page-Engine)
    pi, hermes, eigene           externes Programm, siehe harness.py
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Callable

from toolboxv2.mods.isaa.base.bench import llm
from toolboxv2.mods.isaa.base.bench.core import JudgeProfile, Report, Task
from toolboxv2.mods.isaa.base.bench.judge import Judge, use_judge
from toolboxv2.mods.isaa.base.bench.loader import filter_by_modality, load_suite, load_tasks_checked, resolve_suite
from toolboxv2.mods.isaa.base.bench.runner import run_tasks
from toolboxv2.mods.isaa.base.bench.validators import _REGISTRY

BUILTIN = ("row", "agent", "stream", "page")
AGENT_ADAPTERS = ("agent", "stream", "page")


class BenchError(RuntimeError):
    """Technischer Fehler im gemessenen System: 0 Punkte, `error` im Bericht."""


def needs_tools(task: Task) -> bool:
    return any(c.type in _REGISTRY and _REGISTRY[c.type].needs_tools for c in task.checks)


def needs_judge(task: Task) -> bool:
    return any(c.type in ("judge", "judge_compare") for c in task.checks)


def select_tasks(task_dir, suite_path="", modalities=None, reports_tools=True) -> tuple[list[Task], list[str]]:
    """Returns (Aufgaben fuer diesen Adapter, IDs der ausgelassenen)."""
    tasks = load_tasks_checked(task_dir) if task_dir else []
    if suite_path:
        tasks = resolve_suite(load_suite(Path(suite_path)), tasks)
    chosen = [t for t in filter_by_modality(tasks, modalities or ["text"]) if reports_tools or not needs_tools(t)]
    return chosen, [t.id for t in tasks if t not in chosen]


class _BaseAdapter:
    default_id = "unknown"
    reports_tools = True

    def __init__(self, task_dir: str | Path = "", suite_path: str | Path = "",
                 model_modalities: list[str] | None = None, on_progress: Callable | None = None,
                 timeout: float = 120.0, judge_profile: JudgeProfile | None = None,
                 on_judge: Callable | None = None):
        self.task_dir = Path(task_dir) if task_dir else None
        self.suite_path = Path(suite_path) if suite_path else None
        self.model_modalities = model_modalities or ["text"]
        self.on_progress = on_progress
        self.timeout = timeout
        self.judge_profile = judge_profile
        self.on_judge = on_judge

    async def _call(self, prompt: str) -> tuple[str, dict]:
        raise NotImplementedError

    async def _answer(self, prompt: str) -> tuple[str, dict]:
        text, info = await self._call(prompt)
        if not (text or "").strip():
            raise BenchError("leere Antwort")
        return text, info

    async def benchmark(self, model_id: str | None = None, mode: str = "standard") -> Report:
        tasks, skipped = select_tasks(self.task_dir, self.suite_path, self.model_modalities, self.reports_tools)
        judge = Judge(profile=self.judge_profile)
        info = await judge.preflight() if any(needs_judge(t) for t in tasks) else None
        if info and self.on_judge:
            self.on_judge(info)
        with use_judge(judge):
            report = await run_tasks(
                tasks, self._answer, model_id=model_id or self.default_id,
                suite_id=self.suite_path.stem if self.suite_path else "all",
                mode=mode, timeout=self.timeout, on_progress=self.on_progress)
        report.judge = info
        report.judge_profile = self.judge_profile
        if skipped:
            report.metadata["skipped_tasks"] = skipped
        return report


class RowModelAdapter(_BaseAdapter):
    """Prompt → Modell → Antwort, ohne Agent."""
    reports_tools = False

    def __init__(self, model_name: str, *args, timeout: float = 90.0, **kw):
        super().__init__(*args, timeout=timeout, **kw)
        self.model_name = self.default_id = model_name

    async def _call(self, prompt: str) -> tuple[str, dict]:
        r = await llm.complete(self.model_name, prompt)
        return r.content or "", {"tokens_in": r.usage.prompt_tokens, "tokens_out": r.usage.completion_tokens,
                                 "total_cost": llm.reported_cost(r)}


class _AgentBase(_BaseAdapter):
    def __init__(self, agent, *args, probe_timeout: float = 120.0, **kw):
        kw.setdefault("timeout", probe_timeout)
        super().__init__(*args, **kw)
        self.agent = agent

    async def _run(self, prompt: str, session_id: str) -> tuple[str, dict]:
        raise NotImplementedError

    async def _call(self, prompt: str) -> tuple[str, dict]:
        before = self.agent.total_tokens_in, self.agent.total_tokens_out
        # neue Session je Aufgabe: keine Erinnerung an die vorige
        text, info = await self._run(prompt, f"bench_{uuid.uuid4().hex[:12]}")
        if (text or "").startswith(("Error:", "Execution failed", "Execution cancelled", "Stream aborted")):
            raise BenchError(text[:500])
        # Kosten bleiben offen: FlowAgent rechnet mit einem Pauschalpreis, nicht mit dem Modellpreis
        return text or "", {**info, "tokens_in": self.agent.total_tokens_in - before[0],
                            "tokens_out": self.agent.total_tokens_out - before[1]}


class AgentAdapter(_AgentBase):
    default_id = "agent"

    async def _run(self, prompt, session_id):
        text, ctx = await self.agent.a_run(query=prompt, session_id=session_id, get_ctx=True)
        return text, {"tool_calls": _plain(getattr(ctx, "tools_dict", [])),
                      "working_history": _plain(getattr(ctx, "working_history", []))}


class AgentStreamAdapter(_AgentBase):
    default_id = "agent_stream"

    async def _run(self, prompt, session_id):
        text, error, calls = "", "", []
        async for c in self.agent.a_stream(query=prompt, session_id=session_id, wait_for_hard=True):
            kind = c.get("type")
            if kind == "tool_start":
                calls.append({"name": c.get("name"), "args": c.get("args"), "id": c.get("id"), "result": None})
            elif kind == "tool_result":
                for tc in reversed(calls):
                    if tc["result"] is None and tc["name"] == c.get("name") and c.get("id") in (None, tc["id"]):
                        tc["result"] = c.get("result")
                        break
            elif kind == "error":
                error = str(c.get("error"))
            elif kind in ("final_answer", "max_iterations", "paused"):
                text = c.get("answer") or text
            elif kind == "done":
                text = c.get("final_answer") or text
                if not c.get("success", True) and error:
                    raise BenchError(error)
        if error and not text:
            raise BenchError(error)
        return text, {"tool_calls": _plain(calls)}


def _plain(items) -> list[dict]:
    """JSON-fest und mit Argumenten als dict (die Engine liefert sie teils als JSON-Text)."""
    import json
    out = []
    for it in items or []:
        d = dict(it) if isinstance(it, dict) else {"content": str(it)}
        if isinstance(d.get("args"), str):
            try:
                d["args"] = json.loads(d["args"] or "{}")
            except ValueError:
                d["args"] = {"raw": d["args"]}
        if "name" in d and "args" in d:
            d = {"name": d["name"], "args": d["args"] or {}, "result": str(d.get("result") or "")}
        out.append(json.loads(json.dumps(d, default=str)))
    return out


async def _bench_agent(model: str, engine: str):
    """FlowAgent nur fuer diesen Prozess. Der Aufrufer setzt vorher ein frisches TB_HOME (runs.py)."""
    from toolboxv2 import get_app
    isaa = get_app("isaa-bench").get_mod("isaa")
    agent = await isaa.get_agent("self", model_override=model)
    agent.amd.fast_llm_model = agent.amd.complex_llm_model = model
    agent.amd.engine = engine
    handler = agent.llm_handler
    limiter = getattr(handler, "rate_limiter", None)
    if limiter is not None:  # Specs S2: nie still ein anderes Modell messen
        handler.enable_model_fallback = limiter.enable_model_fallback = False
        limiter.fallback_manager = type(limiter.fallback_manager)(use_defaults=False)
    return agent


async def create_adapter(kind: str, model: str, **kw) -> _BaseAdapter:
    if kind == "row":
        return RowModelAdapter(model, **kw)
    if kind in AGENT_ADAPTERS:
        agent = await _bench_agent(model, "page" if kind == "page" else "v3")
        return (AgentAdapter if kind == "agent" else AgentStreamAdapter)(agent, **kw)
    from toolboxv2.mods.isaa.base.bench.harness import HarnessAdapter, get_harness
    return HarnessAdapter(get_harness(kind), model, **kw)


def adapter_names() -> list[str]:
    from toolboxv2.mods.isaa.base.bench.harness import load_harnesses
    return [*BUILTIN, *load_harnesses()]


def adapter_reports_tools(kind: str) -> bool:
    if kind in BUILTIN:
        return kind != "row"
    from toolboxv2.mods.isaa.base.bench.harness import get_harness
    return get_harness(kind).output == "pi-json"


def check_target(kind: str, model: str) -> None:
    """Vor dem Lauf: Adapter bekannt, Anbieter im Router, Programm installiert? Sonst ValueError mit Grund."""
    if kind not in adapter_names():
        raise ValueError(f"Adapter '{kind}' gibt es nicht. Bekannt: {', '.join(adapter_names())}")
    if kind in BUILTIN:
        llm.check_model(model)
    else:
        from toolboxv2.mods.isaa.base.bench.harness import get_harness
        get_harness(kind).resolve()
