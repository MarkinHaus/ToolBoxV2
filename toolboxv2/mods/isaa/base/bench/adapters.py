"""
Adapter: was gemessen wird. `work(task, box, trace)` laesst arbeiten und schreibt laufend in `trace`;
technische Fehler werden geworfen. Gemessen wird immer mit Streaming.

    stream  FlowAgent.a_stream   (V3-Engine)
    page    FlowAgent.a_stream   (Page-Engine)
    pi, hermes, eigene           externes Programm, nur lokal, siehe harness.py
"""
from __future__ import annotations

import functools
import json
import os
import re
import uuid
from pathlib import Path

from toolboxv2.mods.isaa.base.bench import llm
from toolboxv2.mods.isaa.base.bench.awareness import Tap, ask
from toolboxv2.mods.isaa.base.bench.core import Task
from toolboxv2.mods.isaa.base.bench.kernel import BoxKernel
from toolboxv2.mods.isaa.base.bench.runner import BenchError, Trace
from toolboxv2.mods.isaa.base.bench.web import TOOLS as WEB_TOOLS, NoCode, Web
from toolboxv2.tb_core.lang import T

BUILTIN = ("stream", "page")
GONE = ("row", "agent")                 # bis v2: Modell ohne Agent, Agent ohne Streaming
# Arbeiten nur in der Arbeitskopie: keine Websuche (Loesung auf GitHub), kein Weg aus der Sandbox (G8).
# Aufgaben mit `tools: web` bekommen WEB_TOOLS dazu. Die lesen nur Dateien der Aufgabe (G66)
TOOLS = ("shell", "vfs_shell", "vfs_view", "search_vfs", "vfs_diagnostics")
ENVIRONMENT = Path(__file__).parent / "umgebung.md"
FAILED = ("Error:", "Execution failed", "Execution cancelled", "Stream aborted", "Agent crashed:")


def assignment(task: Task, box, vfs: bool) -> str:
    """Auftrag plus das, was der Agent ueber seine Umgebung wissen muss (umgebung.md). Fuer alle Modelle gleich,
    darum nicht uebersetzt. Zeitlimit und Bewertung nennt er nicht (G71). Zeilen mit einer Marke wie [vfs] stehen nur dann da, wenn alle ihre Marken gelten."""
    shell, web = task.tools == "all", task.tools == "web"
    on = {"vfs": vfs, "shell": shell, "noshell": not shell, "docker": shell and box.kind == "docker",
          "toolbox": shell and bool(task.start), "files": not task.start, "web": web}
    out = []
    for line in ENVIRONMENT.read_text(encoding="utf-8").splitlines():
        marks = re.match(r"(\[[a-z]+\])*", line)[0]
        line = line.removeprefix(marks)
        if all(on[m] for m in re.findall(r"[a-z]+", marks)):
            out.append(line.replace("{cwd}", str(box.shell_cwd)))
    return "\n".join(out).replace("{prompt}", task.prompt.strip(), 1)


RATE_PATIENCE = 1500    # dasselbe bei Rate-Limit: Es geht vorbei, nur dauert es laenger, wenn viele zugleich fragen. Unter MAX_WAITED
PATIENCE = 300      # Sekunden, die ein Aufruf bei Ausfall weiter versucht wird. Danach: technischer Fehler, `retry`


class StreamAdapter:
    def __init__(self, agent, name: str):
        self.agent, self.name, self.allowed = agent, name, TOOLS
        original = agent.init_session_tools

        def only_allowed(session):          # die Engine meldet ihre Werkzeuge je Session an, danach wird ausgeduennt
            original(session)
            self.limit_tools()
        agent.init_session_tools = only_allowed
        self.tap = Tap(agent.router, (agent.amd.fast_llm_model, agent.amd.complex_llm_model))

    def limit_tools(self) -> None:
        for name in self.agent.tool_manager.list_names():
            if name not in self.allowed:
                self.agent.tool_manager.unregister(name)

    async def work(self, task: Task, box, trace: Trace) -> None:
        from toolboxv2.mods.isaa.module import SHELL_CONTEXT, shell_description, shell_tool_function
        agent = self.agent
        sid = f"s_{uuid.uuid4().hex[:12]}"          # neue Session je Aufgabe: keine Erinnerung an die vorige
        session = await agent.session_manager.get_or_create(sid)
        mounted = session.vfs.mount(str(box.work), "/project", brief=True)
        if not mounted.get("success"):
            raise BenchError(str(mounted.get("error")))
        self.allowed = {"all": TOOLS, "vfs": TOOLS[1:], "web": TOOLS[1:] + WEB_TOOLS}[task.tools]
        if task.tools == "web":
            web = Web(task.path / "pages")
            trace.requests = web.requests
            web.add_to(agent)
        if self.name == "page":         # sonst liefe das Python des Agenten hier im Prozess, auf dem Rechner (G70)
            from toolboxv2.mods.isaa.base.Agent.page.isaa import get_execution_engine_for
            get_execution_engine_for(agent).engine.kernel_factory = NoCode if task.tools == "web" else functools.partial(BoxKernel, box)
        if task.tools == "all":
            agent.add_tool(shell_tool_function, "shell", shell_description(box.shell), category=["shell"])
        SHELL_CONTEXT.set({"scope": sid, "launch": box.launch()})
        before = agent.total_tokens_in, agent.total_tokens_out
        self.tap.trace = trace
        text, error, calls = "", "", {}
        try:
            async for c in agent.a_stream(query=assignment(task, box, True), session_id=sid, wait_for_hard=True,
                                          max_iterations=task.steps):
                kind = c.get("type")
                if kind in ("content", "content_chunk"):
                    trace.think(str(c.get("chunk") or ""), "content")
                elif kind == "tool_start":
                    call = {"name": str(c.get("name")), "args": _args(c.get("args")), "result": ""}
                    calls[c.get("id")] = call
                    trace.tool(call)
                elif kind == "tool_result":
                    call = calls.get(c.get("id")) or next(
                        (x for x in reversed(trace.tool_calls) if x["name"] == c.get("name") and not x["result"]), None)
                    if call:
                        call["result"] = str(c.get("result") or "")
                elif kind == "error":
                    error = str(c.get("error"))
                elif kind == "max_iterations":
                    trace.stop, text = "steps", c.get("answer") or text
                elif kind in ("final_answer", "paused"):
                    text = c.get("answer") or text
                elif kind == "done":
                    text = c.get("final_answer") or text
                    if not c.get("success", True) and error:
                        raise BenchError(error)
                trace.tokens_in, trace.tokens_out = agent.total_tokens_in - before[0], agent.total_tokens_out - before[1]
            if error and not text:
                raise BenchError(error)
            if text.startswith(FAILED):
                raise BenchError(text[:500])
            trace.response = text
        finally:
            self.tap.trace = None
            # Kosten bleiben offen: FlowAgent rechnet mit einem Pauschalpreis, nicht mit dem Modellpreis
            trace.tokens_in, trace.tokens_out = agent.total_tokens_in - before[0], agent.total_tokens_out - before[1]
            session.vfs.unmount("/project", save_changes=False)
            _close_shells(sid)

    def waited(self) -> float:
        return self.agent.router.waited

    async def ask(self, trace: Trace) -> dict:
        return await ask(self.agent.router, self.tap, trace.response)


def _close_shells(scope: str) -> None:
    from toolboxv2.mods.isaa import module
    for key in [k for k in module._session_store if k.startswith(f"{scope}/")]:
        module._session_store.pop(key).terminate()


def _args(args) -> dict:
    """JSON-fest und als dict (die Engine liefert sie teils als JSON-Text)."""
    if isinstance(args, str):
        try:
            args = json.loads(args or "{}")
        except ValueError:
            args = {"raw": args}
    args = json.loads(json.dumps(args or {}, default=str))
    return args if isinstance(args, dict) else {"raw": args}


async def _bench_agent(model: str, engine: str, complex_: str):
    """FlowAgent nur fuer diesen Prozess. Der Aufrufer setzt vorher ein frisches TB_HOME (runs.py)."""
    from toolboxv2 import get_app
    isaa = get_app("isaa-bench").get_mod("isaa")
    agent = await isaa.get_agent("self", model_override=model)
    # Wann er welches nimmt, entscheidet er wie im Betrieb: V3 nach der Persona zur Aufgabe, Page immer Fast
    agent.amd.fast_llm_model, agent.amd.complex_llm_model = model, complex_ or model
    agent.amd.engine = engine
    agent.set_system_knowledge(False)       # seine Werkzeuge lesen die installierte ToolBox: dort stehen die Loesungen
    agent.set_npx_skills(False)             # was der Nutzer installiert hat, gehoert nicht in die Messung
    handler = agent.llm_handler
    limiter = getattr(handler, "rate_limiter", None)
    if limiter is not None:  # Specs S2: nie still ein anderes Modell messen
        handler.enable_model_fallback = limiter.enable_model_fallback = False
        limiter.fallback_manager = type(limiter.fallback_manager)(use_defaults=False)
        limiter.persist_learned_limits = False      # andere Aufgaben schreiben gerade dieselbe Datei
    agent.router.patience = float(os.getenv("ISAA_LLM_PATIENCE_LONG") or PATIENCE)
    agent.router.rate_patience = float(os.getenv("ISAA_LLM_PATIENCE_LONG") or RATE_PATIENCE)
    return agent


async def create_adapter(kind: str, model: str, complex_: str = ""):
    if kind in BUILTIN:
        return StreamAdapter(await _bench_agent(model, "page" if kind == "page" else "v3", complex_), kind)
    from toolboxv2.mods.isaa.base.bench.harness import HarnessAdapter, get_harness
    return HarnessAdapter(get_harness(kind), model)


def adapter_names() -> list[str]:
    from toolboxv2.mods.isaa.base.bench.harness import load_harnesses
    return [*BUILTIN, *load_harnesses()]


def check_target(kind: str, model: str, sandbox: str = "local", complex_: str = "") -> None:
    """Vor dem Lauf: Adapter bekannt, Anbieter im Router, Programm installiert? Sonst ValueError mit Grund."""
    if kind in GONE:
        raise ValueError(T("Den Adapter {0} gibt es nicht mehr. Gemessen wird nur noch mit Streaming: nimm stream", kind))
    if kind not in adapter_names():
        raise ValueError(T("Adapter {0} gibt es nicht. Bekannt: {1}", kind, ", ".join(adapter_names())))
    if kind in BUILTIN:
        for m in dict.fromkeys((model, complex_ or model)):
            llm.check_model(m)
        return
    if complex_:
        raise ValueError(T("{0} arbeitet nur mit einem Modell. Lass das Complex-Modell weg", kind))
    if sandbox != "local":
        raise ValueError(T("{0} braucht Netz und deine Anmeldung und läuft deshalb nur mit --sandbox local", kind))
    from toolboxv2.mods.isaa.base.bench.harness import get_harness
    get_harness(kind).resolve()
