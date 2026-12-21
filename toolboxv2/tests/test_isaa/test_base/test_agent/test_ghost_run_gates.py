"""
Ghost-Run-Gates: kein Lauf darf auf status="running" stehen bleiben, wenn kein
Task ihn mehr ausfuehrt, und das Sidecar-Gate in a_run/a_stream darf nur echte,
lebende Laeufe als Sidecar beantworten.

Hintergrund (siehe toolboxv2/mods/isaa/flowagent_state_machine.html):
  Ein Job laeuft in der Chat-Session, wird per asyncio.wait_for abgebrochen ->
  CancelledError in ExecutionEngine.execute() -> ctx bleibt "running" ->
  jede weitere Nachricht der Session geht an _sidecar_ping (Ghost-Modus).

Diese Tests sind ROT gegen den Stand vor dem Fix und werden GRUEN, sobald der
Fix-Plan angewendet ist:
  F1  execute(): CancelledError / Exception lassen nie "running" stehen  (B1, B2)
  F2  Sidecar-Gate prueft Liveness ueber ctx._owner_task, heilt Ghosts    (B3)
  F3  Finalize-Fenster: Status vor create_task(_finalize_run) terminal   (B4)
  F4  Generator-Pfade: Init im try, Status-Reset im finally              (B5, B6)
  F7  Tools laufen in der Session des Laufs (ctx.session_id), nicht in
      agent.active_session; agent.is_running entfaellt                     (B11)

Vertrag, auf den sich die Tests stuetzen:
  * ExecutionEngine._active_executions / _session_last_run (bestehende API)
  * ctx._owner_task: der asyncio.Task, der den Loop ausfuehrt (neu, F2).
    Ein ctx mit status "running" ohne lebenden _owner_task ist ein Ghost.

Kein LLM, kein Netzwerk: die Engine-Interna rund um den LLM-Aufruf werden gepatcht.

Run:
    pytest toolboxv2/tests/test_isaa/test_base/test_agent/test_ghost_run_gates.py -v
"""

from __future__ import annotations

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from toolboxv2.mods.isaa.base.Agent import execution_engine
from toolboxv2.mods.isaa.base.Agent.flow_agent import FlowAgent

try:  # gleiche Mocks wie die bestehenden Engine-Tests
    from toolboxv2.tests.test_isaa.test_base.test_agent.test_execution_engine import MockAgent
except Exception:  # pragma: no cover - Fallback, falls der Test einzeln geladen wird
    import os
    import sys

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from test_execution_engine import MockAgent  # type: ignore

SESSION = "default"


# =============================================================================
# Helpers
# =============================================================================

def _ghosts(engine, session: str = SESSION) -> list:
    """Alle ctx der Session, die 'running' melden, ohne dass ein lebender Task sie ausfuehrt."""
    out = []
    for ctx in engine._active_executions.values():
        if getattr(ctx, "session_id", None) != session or ctx.status != "running":
            continue
        owner = getattr(ctx, "_owner_task", None)
        if owner is None or owner.done():
            out.append(ctx)
    return out


def _gate_ctx(engine, session: str = SESSION):
    """Der ctx, den das Sidecar-Gate in a_run/a_stream ansieht."""
    rid = engine._session_last_run.get(session)
    return engine._active_executions.get(rid) if rid else None


def _make_engine(llm=None):
    """Echte ExecutionEngine (V3) mit gepatchtem Loop-Umfeld: kein LLM, keine Skills."""
    agent = MockAgent()
    agent.amd.fast_llm_model = "openai/fake-fast"      # Stream-Pfad waehlt Generator nach Modellname
    agent.amd.complex_llm_model = "openai/fake-complex"
    if llm is not None:
        agent.a_run_llm_completion = llm
    engine = execution_engine.ExecutionEngine(agent, is_sub_agent=False)

    async def _fake_setup_init(ctx, session, query, max_iterations, is_resume):
        ctx.max_iterations = max_iterations
        return max_iterations, None, None

    def _fake_preamble(ctx):
        ctx.current_iteration += 1
        return None, [{"role": "user", "content": ctx.query or "x"}], None

    engine._setup_init = _fake_setup_init
    engine._loop_preamble = _fake_preamble
    engine._get_tool_definitions = lambda ctx: []
    return engine


async def _hang(*_a, **_kw):
    await asyncio.sleep(3600)


def _answer(text: str = "done"):
    async def _llm(*_a, **_kw):
        resp = MagicMock()
        resp.content = text
        resp.tool_calls = None
        resp.usage = None
        return resp
    return _llm


async def _cancel_pending(engine):
    for task in list(getattr(engine, "_pending_finalize_tasks", {}).values()):
        task.cancel()
        try:
            await task
        except BaseException:
            pass


# =============================================================================
# B1 / B2 - execute(): Abbruch und Crash
# =============================================================================

class TestExecuteNeverLeavesRunning(unittest.IsolatedAsyncioTestCase):
    """F1: execute() darf beim Verlassen nie einen verwaisten 'running'-ctx hinterlassen."""

    async def test_b1_job_timeout_cancelled_error_leaves_no_ghost(self):
        """Job-Timeout (asyncio.wait_for wie JobScheduler._fire_job) -> kein Ghost in der Session."""
        engine = _make_engine(llm=_hang)

        with self.assertRaises((asyncio.TimeoutError, TimeoutError)):
            await asyncio.wait_for(engine.execute("job query", SESSION, max_iterations=3), timeout=0.3)
        await asyncio.sleep(0)

        ghosts = _ghosts(engine)
        self.assertEqual(
            ghosts, [],
            f"B1: nach CancelledError steht ctx noch auf 'running' ohne Task "
            f"({[g.run_id for g in ghosts]}) -> jede Nachricht der Session geht an den Sidecar",
        )
        gate = _gate_ctx(engine)
        self.assertFalse(gate is not None and gate.status == "running",
                         "B1: _session_last_run zeigt nach dem Abbruch auf einen 'running'-ctx")

    async def test_b1_external_task_cancel_leaves_no_ghost(self):
        """task.cancel() von aussen (Shutdown, UI-Stop ohne cancel_execution)."""
        engine = _make_engine(llm=_hang)
        task = asyncio.ensure_future(engine.execute("q", SESSION, max_iterations=3))
        await asyncio.sleep(0.1)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(_ghosts(engine), [], "B1: externer cancel() hinterlaesst Ghost")

    async def test_b1_cancelled_error_is_propagated(self):
        """Der Fix darf CancelledError nicht verschlucken (wait_for muss weiter TimeoutError sehen)."""
        engine = _make_engine(llm=_hang)
        task = asyncio.ensure_future(engine.execute("q", SESSION, max_iterations=3))
        await asyncio.sleep(0.1)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task

    async def test_b2_crash_in_loop_leaves_no_ghost(self):
        """Exception ausserhalb des inneren LLM-try (hier: Tool-Definitionen) -> kein Ghost."""
        engine = _make_engine(llm=_answer())

        def _boom(ctx):
            raise RuntimeError("tool registry exploded")

        engine._get_tool_definitions = _boom

        result = await engine.execute("q", SESSION, max_iterations=3)
        self.assertIn("crash", str(result).lower(), "Vorbedingung: Crash-Pfad wurde genommen")
        ghosts = _ghosts(engine)
        self.assertEqual(ghosts, [], "B2: Crash in execute() laesst ctx auf 'running' stehen")


# =============================================================================
# B4 - Finalize-Fenster
# =============================================================================

class TestFinalizeWindow(unittest.IsolatedAsyncioTestCase):
    """F3: sobald execute() die Antwort liefert, ist der Lauf nicht mehr 'running'."""

    async def asyncTearDown(self):
        await _cancel_pending(self.engine)

    async def test_b4_status_not_running_while_background_finalize_pending(self):
        self.engine = engine = _make_engine(llm=_answer("fertig"))
        finalize_started = asyncio.Event()

        async def _slow_finalize(ctx, *a, **kw):  # simuliert _commit_run_slow (LLM-Summary)
            finalize_started.set()
            await asyncio.sleep(3600)

        engine._finalize_run = _slow_finalize

        result, ctx = await engine.execute("q", SESSION, max_iterations=3, get_ctx=True)
        self.assertEqual(result, "fertig", "Vorbedingung: regulaerer final-Pfad")
        self.assertIn(ctx.run_id, engine._pending_finalize_tasks, "Vorbedingung: Finalize im Hintergrund")

        self.assertNotEqual(
            ctx.status, "running",
            "B4: execute() ist fertig, Finalize laeuft noch -> ctx meldet 'running', "
            "eine Folge-Nachricht wuerde als Sidecar beantwortet",
        )

    async def test_b4_finalize_cancel_leaves_terminal_status(self):
        """Wird das Hintergrund-Finalize gecancelt (Shutdown), darf kein 'running'/'learning' bleiben."""
        self.engine = engine = _make_engine(llm=_answer("fertig"))

        async def _hang_finalize(ctx, *a, **kw):
            await asyncio.sleep(3600)

        engine._finalize_run = _hang_finalize
        _, ctx = await engine.execute("q", SESSION, max_iterations=3, get_ctx=True)
        await _cancel_pending(engine)
        self.assertNotEqual(ctx.status, "running",
                            "B4: gecanceltes Finalize hinterlaesst dauerhaften Ghost")


# =============================================================================
# B5 / B6 - Generator-Pfade
# =============================================================================

class TestStreamPathsNeverLeaveRunning(unittest.IsolatedAsyncioTestCase):
    """F4: Init-Fehler, nie iterierte und abgebrochene Generatoren hinterlassen keinen Ghost."""

    async def test_b6_setup_init_failure_in_stream_leaves_no_ghost(self):
        engine = _make_engine(llm=_answer())

        async def _init_fails(*a, **kw):
            raise RuntimeError("skill matching failed")

        engine._setup_init = _init_fails
        stream_func, ctx = await engine.execute_stream("q", SESSION, max_iterations=3)
        try:
            async for _ in stream_func(ctx):
                pass
        except RuntimeError:
            pass
        self.assertEqual(_ghosts(engine), [], "B6: Fehler in _setup_init (vor dem try) -> Ghost")

    async def test_b6_stream_never_iterated_is_no_ghost(self):
        """execute_stream()/resume(stream=True) registriert den ctx; iteriert niemand, ist er kein Lauf."""
        engine = _make_engine(llm=_answer())
        stream_func, ctx = await engine.execute_stream("q", SESSION, max_iterations=3)
        del stream_func  # Client trennt vor dem ersten Chunk
        self.assertEqual(_ghosts(engine), [],
                         "B6: ctx steht auf 'running', obwohl kein Generator/Task existiert")

    async def test_b5_execute_generator_aclose_leaves_no_ghost(self):
        """Non-Stream-Fallback (ollama/cerebras): Abbruch nach dem ersten Chunk."""
        engine = _make_engine(llm=_hang)
        ctx, session, _ = await engine._setup_context("q", SESSION, 3, None)
        gen = engine._execute_generator(ctx, session, "q", 3, False, None, None)
        first = asyncio.ensure_future(gen.__anext__())
        await asyncio.sleep(0.05)
        self.assertTrue(first.done(), "Vorbedingung: erster Status-Chunk kommt sofort")
        nxt = asyncio.ensure_future(gen.__anext__())  # haengt im LLM-Aufruf
        await asyncio.sleep(0.05)
        nxt.cancel()
        try:
            await nxt
        except BaseException:
            pass
        await gen.aclose()
        self.assertEqual(_ghosts(engine), [], "B5: _execute_generator setzt paused erst nach dem finally")

    async def test_b12_stream_finally_keeps_max_iterations(self):
        """stream-finally darf nur 'running' -> 'paused' setzen, nicht jeden Endstatus ueberschreiben."""
        engine = _make_engine(llm=_hang)

        async def _tool_call_llm(*a, **kw):  # nie final -> Limit
            resp = MagicMock()
            resp.content = ""
            resp.tool_calls = None
            resp.usage = None
            return resp

        engine.agent.a_run_llm_completion = _tool_call_llm
        engine._finalize_run = AsyncMock()
        engine._handle_max_iterations = lambda ctx, q: "limit"
        stream_func, ctx = await engine.execute_stream("q", SESSION, max_iterations=2)
        async for _ in stream_func(ctx):
            pass
        await _cancel_pending(engine)
        self.assertEqual(ctx.status, "max_iterations",
                         "B12: stream_generator ueberschreibt 'max_iterations' mit 'paused'")


# =============================================================================
# B3 / B14 - Sidecar-Gate in FlowAgent.a_run / a_stream
# =============================================================================

class _FakeEngine:
    """Nur die Registry + Einstiegspunkte, die a_run/a_stream benutzen."""

    def __init__(self):
        self._active_executions: dict = {}
        self._session_last_run: dict = {}
        self._pending_finalize_tasks: dict = {}
        self.resume = AsyncMock(side_effect=self._resume)
        self.execute = AsyncMock(return_value="FRESH")
        self.calls: list[str] = []

    async def _resume(self, execution_id, max_iterations=30, content="", stream=False):
        self.calls.append("resume")
        ctx = self._active_executions.get(execution_id)
        if ctx is None or ctx.status not in ("paused", "max_iterations", "completed", "cancelled"):
            return f"Error: Execution {execution_id} is not resumable (status: {getattr(ctx, 'status', None)})"
        ctx.status = "running"
        if stream:
            async def _gen(_ctx):
                yield {"type": "final_answer", "answer": "RESUMED"}
                _ctx.status = "paused"
            return _gen, ctx
        ctx.status = "completed"
        return "RESUMED"

    async def execute_stream(self, **kw):
        self.calls.append("execute_stream")

        async def _gen(_ctx):
            yield {"type": "final_answer", "answer": "FRESH"}
        return _gen, SimpleNamespace(status="paused")

    def get_execution(self, rid):
        return self._active_executions.get(rid)


def _make_agent(engine: _FakeEngine) -> FlowAgent:
    agent = FlowAgent.__new__(FlowAgent)  # ohne __init__: keine LLM-/Session-Infrastruktur
    agent.amd = SimpleNamespace(name="ghost-test", fast_llm_model="x", complex_llm_model="x")
    agent.active_session = SESSION
    agent.session_manager = SimpleNamespace(get_or_create=AsyncMock(return_value=MagicMock()))
    agent.init_session_tools = lambda session: None
    agent._get_execution_engine = lambda human_online=None: engine
    agent.save = AsyncMock()
    agent._sidecar_ping = AsyncMock(return_value=("SIDECAR", False))
    return agent


def _register(engine: _FakeEngine, status: str, owner=None, rid: str = "R1"):
    ctx = SimpleNamespace(run_id=rid, session_id=SESSION, status=status, working_history=[],
                          current_iteration=3, query="alt", last_response="", resume_count=0)
    if owner is not None:
        ctx._owner_task = owner
    engine._active_executions[rid] = ctx
    engine._session_last_run[SESSION] = rid
    return ctx


class TestSidecarGate(unittest.IsolatedAsyncioTestCase):
    """F2: Sidecar nur fuer lebende Laeufe; Ghosts werden geheilt und normal fortgesetzt."""

    async def asyncSetUp(self):
        self._live = asyncio.ensure_future(asyncio.sleep(3600))

    async def asyncTearDown(self):
        self._live.cancel()
        try:
            await self._live
        except BaseException:
            pass

    async def _dead_task(self):
        t = asyncio.ensure_future(asyncio.sleep(0))
        await t
        return t

    # ---- Ghost: running ohne lebenden Task -------------------------------------------

    async def test_b3_a_run_ghost_without_owner_is_not_sidecar(self):
        engine = _FakeEngine()
        ghost = _register(engine, "running")  # kein _owner_task, wie nach B1
        agent = _make_agent(engine)

        result = await agent.a_run("Wie weit bist du?", session_id=SESSION)

        agent._sidecar_ping.assert_not_awaited()
        self.assertNotEqual(result, "SIDECAR", "B3: Ghost-ctx wird als Sidecar beantwortet")
        self.assertNotEqual(ghost.status, "running", "B3: Ghost wurde nicht geheilt")

    async def test_b3_a_run_ghost_with_finished_owner_is_not_sidecar(self):
        engine = _FakeEngine()
        _register(engine, "running", owner=await self._dead_task())
        agent = _make_agent(engine)

        result = await agent.a_run("hallo", session_id=SESSION)

        agent._sidecar_ping.assert_not_awaited()
        self.assertNotEqual(result, "SIDECAR", "B3: Lauf mit beendetem Owner-Task -> Sidecar")

    async def test_b3_a_stream_ghost_is_not_sidecar(self):
        engine = _FakeEngine()
        _register(engine, "running")
        agent = _make_agent(engine)

        chunks = [c async for c in agent.a_stream("hallo", session_id=SESSION)]

        agent._sidecar_ping.assert_not_awaited()
        statuses = " ".join(str(c.get("status_msg", "")) for c in chunks)
        self.assertNotIn("Sidecar", statuses, "B3/B14: a_stream beantwortet Ghost als Sidecar")
        answers = [c.get("answer") for c in chunks if c.get("type") == "final_answer"]
        self.assertTrue(answers and answers[-1] in ("RESUMED", "FRESH"),
                        f"Ghost muss fortgesetzt oder neu gestartet werden, bekam {answers}")

    async def test_b3_healed_ghost_is_resumed_with_the_new_message(self):
        """Nach dem Heilen geht die Nachricht ueber den normalen Auto-Resume-Pfad (Kontext bleibt)."""
        engine = _FakeEngine()
        _register(engine, "running")
        agent = _make_agent(engine)

        await agent.a_run("weiter bitte", session_id=SESSION)

        self.assertEqual(engine.calls[:1], ["resume"], "geheilter Ghost soll per Auto-Resume weiterlaufen")
        engine.resume.assert_awaited()
        self.assertEqual(engine.resume.await_args.kwargs.get("content"), "weiter bitte")

    async def test_b4_gate_pending_finalize_is_not_sidecar(self):
        """Loop fertig, nur das Hintergrund-Finalize laeuft: kein Sidecar (Owner-Task ist beendet)."""
        engine = _FakeEngine()
        ctx = _register(engine, "running", owner=await self._dead_task())
        engine._pending_finalize_tasks[ctx.run_id] = self._live
        agent = _make_agent(engine)

        await agent.a_run("naechste Frage", session_id=SESSION)
        agent._sidecar_ping.assert_not_awaited()

    # ---- Regressionsschutz: echter Lauf bleibt Sidecar (gruen vor und nach dem Fix) --

    async def test_live_run_is_still_sidecar_a_run(self):
        engine = _FakeEngine()
        _register(engine, "running", owner=self._live)
        agent = _make_agent(engine)

        result = await agent.a_run("Zwischenfrage", session_id=SESSION)

        agent._sidecar_ping.assert_awaited_once()
        self.assertEqual(result, "SIDECAR")
        self.assertEqual(engine.calls, [], "lebender Lauf darf nicht resumed/neu gestartet werden")

    async def test_live_run_is_still_sidecar_a_stream(self):
        engine = _FakeEngine()
        _register(engine, "running", owner=self._live)
        agent = _make_agent(engine)

        chunks = [c async for c in agent.a_stream("Zwischenfrage", session_id=SESSION)]

        agent._sidecar_ping.assert_awaited_once()
        self.assertIn("SIDECAR", [c.get("answer") for c in chunks if c.get("type") == "final_answer"])

    async def test_paused_run_is_auto_resumed(self):
        engine = _FakeEngine()
        _register(engine, "paused")
        agent = _make_agent(engine)
        self.assertEqual(await agent.a_run("weiter", session_id=SESSION), "RESUMED")
        agent._sidecar_ping.assert_not_awaited()


# =============================================================================
# B11 - Tool-Routing paralleler Laeufe, is_running
# =============================================================================

class TestToolSessionRouting(unittest.IsolatedAsyncioTestCase):
    """F7: ein Tool-Aufruf laeuft in der Session SEINES Laufs, auch wenn parallel ein Job laeuft."""

    def _tc(self, name="vfs_read", args=None):
        import json as _json
        tc = MagicMock()
        tc.id = "call_1"
        tc.function.name = name
        tc.function.arguments = _json.dumps(args or {"path": "/notes.md"})
        return tc

    async def test_b11_engine_passes_run_session_to_tools(self):
        engine = _make_engine()
        engine.agent.arun_function = AsyncMock(return_value="ok")
        engine.agent.active_session = "job-report"   # zuletzt gestarteter Lauf: der Job
        ctx = execution_engine.ExecutionContext()
        ctx.run_id, ctx.session_id = "chat", SESSION  # aufrufender Lauf: der Chat

        await engine._execute_tool_call(ctx, self._tc())

        engine.agent.arun_function.assert_awaited()
        self.assertEqual(engine.agent.arun_function.await_args.kwargs.get("_session_id"), SESSION,
                         "B11: Tool des Chat-Laufs wird nicht mit der Chat-Session aufgerufen")

    async def test_b11_arun_function_uses_given_session_not_active_session(self):
        agent = FlowAgent.__new__(FlowAgent)
        agent.active_session = "job-report"
        session = MagicMock()
        session.is_tool_allowed.return_value = True
        agent.session_manager = SimpleNamespace(get=MagicMock(return_value=session))
        agent.tool_manager = SimpleNamespace(execute=AsyncMock(return_value="ok"))

        await agent.arun_function("vfs_read", _session_id=SESSION, path="/notes.md")

        agent.session_manager.get.assert_called_with(SESSION)
        kwargs = agent.tool_manager.execute.await_args.kwargs
        self.assertEqual(kwargs.get("_session_id"), SESSION,
                         "B11: arun_function routet in agent.active_session statt in die Lauf-Session")
        self.assertEqual(kwargs.get("path"), "/notes.md")

    async def test_arun_function_without_session_falls_back_to_active_session(self):
        """Gruen vor und nach dem Fix: Aufrufer ohne Lauf-Kontext behalten das alte Verhalten."""
        agent = FlowAgent.__new__(FlowAgent)
        agent.active_session = "work"
        agent.session_manager = SimpleNamespace(get=MagicMock(return_value=None))
        agent.tool_manager = SimpleNamespace(execute=AsyncMock(return_value="ok"))

        await agent.arun_function("vfs_read", path="/x")

        self.assertEqual(agent.tool_manager.execute.await_args.kwargs.get("_session_id"), "work")


class TestIsRunningRemoved(unittest.IsolatedAsyncioTestCase):
    """F7: agent.is_running war ein globales Bool ohne Leser, das nach Sidecar-Antworten auf True blieb."""

    async def test_b11_a_run_does_not_set_is_running(self):
        engine = _FakeEngine()
        _register(engine, "running", owner=asyncio.ensure_future(asyncio.sleep(3600)))
        agent = _make_agent(engine)
        try:
            await agent.a_run("Zwischenfrage", session_id=SESSION)   # Sidecar-Pfad
            await agent.a_run("neu", session_id="other")             # normaler Pfad
        finally:
            engine._active_executions["R1"]._owner_task.cancel()
        self.assertFalse(hasattr(agent, "is_running"),
                         "B11: a_run setzt noch das globale agent.is_running")


# =============================================================================
# End-to-End: Job-Timeout in der Chat-Session -> naechste Chat-Nachricht
# =============================================================================

class TestJobTimeoutThenChat(unittest.IsolatedAsyncioTestCase):
    """B1 + B3 zusammen: das beobachtete Symptom, mit echter Engine und echtem a_run-Gate."""

    async def test_chat_after_timed_out_job_in_same_session_is_not_sidecar(self):
        engine = _make_engine(llm=_hang)
        agent = _make_agent(_FakeEngine())
        agent._get_execution_engine = lambda human_online=None: engine

        # 1) Job laeuft in der Chat-Session "default" und laeuft in den Timeout
        with self.assertRaises((asyncio.TimeoutError, TimeoutError)):
            await asyncio.wait_for(agent.a_run("job: report", session_id=SESSION), timeout=0.3)

        # 2) Nutzer schreibt im Chat
        engine.agent.a_run_llm_completion = _answer("echte Antwort")
        engine._finalize_run = AsyncMock()
        result = await agent.a_run("Hallo?", session_id=SESSION)
        await _cancel_pending(engine)

        agent._sidecar_ping.assert_not_awaited()
        self.assertEqual(result, "echte Antwort",
                         "Ghost-Modus: Chat-Nachricht nach Job-Timeout landet im Sidecar statt im Agenten")


if __name__ == "__main__":
    unittest.main()
