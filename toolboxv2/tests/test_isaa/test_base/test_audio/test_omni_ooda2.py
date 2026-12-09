# -*- coding: utf-8 -*-
"""OODA 2: Ereignis-Warteschlange (quiet gate), Reconnect bei ERROR/Stream-Ende/goAway, Tool-Calls im
eigenen Task, Haenger-Reset. Alles mit StubOmniBackend - kein Netz, kein Audio."""
import asyncio
import json
import time

import pytest

from toolboxv2.mods.isaa.base.audio_io.omni import (
    OmniEvent, OmniEventType, OmniSession, StubOmniBackend)


def run(coro):
    return asyncio.new_event_loop().run_until_complete(coro)


async def _until(cond, timeout=3.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        await asyncio.sleep(0.02)
    return cond()


class SlowTools:
    """ToolManager-Ersatz: 'slow' blockiert bis release gesetzt ist."""

    def __init__(self):
        self.release = asyncio.Event()
        self.calls = []

    def get_function(self, name):
        return object() if name in ("slow", "fast") else None

    async def execute(self, name, **kw):
        self.calls.append(name)
        if name == "slow":
            await self.release.wait()
        return {"ok": name}


def _session(backend, **kw):
    kw.setdefault("on_phase", lambda *a: None)
    return OmniSession(backend, **kw)


# ---------------------------------------------------------------- quiet gate

def test_events_wait_for_quiet_and_bundle_by_priority():
    async def go():
        be = StubOmniBackend()
        sess = _session(be, quiet_gate=True, quiet_s=0.2)
        counts = []
        sess.on_events = counts.append
        await sess.start()
        sess._agent_speaking = True                      # Omni spricht gerade
        sess.notify("[EVENT] job j1 done", key="job:j1")
        sess.notify("[EVENT] run r2 asks: which file?", priority=2)
        sess.notify("[EVENT] job j1 done (v2)", key="job:j1")   # ersetzt die erste
        await asyncio.sleep(0.8)
        assert be.sent_texts == [] and sess.pending_events == 2  # nie in die eigene Rede hinein
        sess._agent_speaking = False
        sess._update_phase()
        assert await _until(lambda: be.sent_texts)
        assert be.sent_texts == ["[EVENT] run r2 asks: which file?\n[EVENT] job j1 done (v2)"]
        assert sess.pending_events == 0 and counts[-1] == 0
        await sess.stop()
    run(go())


def test_events_wait_while_user_speaks_and_while_tool_runs():
    async def go():
        be = StubOmniBackend()
        sess = _session(be, quiet_gate=True, quiet_s=0.1)
        await sess.start()
        sess._begin_user_speech()
        sess.notify("[EVENT] x")
        await asyncio.sleep(0.5)
        assert be.sent_texts == []
        sess._speaking = False
        sess._thinking = False
        sess._tools_inflight = 1
        sess._update_phase()
        await asyncio.sleep(0.5)
        assert be.sent_texts == []
        sess._tools_inflight = 0
        sess._quiet_since = time.monotonic()
        assert await _until(lambda: be.sent_texts == ["[EVENT] x"])
        await sess.stop()
    run(go())


def test_without_quiet_gate_notify_sends_immediately():
    async def go():
        be = StubOmniBackend()
        sess = _session(be)
        await sess.start()
        sess.notify("hi")
        assert await _until(lambda: be.sent_texts == ["hi"])
        await sess.stop()
    run(go())


# ---------------------------------------------------------------- async tools

def test_async_tools_keep_event_loop_live():
    async def go():
        be = StubOmniBackend()
        tools = SlowTools()
        sess = _session(be, tools=tools, async_tools=True)
        texts = []
        sess.on_text = texts.append
        await sess.start()
        be.queue(OmniEvent.call("slow", {}, call_id="c1"), OmniEvent.text_chunk("still here"))
        assert await _until(lambda: texts == ["still here"])   # Event-Loop blockiert nicht
        assert sess._tools_inflight == 1 and be.tool_results == []
        tools.release.set()
        assert await _until(lambda: be.tool_results)
        assert be.tool_results[0][0] == "c1" and json.loads(be.tool_results[0][1]) == {"ok": "slow"}
        assert sess._tools_inflight == 0
        await sess.stop()
    run(go())


# ---------------------------------------------------------------- reconnect

def _factory(made):
    def make():
        b = StubOmniBackend()
        made.append(b)
        return b
    return make


def test_error_event_reconnects_and_reseeds():
    async def go():
        made = []
        be = StubOmniBackend()
        sess = _session(be, backend_factory=_factory(made), context_provider=lambda: "WM-CTX")
        await sess.start()
        be.queue(OmniEvent.error("gemini recv: boom"))
        assert await _until(lambda: made and made[-1].started)
        assert sess.backend is made[-1] and be.stopped and sess._reconnects == 1
        made[-1].queue(OmniEvent.turn_end())                   # ein Zug klappt -> Budget zurueck
        assert await _until(lambda: sess._reconnects == 0)
        await sess.stop()
    run(go())


def test_stream_end_reconnects_and_gives_up_after_max():
    async def go():
        made = []
        be = StubOmniBackend()
        sess = _session(be, backend_factory=_factory(made), max_reconnects=2)
        await sess.start()
        be.queue(OmniEvent.error("x"))
        assert await _until(lambda: len(made) == 1 and made[0].started)
        made[0].queue(OmniEvent.error("x"))
        assert await _until(lambda: len(made) == 2 and made[1].started, 5)
        made[1].queue(OmniEvent.error("x"))
        assert await _until(lambda: sess.failed == "x")
        await asyncio.sleep(0.3)
        assert len(made) == 2                                  # aufgegeben, keine Schleife
        await sess.stop()
    run(go())


def test_go_away_waits_until_quiet():
    async def go():
        made = []
        be = StubOmniBackend()
        sess = _session(be, backend_factory=_factory(made), quiet_s=0.1)
        await sess.start()
        sess._agent_speaking = True
        be.queue(OmniEvent.error("gemini goAway", go_away=True))
        await asyncio.sleep(0.5)
        assert made == []                                      # nicht mitten in der Antwort
        sess._agent_speaking = False
        sess._update_phase()
        assert await _until(lambda: made and made[0].started)
        await sess.stop()
    run(go())


def test_no_factory_no_reconnect():
    async def go():
        be = StubOmniBackend()
        sess = _session(be)
        await sess.start()
        be.queue(OmniEvent.error("x"))
        await asyncio.sleep(0.3)
        assert sess.backend is be and not sess._restarting
        await sess.stop()
    run(go())


# ---------------------------------------------------------------- stuck + stop

def test_stuck_thinking_is_released():
    async def go():
        be = StubOmniBackend()
        sess = _session(be, stuck_s=0.3)
        await sess.start()
        sess._thinking = True
        sess._last_event_mono = time.monotonic()
        assert await _until(lambda: not sess._thinking, 3)
        await sess.stop()
    run(go())


def test_jobs_survive_stop_when_asked():
    async def go():
        be = StubOmniBackend()
        sess = _session(be, cancel_jobs_on_stop=False)
        await sess.start()
        gate = asyncio.Event()

        async def work():
            await gate.wait()
            return "ok"
        jid = sess.jobs.spawn("agent", "q", work)
        await sess.stop()
        gate.set()
        assert await _until(lambda: sess.jobs.result(jid) == "ok")
    run(go())


# ---------------------------------------------------------------- gemini

def test_gemini_go_away_and_clean_close_become_errors():
    from toolboxv2.mods.isaa.base.audio_io.native.omni_gemini import GeminiLiveBackend

    async def go():
        g = GeminiLiveBackend.__new__(GeminiLiveBackend)
        g._q = asyncio.Queue()
        g._pending_call_ids = {}
        g._closed = False
        g._handle_server_message(json.dumps({"goAway": {"timeLeft": "10s"}}))
        ev = g._q.get_nowait()
        assert ev.type == OmniEventType.ERROR and ev.meta.get("go_away") is True

        class WS:
            def __aiter__(self):
                return self

            async def __anext__(self):
                raise StopAsyncIteration
        g._ws = WS()
        await g._recv_loop()
        ev = g._q.get_nowait()
        assert ev.type == OmniEventType.ERROR and "closed" in ev.text and not ev.meta.get("go_away")
    run(go())
