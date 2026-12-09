# -*- coding: utf-8 -*-
"""Omni-Spur der icli2 (omni_track): Uebergabe rein (RUN SUMMARYs + inkrementelle Zusammenfassung, gecacht),
Uebergabe raus (rev-NNNN.md + eine Nachricht), Lauf-Ereignisse. Unit-Teil mit Ersatz-Sessions, Betriebsteil
mit echter isaa (gemeinsames VFS, Datei aus der Kind-Session in der Chat-Session sichtbar)."""
import asyncio
import json
import os
import sys

from test_icli2_voice_omni import FakeAgent
from toolboxv2.mods.isaa.extras.icli2.omni_track import (
    TAIL, OmniTrack, child_id, omni_prompt, rev_dir, run_event)


def run(coro):
    return asyncio.new_event_loop().run_until_complete(coro)


def test_names():
    assert child_id("s") == "s__omni" and child_id("s__omni") == "s__omni"
    assert rev_dir("my agent", "a/b") == "/global/.memory/omni/my_agent/a_b"
    assert "Always answer in English" in omni_prompt("a", "s", "English")


def test_history_summary_is_incremental_and_cached():
    agent = FakeAgent()
    calls = []

    async def summ(system, user):
        calls.append(user)
        return f"S{len(calls)}"

    async def go():
        parent = await agent.session_manager.get_or_create("s")
        parent.history = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}"} for i in range(20)]
        t = OmniTrack(agent, "a", "s", summarize=summ)
        ctx1 = await t.open()
        ctx_again = await OmniTrack(agent, "a", "s", summarize=summ).open()     # nichts Neues: Cache
        parent.history += [{"role": "user", "content": "neu"}, {"role": "assistant", "content": "neu2"}]
        ctx2 = await OmniTrack(agent, "a", "s", summarize=summ).open()
        return ctx1, ctx_again, ctx2
    ctx1, ctx_again, ctx2 = run(go())
    assert "Session summary:\nS1" in ctx1 and ctx_again == ctx1 and len(calls) == 2
    assert "Previous summary:\nS1" in calls[1] and "m14" in calls[1] and "m13" not in calls[1]   # nur Neues
    assert "Session summary:\nS2" in ctx2 and f"- user: neu" in ctx2       # Schwanz woertlich
    assert TAIL == 6


def test_close_without_activity_writes_nothing():
    agent = FakeAgent()

    async def go():
        t = OmniTrack(agent, "a", "s", summarize=lambda *a: asyncio.sleep(0, "x"))
        await t.open()
        return await t.close(), (await agent.session_manager.get_or_create("s")).history
    assert run(go()) == ("", [])


def test_run_event_rules():
    assert run_event({"status": "done", "answer": "ok."}) is None
    assert run_event({"status": "done", "answer": "Welche?", "run": "r1", "session": "s"})[0] == 2
    prio, text = run_event({"status": "limit", "answer": "teil", "run": "r2"}, jobs_by_run={"r2": "j7"})
    assert prio == 2 and text.startswith("[EVENT] job j7 stopped at its step limit") and "teil" in text
    assert "paused" in run_event({"status": "paused", "run": "r3"})[1]


def test_betrieb_shared_vfs_and_handover():
    """Echte isaa: Kind-Session teilt das VFS, ein Lauf dort schreibt eine Datei, die Chat-Session sieht sie;
    Uebergabe landet als rev-0001.md im globalen Speicher und als Nachricht in der Chat-Session."""
    sys.path.insert(0, os.path.dirname(__file__))
    from icli2_betrieb import Betrieb, call_query

    async def opened(b):
        ag = await b.backend.isaa.get_agent("self")

        async def summ(system, user):
            return "SUM"
        t = OmniTrack(ag, "self", "default", summarize=summ)
        await t.open()
        sm = ag.session_manager
        return t, sm.get("default").vfs is sm.get("default__omni").vfs

    async def closed(b, t):
        t.said("user", "leg notes an")
        t.job_started("j1", "GOAL: /from_child.md")
        t.job_done("j1", "done", "ok")
        path = await t.close()
        ag = await b.backend.isaa.get_agent("self")
        p = ag.session_manager.get("default")
        return path, p.vfs.read(path), p.vfs.read("/from_child.md"), p.get_history()[-1]["content"]

    with Betrieb() as b:
        b.ready()
        b.chat("self", "default", "hallo", "t0")
        t, shared = b.call(opened(b), 120)
        assert shared and "RUN SUMMARY" in t.context
        end = b.chat("self", "default__omni",
                     call_query("vfs_shell", reason="t", command="write /from_child.md 'aus der Spur'"), "t1")
        assert end["status"] == "done"
        path, rev, child_file, note = b.call(closed(b, t), 120)
    assert path == "/global/.memory/omni/self/default/rev-0001.md" and rev["success"]
    assert "leg notes an" in rev["content"] and "j1" in rev["content"]
    assert child_file == {"success": True, "content": "aus der Spur"}
    assert note.startswith("OMNI HANDOVER [rev-0001]: SUM") and path in note
