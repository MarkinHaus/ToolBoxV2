"""
Job-Session-Isolation: ein Job darf nie in der Chat-Session laufen.

Hintergrund (siehe toolboxv2/mods/isaa/flowagent_state_machine.html, B7/B8/B10):
  JobDefinition.session_id ist per Default "default" = Chat-Session. module.py und
  der Headless-Runner reichen das unveraendert an agent.a_run durch. Ein Job-Timeout
  hinterlaesst dort einen Ghost-Lauf, und Job und Chat uebernehmen gegenseitig
  ihren Kontext (Auto-Resume / Sidecar).

ROT vor dem Fix, GRUEN nach F5:
  F5  Session-Aufloesung zentral: leer oder "default" -> "job-<name>";
      icli2 /job erbt nicht die aktuelle Chat-Session;
      _fire_job verhindert Doppel-Fire auch bei manuellem fire.

Run:
    pytest toolboxv2/tests/test_isaa/test_jobs/test_job_session_isolation.py -v
"""

from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from toolboxv2.mods.isaa.extras.jobs.job_manager import (
    JobDefinition,
    JobScheduler,
    TriggerConfig,
)

CHAT_SESSIONS = ("default", "work")


def _job(name: str = "report", **kw) -> JobDefinition:
    return JobDefinition(
        job_id=kw.pop("job_id", "j1"),
        name=name,
        agent_name="self",
        query="mach den Report",
        trigger=TriggerConfig(trigger_type="on_interval", interval_seconds=60),
        **kw,
    )


class _Agent:
    def __init__(self):
        self.a_run = AsyncMock(return_value="ok")
        self.a_dream = AsyncMock(return_value={"report": "dream"})


def _session_of(agent: _Agent) -> str:
    agent.a_run.assert_awaited()
    call = agent.a_run.await_args
    return call.kwargs.get("session_id", call.args[1] if len(call.args) > 1 else None)


class TestModuleJobCallbackSession(unittest.IsolatedAsyncioTestCase):
    """module.Tools._fire_job_callback (JobScheduler-Pfad ausserhalb von icli2)."""

    async def _fire(self, job: JobDefinition) -> str:
        from toolboxv2.mods.isaa.module import Tools

        agent = _Agent()
        stub = SimpleNamespace(get_agent=AsyncMock(return_value=agent))
        await Tools._fire_job_callback(stub, job)
        return _session_of(agent)

    async def test_b7_default_job_runs_in_own_session(self):
        session = await self._fire(_job())  # session_id nicht gesetzt -> Default
        self.assertNotIn(session, CHAT_SESSIONS,
                         f"B7: Job laeuft in der Chat-Session '{session}'")
        self.assertTrue(str(session).startswith("job-"),
                        f"B7: erwartet eigene Session job-<name>, bekam '{session}'")

    async def test_b7_explicit_default_is_mapped_to_job_session(self):
        session = await self._fire(_job(session_id="default"))
        self.assertEqual(session, "job-report",
                         "B7: session_id='default' muss wie in icli2 auf job-<name> abgebildet werden")

    async def test_explicit_custom_session_is_kept(self):
        """Gruen vor und nach dem Fix: eine bewusst gesetzte Job-Session bleibt."""
        session = await self._fire(_job(session_id="job-nightly"))
        self.assertEqual(session, "job-nightly")


class TestHeadlessRunnerSession(unittest.IsolatedAsyncioTestCase):
    """Headless-Runner (OS-Autowake) nutzt dieselbe Session-Aufloesung."""

    async def test_b7_headless_job_runs_in_own_session(self):
        from toolboxv2.mods.isaa.extras.jobs import headless_runner

        agent = _Agent()
        isaa = SimpleNamespace(get_agent=AsyncMock(return_value=agent))
        app = SimpleNamespace(get_mod=lambda name: isaa)
        job = _job()
        with tempfile.TemporaryDirectory() as tmp:
            jobs_file = Path(tmp) / "jobs.json"
            jobs_file.write_text(json.dumps([job.to_dict()]), encoding="utf-8")
            with patch("toolboxv2.get_app", return_value=app):
                await headless_runner._run_due_jobs(jobs_file, [job.to_dict()])
        session = _session_of(agent)
        self.assertNotIn(session, CHAT_SESSIONS, f"B7: Headless-Job laeuft in Chat-Session '{session}'")


class TestJobToolsDefaultSession(unittest.IsolatedAsyncioTestCase):
    """Agent-Tool createJob: ohne Angabe darf der Job nicht an 'default' gebunden werden."""

    async def test_b7_job_create_default_is_not_chat_session(self):
        from toolboxv2.mods.isaa.extras.jobs import job_tools

        with tempfile.TemporaryDirectory() as tmp:
            scheduler = JobScheduler(Path(tmp) / "jobs.json", AsyncMock())
            old = job_tools.get_scheduler()
            job_tools.set_scheduler(scheduler)
            try:
                with patch("toolboxv2.mods.isaa.extras.jobs.os_scheduler.autowake_status",
                           return_value="installed", create=True):
                    out = await job_tools.job_create(
                        name="report", agent_name="self", query="q",
                        trigger_type="on_interval", interval_seconds=60)
            finally:
                job_tools.set_scheduler(old)
            self.assertTrue(out.startswith("OK"), out)
            (job,) = scheduler.list_jobs()
        self.assertNotIn(job.session_id, CHAT_SESSIONS,
                         f"B7: createJob bindet den Job an die Chat-Session '{job.session_id}'")


class TestIcli2JobAddSession(unittest.IsolatedAsyncioTestCase):
    """icli2 '/job ...' in Session 'work' darf den Job nicht an 'work' binden."""

    async def test_b7_icli2_job_add_does_not_inherit_chat_session(self):
        from toolboxv2.mods.isaa.extras.icli2.backend import IsaaBackend

        backend = IsaaBackend.__new__(IsaaBackend)
        backend.agent, backend.session = "self", "work"
        backend._jobs = MagicMock()
        await IsaaBackend._do_job_add(backend, "alle 30m report: mach den Report")

        job = backend._jobs.add_job.call_args.args[0]
        self.assertNotEqual(job.session_id, "work",
                            "B7: /job in Session 'work' -> Job laeuft spaeter in der Chat-Session")
        self.assertEqual(backend.job_session(job), "job-report",
                         "B7: icli2 job_session() muss die eigene Job-Session liefern")


class TestNoDoubleFire(unittest.IsolatedAsyncioTestCase):
    """B10: manuelles fire (fireJob-Tool, /job fire) waehrend der Job laeuft -> kein zweiter Lauf."""

    async def test_b10_fire_job_is_idempotent_while_running(self):
        calls = []

        async def _cb(job):
            calls.append(job.job_id)
            await asyncio.sleep(0.2)
            return "ok"

        with tempfile.TemporaryDirectory() as tmp:
            scheduler = JobScheduler(Path(tmp) / "jobs.json", _cb)
            job = _job()
            scheduler.add_job(job)
            await asyncio.gather(scheduler._fire_job(job), scheduler._fire_job(job))

        self.assertEqual(len(calls), 1,
                         f"B10: Job wurde {len(calls)}x parallel gestartet (zweiter Lauf wird Sidecar des ersten)")


if __name__ == "__main__":
    unittest.main()
