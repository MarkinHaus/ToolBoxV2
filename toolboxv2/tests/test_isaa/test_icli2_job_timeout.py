# -*- coding: utf-8 -*-
"""
icli2: ein Job-Timeout muss den Lauf wirklich beenden (B9).

JobScheduler._fire_job umschliesst den Callback mit asyncio.wait_for. In icli2 ist der
Callback Engine.spawn(), das nur auf run.result wartet. Der Timeout cancelt dieses
Future, der eigentliche Lauf (run.task -> backend.stream -> a_stream) laeuft weiter:
der Job-Viewer zeigt 'timeout', der Agent arbeitet weiter und haelt die Session.

ROT vor dem Fix, GRUEN nach F6 (spawn cancelt run.task bei CancelledError).

Run:
    pytest toolboxv2/tests/test_isaa/test_icli2_job_timeout.py -v
"""
from __future__ import annotations

import asyncio
import unittest
from unittest.mock import AsyncMock

from toolboxv2.mods.isaa.extras.icli2.engine import Engine


class _Backend:
    """Minimales Backend: der Lauf haengt, bis er gecancelt wird."""

    def __init__(self):
        self.started = asyncio.Event()
        self.stream_closed = False
        self.stop = AsyncMock()

    async def stream(self, agent, session, query):
        self.started.set()
        try:
            await asyncio.sleep(3600)
            yield {"type": "final_answer", "answer": "nie"}
        finally:
            self.stream_closed = True

    def tool_meta(self, name, result):
        return ""


def _engine(backend) -> Engine:
    eng = Engine(backend)                      # Thread wird nicht gestartet
    eng._loop = asyncio.get_running_loop()     # spawn/_start laufen im Test-Loop
    done = eng._loop.create_future()
    done.set_result(None)
    eng._boot_task = done                      # Boot gilt als abgeschlossen
    return eng


class TestIcli2JobTimeout(unittest.IsolatedAsyncioTestCase):

    async def test_b9_timeout_cancels_the_running_job(self):
        backend = _Backend()
        eng = _engine(backend)

        with self.assertRaises((asyncio.TimeoutError, TimeoutError)):
            await asyncio.wait_for(eng.spawn("self", "job-report", "report: q", kind="job"), timeout=0.2)
        self.assertTrue(backend.started.is_set(), "Vorbedingung: Lauf wurde gestartet")
        for _ in range(20):                    # dem Lauf Zeit zum Aufraeumen geben
            await asyncio.sleep(0.01)

        live = [r for r in eng._runs.values() if r.task and not r.task.done()]
        self.assertEqual(live, [], "B9: Job ist laut Scheduler 'timeout', der Lauf laeuft aber weiter")
        self.assertTrue(backend.stream_closed, "B9: Agent-Stream wurde nach dem Timeout nicht beendet")
        backend.stop.assert_awaited()          # -> cancel_execution: Registry wird aufgeraeumt

    async def test_normal_job_result_is_returned(self):
        """Gruen vor und nach dem Fix: spawn liefert die Antwort eines regulaeren Laufs."""

        class _Quick(_Backend):
            async def stream(self, agent, session, query):
                yield {"type": "final_answer", "answer": "fertig"}

        eng = _engine(_Quick())
        self.assertEqual(await asyncio.wait_for(eng.spawn("self", "job-x", "q", kind="job"), 2), "fertig")


if __name__ == "__main__":
    unittest.main()
