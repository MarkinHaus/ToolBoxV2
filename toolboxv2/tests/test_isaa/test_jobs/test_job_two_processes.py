"""icli and the web UI use the same jobs file at the same time: each job fires once, no change gets lost."""
import asyncio
import tempfile
import unittest
from pathlib import Path

from toolboxv2.mods.isaa.extras.jobs.job_manager import JobDefinition, JobScheduler, TriggerConfig


def job(name, trigger="on_interval", **kw):
    if trigger == "on_interval":
        kw.setdefault("interval_seconds", 3600)
    return JobDefinition(job_id=name, name=name, agent_name="self", query="q", trigger=TriggerConfig(trigger, **kw))


class TwoProcesses(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.file, self.runs = Path(tmp.name) / "jobs.json", []

    def scheduler(self, who):
        async def fire(j):
            self.runs.append((who, j.job_id))
            await asyncio.sleep(0.02)
        return JobScheduler(self.file, fire)

    async def settle(self, *schedulers):
        """One tick of each, then all runs to their end."""
        for s in schedulers:
            await s._tick()
        while not all(t.done() for t in asyncio.all_tasks()
                                                             if t.get_coro().__name__ == "_fire_job"):
            await asyncio.sleep(0.01)

    async def pair(self):
        a, b = self.scheduler("a"), self.scheduler("b")
        for s in (a, b):
            await s.start()
            s._tick_task.cancel()                       # the test ticks itself
        return a, b

    async def test_a_due_job_fires_in_one_process_only(self):
        self.scheduler("x").add_job(job("j"))
        a, b = await self.pair()
        await self.settle(b, a, b)
        self.assertEqual(self.runs, [("a", "j")])
        await self.settle(b)
        self.assertEqual((b.get_job("j").run_count, b.get_job("j").last_result), (1, "completed"))

    async def test_the_other_one_takes_over_without_repeating(self):
        for j in (job("j"), job("boot", "on_system_boot")):
            self.scheduler("x").add_job(j)
        a, b = await self.pair()
        await self.settle(a, b)
        await a.stop()
        await self.settle(b)
        self.assertEqual(sorted(self.runs), [("a", "boot"), ("a", "j")])
        b.add_job(job("new"))
        await self.settle(b)
        self.assertEqual(self.runs[-1], ("b", "new"))

    async def test_changes_of_both_are_kept(self):
        a, b = await self.pair()
        a.add_job(job("from_a"))
        b.add_job(job("from_b"))                        # b has not ticked since: its own list is old
        self.assertTrue(a.pause_job("from_b"))
        self.assertTrue(b.remove_job("from_a"))
        await self.settle(a, b)
        for s in (a, b, self.scheduler("fresh")):
            self.assertEqual([(j.job_id, j.status) for j in s.list_jobs()], [("from_b", "paused")])
        self.assertEqual(self.runs, [])

    async def test_a_job_removed_or_paused_elsewhere_while_it_runs(self):
        a, b = await self.pair()
        a.add_job(job("gone")), a.add_job(job("held"))
        await a._tick()
        await asyncio.sleep(0)
        self.assertEqual(a._firing, {"gone", "held"})
        b.remove_job("gone"), b.pause_job("held")
        await self.settle()                             # both end before a looks at the file again
        left = self.scheduler("fresh").list_jobs()
        self.assertEqual([(j.job_id, j.status, j.run_count, j.last_result) for j in left],
                         [("held", "paused", 1, "completed")])

    async def test_the_result_of_a_run_beats_an_older_file(self):
        a, b = await self.pair()
        a.add_job(job("held"))
        await a._tick()
        await asyncio.sleep(0)
        b.pause_job("held")
        await self.settle()
        held, = self.scheduler("fresh").list_jobs()
        self.assertEqual((held.status, held.run_count, held.last_result), ("paused", 1, "completed"))

    async def test_triggers_of_one_process_fire_there(self):
        a, b = await self.pair()
        a.add_job(job("cli", "on_cli_start"))
        await self.settle(b)
        await b.fire_lifecycle("on_cli_start")
        await self.settle(a, b)
        self.assertEqual(self.runs, [("b", "cli")])

    async def test_missed_jobs_only_where_they_fire(self):
        self.scheduler("x").add_job(job("late"))
        a, b = await self.pair()
        self.assertEqual((await b.fire_missed_jobs(), await a.fire_missed_jobs()), (0, 1))
        await self.settle()


if __name__ == "__main__":
    unittest.main()
