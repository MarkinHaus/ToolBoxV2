"""What the check against the real server found (OODA9): each test failed before its fix."""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from toolboxv2.mods.isaa.base.Agent.flow_agent import MockRouter
from toolboxv2.mods.isaa.base.Agent.sub_agent import SubAgentStatus, stored_sub_agents
from toolboxv2.mods.isaa.extras.jobs.job_live_state import JobLiveEntry, JobLiveStateReader, JobLiveStateWriter
from toolboxv2.mods.isaa.extras.jobs.job_manager import JobDefinition, JobScheduler, TriggerConfig
from toolboxv2.mods.isaa.ui.routes import vfs as vfs_routes
from toolboxv2.mods.isaa.ui.tests.test_job_routes import JobCase
from toolboxv2.mods.isaa.ui.tests.test_run_control import App, Base, fin, request, shell, tc


class Runs(Base):

    async def test_a_pause_during_the_last_model_call_leaves_nothing_to_resume(self):
        self.router.steps = [self.during(lambda: self.bridge.pause(self.chat), fin("ANTWORT"))]
        await self.say("frage")
        await self.engine.wait_all_pending_finalizes()

        self.assertEqual(["ANTWORT"], [f["answer"] for f in self.frames("final_answer")])
        self.assertIsNone(self.bridge.resumable(self.chat))
        self.assertFalse([p for p in self.agent.obs.get_interrupted_runs()] if self.agent.obs else [])

    async def test_a_hint_before_a_cancel_reaches_the_next_message(self):
        async def hint_and_cancel():
            await self.bridge.steer(self.chat, "HINWEIS")
            asyncio.get_running_loop().call_soon(self.bridge._running[self.chat].task.cancel)
            await asyncio.sleep(5)
        self.router.steps = [self.during(hint_and_cancel, fin("nie"))]
        await self.say("arbeite")
        self.assertEqual("cancelled", self.frames("cancelled")[0]["type"])

        self.router.steps = [shell("echo x"), fin("ok")]
        await self.say("weiter")
        self.assertIn("HINWEIS", str(self.router.seen[1:]))

    async def test_a_crash_of_the_run_is_shown_and_can_go_on(self):
        with mock.patch.object(type(self.engine), "_get_tool_definitions", side_effect=RuntimeError("KAPUTT")):
            await self.say("arbeite")
        errors = self.frames("error")
        self.assertEqual(1, len(errors))
        self.assertIn("KAPUTT", errors[0]["error"])
        self.assertEqual("error", self.bridge.resumable(self.chat)["reason"])

        self.router.steps = [fin("doch noch")]
        self.assertTrue(await self.bridge.resume(self.chat))
        await self.idle()
        self.assertEqual("doch noch", self.frames("final_answer")[-1]["answer"])
        self.assertEqual(1, len(self.frames("error")))
        self.assertIsNone(self.bridge.resumable(self.chat))

    async def test_a_rolled_back_sub_agent_cannot_go_on(self):
        self.router.steps = [tc("spawn_sub_agent", task="kind", output_dir="/sub/a", wait=True, max_iterations=1),
                             shell("echo x"), fin("fertig")]
        await self.say("arbeite")
        manager = self.engine._sub_managers[self.chat]
        subs = (await self.get_live())["sub_agents"]
        self.assertEqual([True], [s["resumable"] for s in subs], subs)

        await self.bridge.rollback(self.chat, self.frames("iteration_start")[0]["step_id"])

        self.assertEqual([False], [s["resumable"] for s in (await self.get_live())["sub_agents"]])
        self.assertEqual({}, manager._sub_agents)

    async def test_the_limit_of_a_sub_agent_grows_with_its_engine(self):
        self.router.steps = [tc("spawn_sub_agent", task="kind", output_dir="/sub/a", wait=True, max_iterations=2),
                             tc("think", thought="a"), tc("think", thought="b"), tc("think", thought="c"),
                             fin("kind fertig"), fin("fertig")]
        await self.say("arbeite")
        sub = (await self.get_live())["sub_agents"][0]
        self.assertGreater(sub["iterations_used"], 2, sub)
        self.assertLessEqual(sub["iterations_used"], sub["max_iterations"])

    async def test_an_upload_lands_in_the_vfs_and_never_replaces_another(self):
        await self.say("hallo")
        app, tmp = App(), tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        uploads = SimpleNamespace(temp_dir=Path(tmp.name) / "up", register_upload=lambda **kw: SimpleNamespace(
            filename=kw["filename"], upload_id="u1"))
        vfs_routes.register(app, {"isaa": self.isaa, "store": self.store, "bridge": self.bridge, "uploads": uploads})
        upload = app.routes["POST", "/api/vfs/upload"]
        for text, name in (("eins", "notiz.txt"), ("zwei", "notiz_2.txt"), ("zwei", "notiz_2.txt")):
            sent = SimpleNamespace(filename="../../notiz.txt", content_type="text/plain", read=text.encode)
            answer = await upload(SimpleNamespace(form_data={"session_id": self.chat}, files={"file": sent}))
            self.assertEqual("/uploads/" + name, answer["vfs_path"])
            self.assertEqual(text, self.session().vfs.read("/uploads/" + name)["content"])
        self.assertEqual("eins", self.session().vfs.read("/uploads/notiz.txt")["content"])
        self.assertEqual(["notiz.txt"], [p.name for p in Path(tmp.name).rglob("*") if p.is_file()])
        self.assertEqual((400, {"error": "file required"}),
                         await upload(SimpleNamespace(form_data={"session_id": self.chat}, files={})))

    async def test_a_job_shows_its_steps_and_a_failed_model_call_fails_it(self):
        from toolboxv2.mods.isaa.module import Tools
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        tools = SimpleNamespace(get_agent=self.isaa.get_agent)
        scheduler = tools.job_scheduler = JobScheduler(
            Path(tmp.name) / "jobs.json", lambda job: Tools._fire_job_callback(tools, job))
        seen = []

        async def slow():
            await asyncio.sleep(1.3)
            seen.append(JobLiveStateReader(Path(tmp.name) / "jobs.live.json").read()["j1"])
        job = JobDefinition(job_id="j1", name="j", agent_name=self.name, query="tu was",
                            trigger=TriggerConfig(trigger_type="on_interval", interval_seconds=999))
        scheduler._jobs["j1"] = job
        steps, summary = [shell("echo x"), self.during(slow, fin("ok"))], self.router.complete

        async def complete(**kw):  # jobs do not stream
            if not steps:
                return await summary(**kw)
            step = steps.pop(0)
            self.router.queue.append(await step() if callable(step) else step)
            return await MockRouter.complete(self.router, **kw)
        self.router.complete = complete
        await scheduler._fire_job(job)
        self.assertEqual("completed", job.last_result)
        self.assertGreaterEqual(seen[0].iteration, 1)
        self.assertIn("vfs_shell", seen[0].tool_calls)
        self.assertGreater(seen[0].context_used, 0)

        async def broken(**kw):
            raise RuntimeError("HTTP 400")
        with mock.patch.object(self.agent, "a_run_llm_completion", broken):
            await scheduler._fire_job(job)
        self.assertEqual(("failed", 1), (job.last_result, job.fail_count))


class Stored(unittest.TestCase):

    def test_no_sub_agent_of_an_older_process_can_go_on(self):
        with tempfile.TemporaryDirectory() as tmp:
            for sub_id, status in (("a", "running"), ("b", SubAgentStatus.MAX_ITERATIONS.value), ("c", "paused")):
                (Path(tmp) / sub_id).mkdir()
                (Path(tmp) / sub_id / "meta.json").write_text(
                    json.dumps({"id": sub_id, "status": status, "resumable": True}))
            found = stored_sub_agents(Path(tmp), ["a", "b", "c"])
        self.assertEqual([("lost", False), ("max_iterations", False), ("paused", False)],
                         [(m["status"], m["resumable"]) for m in found])


class StopFromAnotherLoop(unittest.TestCase):

    def scheduler(self, tmp, loop):
        async def fire(job):
            return "ok"
        made = JobScheduler(Path(tmp) / "jobs.json", fire)
        asyncio.run_coroutine_threadsafe(made.start(), loop).result(5)
        return made

    def test_stop(self):
        """The server stops isaa on another loop than the one of the chats, alive or already over."""
        for alive in (True, False):
            with self.subTest(alive=alive), tempfile.TemporaryDirectory() as tmp:
                loop = asyncio.new_event_loop()
                thread = threading.Thread(target=loop.run_forever, daemon=True)
                thread.start()
                scheduler = self.scheduler(tmp, loop)
                if not alive:
                    loop.call_soon_threadsafe(loop.stop)
                    thread.join(5)
                asyncio.run(scheduler.stop())
                self.assertFalse(scheduler._running)
                self.assertIsNone(scheduler._tick_lock)
                if alive:
                    loop.call_soon_threadsafe(loop.stop)
                    thread.join(5)

    def test_a_failing_stop_does_not_keep_the_config_from_being_saved(self):
        from toolboxv2.mods.isaa import module

        async def broken():
            raise RuntimeError("kaputt")
        saved = []
        stub = SimpleNamespace(
            job_scheduler=SimpleNamespace(stop=broken), config={"agents-name-list": ["self"]}, keys={"Config": "k"},
            save_to_mem_sync=lambda: None, file_handler=SimpleNamespace(
                add_to_save_file_handler=lambda key, value: saved.append(json.loads(value)),
                save_file_handler=lambda: saved.append("written")))
        with mock.patch.object(module, "cleanup_sessions"):
            asyncio.run(module.Tools.on_exit(stub))
        self.assertEqual([{"agents-name-list": ["self"]}, "written"], saved)


class TwoProcesses(JobCase):

    def other_process(self, job_id):
        """An entry of a living process that is not this one."""
        child = subprocess.Popen([sys.executable, "-I", "-c", "input()"], stdin=subprocess.PIPE)
        self.addCleanup(child.stdin.close)
        self.addCleanup(child.wait)
        self.addCleanup(child.kill)
        file = self.scheduler.jobs_file.with_suffix(".live.json")
        file.write_text(json.dumps({job_id: JobLiveEntry(job_id, status="running", pid=child.pid).to_dict()}))
        return child, file

    def test_a_job_that_runs_elsewhere_is_not_started_again(self):
        job_id = self.create()["job_id"]
        child, _ = self.other_process(job_id)
        self.assertEqual((409, {"error": "already_running"}), self.act(job_id, "fire"))
        asyncio.run(self.scheduler._fire_job(self.scheduler.get_job(job_id)))
        self.assertEqual([], self.fired)
        child.kill()
        child.wait()
        asyncio.run(self.scheduler._fire_job(self.scheduler.get_job(job_id)))
        self.assertEqual(1, len(self.fired), "a killed process does not block its job")

    def test_both_processes_are_in_the_live_file(self):
        _, file = self.other_process("theirs")
        writer = JobLiveStateWriter(file)
        writer.start("mine", "n", "self", "q")
        self.assertEqual({"mine", "theirs"}, set(JobLiveStateReader(file).read()))
        writer.finish("mine")
        self.assertEqual({"theirs"}, set(JobLiveStateReader(file).read()))
        self.assertNotEqual(os.getpid(), JobLiveStateReader(file).read()["theirs"].pid)


del Base, JobCase  # else their module's cases would be collected here too


if __name__ == "__main__":
    unittest.main()
