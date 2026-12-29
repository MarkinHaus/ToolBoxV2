"""Job routes against a real JobScheduler in a temp folder."""
from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
import tempfile
import threading
import time
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from toolboxv2.mods.isaa.extras.jobs.job_live_state import JobLiveStateWriter
from toolboxv2.mods.isaa.extras.jobs.job_manager import JobScheduler
from toolboxv2.mods.isaa.ui.routes import jobs, running

HAS_CRONITER = importlib.util.find_spec("croniter") is not None


class FakeApp:
    def __init__(self):
        self.routes = {}

    def __getattr__(self, method):
        def decorator(path):
            def keep(fn):
                self.routes[(method, path)] = fn
                return fn
            return keep
        return decorator


def _req(body):
    return SimpleNamespace(json_data=body)


def _body(**kw):
    return {"name": "n", "agent_name": "self", "query": "q",
            "trigger_type": "on_interval", "interval_seconds": 3600, **kw}


class JobCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.file = Path(tmp.name) / "jobs.json"
        self.fired = []
        self.fired_event = threading.Event()
        self.release = threading.Event()
        self.release.set()
        self.scheduler = JobScheduler(self.file, self._callback)
        self.isaa = SimpleNamespace(job_scheduler=self.scheduler, config={"agents-name-list": ["coder"]})
        self.app = FakeApp()
        jobs.register(self.app, {"isaa": self.isaa})

    async def _callback(self, job):
        self.fired.append((job.job_id, asyncio.get_running_loop()))
        self.fired_event.set()
        while not self.release.is_set():
            await asyncio.sleep(0.01)
        return "ok"

    def call(self, method, path, *args, **kw):
        return asyncio.run(self.app.routes[(method, path)](*args, **kw))

    def create(self, **kw):
        return self.call("post", "/api/jobs", _req(_body(**kw)))

    def act(self, job_id, action):
        return self.call("post", "/api/jobs/{job_id}/{action}", job_id=job_id, action=action)

    def delete(self, job_id):
        return self.call("delete", "/api/jobs/{job_id}", job_id=job_id)

    def listed(self):
        return self.call("get", "/api/jobs")

    def stored(self):
        return json.loads(self.file.read_text(encoding="utf-8")) if self.file.exists() else []


class StoppedSchedulerTest(JobCase):
    def test_create_pause_resume_delete_persist(self):
        job_id = self.create()["job_id"]
        self.assertEqual([j["job_id"] for j in self.stored()], [job_id])
        self.assertEqual(self.act(job_id, "pause"), {"ok": True})
        self.assertEqual(self.stored()[0]["status"], "paused")
        self.assertEqual(self.act(job_id, "pause"), (409, {"error": "not_active"}))
        self.assertEqual(self.act(job_id, "resume"), {"ok": True})
        self.assertEqual(self.stored()[0]["status"], "active")
        self.assertEqual(self.act(job_id, "resume"), (409, {"error": "not_paused"}))
        self.assertEqual(self.delete(job_id), {"ok": True})
        self.assertEqual(self.stored(), [])
        self.assertEqual(self.delete(job_id), (404, {"error": "no_such_job"}))

    def test_fire_says_stopped(self):
        job_id = self.create()["job_id"]
        self.assertEqual(self.act(job_id, "fire"), (409, {"error": "scheduler_stopped"}))
        self.assertEqual(self.fired, [])

    def test_unknown_job_and_action(self):
        self.assertEqual(self.act("nope", "pause"), (404, {"error": "no_such_job"}))
        self.assertEqual(self.act(self.create()["job_id"], "explode"), (404, {"error": "unknown_action"}))

    def test_no_scheduler(self):
        self.isaa.job_scheduler = None
        self.assertEqual(self.listed(), [])
        self.assertEqual(self.create(), (503, {"error": "no_scheduler"}))
        self.assertEqual(self.act("x", "fire"), (503, {"error": "no_scheduler"}))
        self.assertEqual(self.delete("x"), (503, {"error": "no_scheduler"}))


class ValidationTest(JobCase):
    def assertRejected(self, code, **kw):
        self.assertEqual(self.create(**kw), (400, {"error": code}), kw)
        self.assertEqual(self.stored(), [])

    def test_required_fields_and_agent(self):
        self.assertRejected("name_required", name="  ")
        self.assertRejected("agent_required", agent_name=None)
        self.assertRejected("query_required", query="")
        self.assertRejected("unknown_agent", agent_name="ghost")
        self.assertIn("job_id", self.create(agent_name="coder"))

    def test_trigger_values(self):
        self.assertRejected("unknown_trigger_type", trigger_type="on_full_moon")
        for bad in (None, 0, "60", True, 1.5):
            self.assertRejected("invalid_interval", interval_seconds=bad)
        self.assertRejected("invalid_datetime", trigger_type="on_time", at_datetime="tomorrow")
        self.assertRejected("datetime_in_past", trigger_type="on_time", at_datetime="2001-01-01T00:00:00+00:00")
        self.assertRejected("invalid_watch_job_id", trigger_type="on_job_completed")
        self.assertRejected("invalid_watch_path", trigger_type="on_file_changed")
        self.assertRejected("invalid_timeout", timeout_seconds=0)

    def test_body_not_an_object(self):
        self.assertEqual(self.call("post", "/api/jobs", _req(None)), (400, {"error": "invalid_body"}))

    def test_cron_without_croniter(self):
        with mock.patch.dict(sys.modules, {"croniter": None}):
            self.assertRejected("cron_unavailable", trigger_type="on_cron", cron_expression="0 3 * * *")

    @unittest.skipUnless(HAS_CRONITER, "croniter not installed")
    def test_cron(self):
        self.assertRejected("invalid_cron", trigger_type="on_cron", cron_expression="every day")
        self.create(trigger_type="on_cron", cron_expression="0 3 * * *")
        job = self.listed()[0]
        self.assertGreaterEqual(job["next_run_at"], time.time() - 5)
        self.assertLess(job["next_run_at"], time.time() + 2 * 86400)


class ListTest(JobCase):
    def test_fields_and_times(self):
        at = (datetime.now(timezone.utc) + timedelta(days=1)).replace(microsecond=0)
        once = self.create(name="once", trigger_type="on_time", at_datetime=at.isoformat())["job_id"]
        every = self.create(name="every", interval_seconds=600)["job_id"]
        boot = self.create(name="boot", trigger_type="on_system_boot")["job_id"]
        ran = self.scheduler.get_job(every)
        ran.last_run_at = datetime.now(timezone.utc).isoformat()
        ran._last_fired_ts = time.time()
        items = {j["job_id"]: j for j in self.listed()}
        self.assertEqual(items[once]["next_run_at"], at.timestamp())
        self.assertAlmostEqual(items[every]["next_run_at"], time.time() + 600, delta=5)
        self.assertAlmostEqual(items[every]["last_run_at"], time.time(), delta=5)
        self.assertIsNone(items[boot]["next_run_at"])
        self.assertIsNone(items[boot]["last_run_at"])
        self.assertIsNone(items[boot]["live"])
        self.assertFalse(items[boot]["is_running"])
        self.assertEqual(items[once]["trigger_label"], "in 23h")
        self.assertEqual(items[every]["trigger"], {"trigger_type": "on_interval", "interval_seconds": 600})
        self.assertEqual(
            set(items[boot]),
            {"job_id", "name", "agent_name", "query", "status", "trigger", "trigger_label", "next_run_at",
             "last_run_at", "last_result", "run_count", "fail_count", "timeout_seconds", "session_id",
             "is_running", "live"})
        self.act(every, "pause")
        self.assertIsNone({j["job_id"]: j for j in self.listed()}[every]["next_run_at"])

    def _write_live(self, job_id):
        writer = JobLiveStateWriter(self.file.with_suffix(".live.json"))
        writer.start(job_id, "n", "self", "q")
        writer.update_iteration(job_id, 3, tool="vfs_read", thought="hm", context_used=500, context_max=1000)

    def test_live(self):
        job_id = self.create()["job_id"]
        self._write_live(job_id)
        item = self.listed()[0]
        self.assertTrue(item["is_running"])
        live = item["live"]
        self.assertAlmostEqual(live.pop("started_at"), time.time(), delta=5)
        self.assertEqual(live, {"iteration": 3, "last_thought": "hm", "context_pct": 50.0,
                                "tool_calls": ["vfs_read"]})

    def test_running_route(self):
        self._write_live("job_1")
        app = FakeApp()
        chats = [SimpleNamespace(chat_id="c", agent_name="a", run_id="r", current_iter=2, started_at=5.0),
                 SimpleNamespace(chat_id="d", agent_name="a", run_id="r", current_iter=0, started_at=6.0)]
        running.register(app, {"isaa": self.isaa, "store": SimpleNamespace(get_meta=lambda c: None),
                               "bridge": SimpleNamespace(
                                   running=lambda: chats, live=lambda c: {"context_pct": 12.5, "thought": "t", "phase": "tool"}
                                   if c == "c" else None)})
        with_live, without, job = asyncio.run(app.routes[("get", "/api/running")]())
        self.assertEqual((with_live["context_pct"], with_live["last_thought"], with_live["phase"]),
                         (12.5, "t", "tool"))
        self.assertEqual((without["context_pct"], without["last_thought"], without["phase"]), (0.0, "", ""))
        self.assertEqual(job["kind"], "job")
        self.assertAlmostEqual(job["started_at"], time.time(), delta=5)

    def test_broken_time_is_null(self):
        for bad in ("", "nonsense", None):
            self.assertIsNone(running.epoch(bad))
        self.assertEqual(running.epoch("1970-01-01T00:00:10"), 10.0)


class OtherLoopTest(JobCase):
    """The scheduler runs on its own thread and loop, the handlers on another one."""

    def setUp(self):
        super().setUp()
        self.loop = asyncio.new_event_loop()
        thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        thread.start()
        self.seen = []
        self.seen_event = threading.Event()
        case = self

        class Recorder:
            async def setup(self, job, scheduler):
                case.seen.append(("setup", asyncio.get_running_loop()))
                case.seen_event.set()

            async def evaluate(self, job):
                return False

            async def teardown(self, job):
                case.seen.append(("teardown", asyncio.get_running_loop()))
                case.seen_event.set()

        self.scheduler.trigger_registry.register("on_interval", Recorder())
        self._on_scheduler(self.scheduler.start())

        def stop():
            self.release.set()
            self._on_scheduler(self.scheduler.stop())
            self.loop.call_soon_threadsafe(self.loop.stop)
            thread.join(5)
            self.loop.close()

        self.addCleanup(stop)

    def _on_scheduler(self, coro):
        return asyncio.run_coroutine_threadsafe(coro, self.loop).result(5)

    def _wait(self, condition):
        end = time.time() + 5
        while not condition():
            self.assertLess(time.time(), end, "timed out")
            time.sleep(0.01)

    def test_triggers_are_set_up_and_torn_down_on_the_scheduler_loop(self):
        job_id = self.create()["job_id"]
        self.assertTrue(self.seen_event.wait(5))
        self.seen_event.clear()
        self.delete(job_id)
        self.assertTrue(self.seen_event.wait(5))
        self.assertEqual(self.seen, [("setup", self.loop), ("teardown", self.loop)])

    def test_fire_runs_on_the_scheduler_loop_also_when_paused(self):
        job_id = self.create()["job_id"]
        self.act(job_id, "pause")
        self.assertEqual(self.act(job_id, "fire"), {"ok": True})
        self.assertTrue(self.fired_event.wait(5))
        self.assertEqual(self.fired, [(job_id, self.loop)])
        self._wait(lambda: self.stored()[0]["run_count"] == 1 and not self.scheduler._firing)
        self.assertEqual(self.stored()[0]["status"], "paused")

    def test_running_job_refuses_fire_and_delete_leaves_nothing(self):
        job_id = self.create()["job_id"]
        self.release.clear()
        self.act(job_id, "fire")
        self.assertTrue(self.fired_event.wait(5))
        self.assertEqual(self.act(job_id, "fire"), (409, {"error": "already_running"}))
        self.assertEqual(self.delete(job_id), {"ok": True})
        self.release.set()
        self._wait(lambda: not self.scheduler._firing)
        self.assertEqual(self.stored(), [])

    def test_blocked_loop_persists_writes_and_does_not_fire_later(self):
        job_id = self.create()["job_id"]
        unblock = threading.Event()
        self.loop.call_soon_threadsafe(unblock.wait, 5)
        with mock.patch.object(jobs, "LOOP_TIMEOUT", 0.1):
            self.assertEqual(self.act(job_id, "fire"), (409, {"error": "scheduler_stopped"}))
            self.assertEqual(self.act(job_id, "pause"), {"ok": True})
        self.assertEqual(self.stored()[0]["status"], "paused")
        unblock.set()
        self._on_scheduler(asyncio.sleep(0.1))
        self.assertEqual(self.fired, [])


if __name__ == "__main__":
    unittest.main()
