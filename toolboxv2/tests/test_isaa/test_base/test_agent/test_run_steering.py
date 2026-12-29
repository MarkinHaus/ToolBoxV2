"""Engine side of run control: steering queue, run history, stopping a single sub-agent, stored sub-agents."""
import asyncio
import os
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

from toolboxv2.mods.isaa.base.Agent import sub_agent as sa
from toolboxv2.mods.isaa.base.Agent.execution_engine import ExecutionContext
from toolboxv2.mods.isaa.base.Agent.flow_agent import FlowAgent
from toolboxv2.tests.test_isaa.test_base.test_agent.test_sub_agents_engines import Base, fin, tc


class Steering(Base, unittest.IsolatedAsyncioTestCase):
    ENGINE = "v3"

    def test_checkpoint_keeps_the_queue_and_old_ones_load(self):
        ctx = ExecutionContext(steering=["a"])
        data = ctx.to_checkpoint()
        self.assertEqual(["a"], ExecutionContext.from_checkpoint(data).steering)
        del data["steering"]
        self.assertEqual([], ExecutionContext.from_checkpoint(data).steering)

    async def test_queued_text_comes_behind_the_answers_of_all_tool_calls(self):
        await self.play([], [])
        ctx = ExecutionContext(session_id="s1", max_iterations=5, steering=["los", "jetzt"])
        ctx.working_history = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "final_answer", "arguments": "{}"}}]},
            {"role": "system", "content": "refused"}]

        _, messages, _ = self.engine._loop_preamble(ctx)

        history = [(m["role"], m.get("content")) for m in ctx.working_history]
        self.assertEqual([("user", "[STEERING] los"), ("user", "[STEERING] jetzt")], history[-2:])
        self.assertEqual("tool", history[2][0], "the open call is answered before the text")
        self.assertEqual([], ctx.steering)
        self.assertIn("[STEERING] los", [m.get("content") for m in messages])

    async def test_sidecar_ping_uses_the_queue(self):
        await self.play([], [])
        ctx = ExecutionContext(session_id="s1", working_history=[])
        self.agent.a_run_llm_completion = AsyncMock(return_value={"content": "", "tool_calls": [
            {"function": {"name": "steering", "arguments": '{"instruction": "anders"}'}}]})

        _, steered = await self.agent._sidecar_ping(ctx, "ping", "s1")

        self.assertEqual((True, ["anders"], []), (steered, ctx.steering, ctx.working_history))

    async def test_steer_needs_a_live_run(self):
        self.assertFalse(self.agent.steer("s1", "x"))
        await self.play([], [])
        self.assertFalse(self.agent.steer("s1", "x"), "the run is over")

    def test_history_length_from_the_environment_is_a_number(self):
        # setUp sets DEFAULT_MAX_HISTORY_LENGTH, which the manifest does too
        self.assertEqual(100, self.agent.session_manager.default_max_history)

    async def test_run_summary_is_stored_when_the_history_is_full(self):
        session = await self.agent.session_manager.get_or_create("s1")
        session._chat_session.history = [{"role": "user", "content": str(i)} for i in range(100)]

        await self.play([fin("fertig")], [])
        await self.engine.wait_all_pending_finalizes()

        self.assertIn("RUN SUMMARY", str(session.get_history()))


class StopOneSubAgent(Base, unittest.IsolatedAsyncioTestCase):
    ENGINE = "v3"

    def manager(self):
        return self.managers()[0]

    async def test_one_stops_the_other_goes_on_and_the_waiting_parent_gets_both(self):
        def wait(ids):
            async def stop_first():
                await asyncio.sleep(0.05)
                self.stopped = self.manager().cancel(ids[0], "genug")
                self.again = self.manager().cancel("sub_unknown")
            self.task = asyncio.create_task(stop_first())
            return tc("wait_for", sub_agent_ids=ids)

        res = await self.play([self.spawn(wait=False), self.spawn(wait=False), wait],
                              [fin("EINS"), fin("ZWEI")], delay=0.3)

        first, second = self.ids()
        status = {sid: self.manager().get_status(sid) for sid in (first, second)}
        self.assertEqual((True, False), (self.stopped, self.again))
        stopped = next(s for s in status.values() if s["status"] == "paused")
        done = next(s for s in status.values() if s["status"] == "completed")
        self.assertEqual(("genug", True, "v3"), (stopped["reason"], stopped["resumable"], stopped["runtime"]))
        self.assertIsNotNone(stopped["completed_at"])
        self.assertEqual(120, done["max_iterations"])
        self.assertIn("genug", res[-1])
        self.assertFalse(self.manager().cancel(first), "it does not run any more")

    async def test_stopped_while_starting_it_ends_paused_and_can_be_resumed(self):
        await self.play([], [])
        session = await self.agent.session_manager.get_or_create("s1")
        self.engine._bind_sub_manager("s1", session)
        self.agent._router = self.router
        manager = self.engine._sub_managers["s1"]
        sub_id = await manager.spawn("KEY:a x", "o", wait=False)

        self.assertTrue(manager.cancel(sub_id))  # its task has not even started
        result = (await manager.wait_for(sub_id, 5))[sub_id]

        self.assertEqual(("paused", "stopped by the user", True),
                         (result.status.value, result.error, result.resumable))
        self.router.sub = [fin("NACHHER")]
        self.assertEqual("completed", (await manager.resume(sub_id, 5)).status.value)

    async def test_meta_json_survives_and_a_running_one_is_lost(self):
        await self.play([self.spawn()], [fin("ANTWORT")])
        sub_id = self.ids()[0]
        root = sa.sub_agent_log_root(self.agent, "", "s1")

        meta = next(m for m in sa.stored_sub_agents(root, os.listdir(root)) if m["id"] == sub_id)

        self.assertEqual(("completed", "ANTWORT", False), (meta["status"], meta["result"], meta["resumable"]))
        self.assertLessEqual({"task", "runtime", "iterations_used", "max_iterations", "tokens_used", "token_budget",
                              "started_at", "completed_at", "narrator_msg", "reason", "files_written",
                              "output_dir"}, set(meta))
        path = root / sub_id / "meta.json"
        path.write_text(path.read_text().replace('"status": "completed"', '"status": "running"'))
        self.assertEqual("lost", sa.stored_sub_agents(root, os.listdir(root))[0]["status"])


if __name__ == "__main__":
    unittest.main()
