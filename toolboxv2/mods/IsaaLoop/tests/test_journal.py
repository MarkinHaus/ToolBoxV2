"""What the watcher learns about each step of an agent (specs T99-T101)."""
import asyncio
import json
import types
import unittest

from toolboxv2.mods.IsaaLoop.agent import SHOWN, Clock, be_patient, watched


def answer(content="", *calls):
    return types.SimpleNamespace(content=content, tool_calls=[types.SimpleNamespace(
        function=types.SimpleNamespace(name=n, arguments=a)) for n, a in calls])


class Steps(unittest.TestCase):
    def setUp(self):
        self.seen = []

    def note(self, tool, **what):
        self.seen.append({"tool": tool, **what})

    def test_a_call_begins_and_ends(self):
        def sandbox_shell(reason, command=""):
            return {"success": True, "returncode": len(command) % 2}
        call = watched("sandbox_shell", sandbox_shell, self.note, "2")
        call(reason="WARUM", command="ls")
        call("nur so", command="x" * 5000 + "y")
        a, b, c, d = self.seen
        self.assertEqual((a["id"], c["id"]), (b["id"], d["id"]))
        self.assertNotEqual(a["id"], c["id"])
        self.assertEqual(("ls", "WARUM", "2"), (a["about"], a["why"], a["who"]))
        self.assertEqual((False, True), ("failed" in b, "failed" in d))
        self.assertLess(len(c["input"]), SHOWN + 10)
        self.assertEqual(200, len(c["about"]))

    def test_calls_at_the_same_time_do_not_mix(self):
        async def read(path):
            await asyncio.sleep(0.05 if path == "a" else 0)
            return path * 3
        call = watched("read", read, self.note)

        async def both():
            await asyncio.gather(call(path="a"), call(path="b"))
        asyncio.run(both())
        begun = {e["id"]: e["about"] for e in self.seen if "input" in e}
        self.assertEqual({"a": "aaa", "b": "bbb"}, {begun[e["id"]]: e["output"] for e in self.seen if "output" in e})

    def test_what_fails_or_is_cut_off_ends_too(self):
        def broken():
            raise ValueError("KAPUTT")
        with self.assertRaises(ValueError):
            watched("x", broken, self.note)()
        self.assertEqual(("ValueError: KAPUTT", True), (self.seen[-1]["output"], self.seen[-1]["failed"]))
        watched("x", lambda: "Error: geht nicht", self.note)()
        self.assertTrue(self.seen[-1]["failed"])

        async def cut():
            task = asyncio.create_task(watched("x", asyncio.sleep, self.note)(9))
            await asyncio.sleep(0.01)
            task.cancel()
            await asyncio.wait([task])
        asyncio.run(cut())
        self.assertTrue(self.seen[-1]["failed"])
        self.assertEqual(len([e for e in self.seen if "input" in e]), len([e for e in self.seen if "output" in e]))

    def test_thoughts_and_waiting(self):
        busy = type("Busy", (Exception,), {"status_code": 429})("VOLL")
        answers = [busy, answer(" SAGT ", ("think", json.dumps({"thought": "DENKT"})), ("think", "{kaputt"), ("think", "[]"), ("read", "{}")), answer()]

        async def ask(**kw):
            got = answers.pop(0)
            if isinstance(got, Exception):
                raise got
            return got
        agent = types.SimpleNamespace(a_run_llm_completion=ask, router=types.SimpleNamespace(_rate_limiter=None))
        be_patient(agent, "m", Clock(), [], self.note)

        async def talk():
            await agent.a_run_llm_completion(tools=[1])
            await agent.a_run_llm_completion(tools=[1])
        asyncio.run(talk())
        self.assertEqual([("wait", "429: VOLL"), ("think", "SAGT\nDENKT")], [(e["tool"], e["output"]) for e in self.seen])

    def test_long_thinking_is_seen_without_words_too(self):
        async def ask(**kw):
            await asyncio.sleep(1.1)
            return answer()
        agent = types.SimpleNamespace(a_run_llm_completion=ask, router=types.SimpleNamespace(_rate_limiter=None))
        be_patient(agent, "m", Clock(), [], self.note)
        asyncio.run(agent.a_run_llm_completion(tools=[1]))
        asyncio.run(agent.a_run_llm_completion())       # a side call of isaa
        self.assertEqual([("think", "")], [(e["tool"], e["output"]) for e in self.seen])
        self.assertGreater(self.seen[0]["seconds"], 1)


if __name__ == "__main__":
    unittest.main()
