"""Large WS messages between processes and the live messages of OBS (docs/devdocs/tb_way/tb_web_push/specs.md §2, §3, §6)."""
import hashlib
import os
import signal
import sys
import time
import unittest

from toolboxv2.tb_web.tests._helpers import WebCase, Ws
from toolboxv2.tests.test_web.obs_util import ObsCase, size

BIG = 8_609_801                                 # the size in the report of the owner
SETUP = '''
import time
from toolboxv2.tb_web import _wire
from toolboxv2.tb_web.ws import hub as webhub
webhub().install(tb)
def big(n, seed=1):
    import random
    return "ä\\"\\n" + random.Random(seed).randbytes(n // 2).hex()
def cast(*msgs, room="r"):
    async def go():
        return [await tb.ws_broadcast(room, m) for m in msgs]
    return asyncio.run(go())
'''


class BigMessageTest(WebCase):

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.a, cls.b, cls.sender = cls.spawn(3)
        for p in (cls.a, cls.b, cls.sender):
            p.do(SETUP)
        cls.a.serve()
        cls.b.serve()

    def member(self, p, room="r"):
        ws = Ws(p.port, "/ws/frei")
        self.addCleanup(ws.close)
        ws.send({"raum": room})
        self.assertEqual(ws.recv(), {"drin": room})
        return ws

    def digest(self, n, seed=1):
        return self.sender(f"__import__('hashlib').sha256(big({n}, {seed}).encode()).hexdigest()")

    def same(self, got, n, seed=1):
        self.assertEqual(hashlib.sha256(got["v"].encode()).hexdigest(), self.digest(n, seed))

    def test_broadcast_reaches_every_process_unchanged_and_once(self):
        members = [self.member(self.a), self.member(self.a), self.member(self.b)]
        outside = self.member(self.b, "anderer")
        self.assertEqual(self.sender(f"cast({{'v': big({BIG})}})"), [True])
        for ws in members:
            self.same(ws.recv(), BIG)
        self.assertTrue(all(ws.quiet(0.3) for ws in [*members, outside]))

    def test_send_to_one_foreign_connection(self):
        ws, neighbour = self.member(self.a, "s"), self.member(self.a, "s")
        ws.send('"wer"')
        cid = ws.recv()["id"]
        self.assertTrue(self.sender(f"asyncio.run(tb.ws_send({cid!r}, {{'v': big({BIG}, 2)}}))"))
        self.same(ws.recv(), BIG, 2)
        self.assertTrue(ws.quiet(0.3) and neighbour.quiet(0.3))

    def test_around_the_limit(self):
        """Nothing gets lost where small turns into large (com.max_message)."""
        ws = self.member(self.a, "g")
        for n in ((1 << 20) - 300, (1 << 20) - 100, 1 << 20, (1 << 20) + 200):
            self.assertEqual(self.sender(f"cast({{'v': 'x' * {n}}}, room='g')"), [True], n)
            self.assertEqual(len(ws.recv()["v"]), n)

    def test_order_with_a_busy_receiver(self):
        """The receiver is behind when the large one arrives: it must not overtake the small ones."""
        ws = self.member(self.a, "o")
        self.a.do("_wire.com().openchannel('bremse', lambda m: time.sleep(1.5))")
        self.assertEqual(self.sender("_wire.com().send('bremse', 1)"), 1)
        self.sender("cast({'n': 1}, {'n': 2}, {'n': 3, 'v': big(3000000)}, {'n': 4}, {'n': 5, 'v': big(2000000)},"
                    " {'n': 6}, room='o')")
        self.assertEqual([ws.recv()["n"] for _ in range(6)], [1, 2, 3, 4, 5, 6])

    def test_too_large_is_told_without_the_content(self):
        ws = self.member(self.a, "z")
        self.assertEqual(self.sender("cast({'type': 'riese', 'v': 'GEHEIM' * 6000000}, room='z')"), [False])
        log = [ln for ln in self.sender.stderr().splitlines() if "ERROR" in ln and "riese" in ln]
        self.assertEqual(len(log), 1, self.sender.stderr()[-800:])
        self.assertIn("'z'", log[0])
        self.assertRegex(log[0], r"3[46]\d{6}")
        self.assertNotIn("GEHEIM", self.sender.stderr())
        self.assertTrue(ws.quiet(0.5))
        self.sender("cast({'danach': 1}, room='z')")
        self.assertEqual(ws.recv(), {"danach": 1})

    def test_announced_but_never_arrived(self):
        ws = self.member(self.a, "w")
        self.sender("_wire.com().send('web.push', {'op': 'send', 'channel': 'w', 'id': 'weg-1', 'big': True})")
        self.assertTrue(ws.quiet(0.5))
        self.assertIn("weg-1", self.a.stderr())


@unittest.skipIf(sys.platform == "win32", "freezes a process with SIGSTOP")
class LostReceiverTest(WebCase):

    def test_the_others_still_get_it(self):
        """One of two receivers freezes and dies while the large message is on its way."""
        procs = self.spawn(4)
        for p in procs:
            p.do(SETUP)
            p.do("webhub().connect()")
        rest = [p for p in procs if not p("_wire.com().is_hub")]        # the hub dying is a case of tb_com
        sender, dying, alive = rest
        alive.serve()
        ws = Ws(alive.port, "/ws/frei")
        self.addCleanup(ws.close)
        ws.send({"raum": "r"})
        ws.recv()
        os.kill(dying.pid, signal.SIGSTOP)
        sender.begin(f"cast({{'v': 'x' * {BIG}}})")
        time.sleep(0.7)
        dying.kill()
        self.assertEqual(len(ws.recv(20)["v"]), BIG)
        self.assertEqual(sender._answer(20), [True])
        self.assertTrue(ws.quiet(0.3))
        # tells which process did not get it
        self.assertIn(f".{dying.pid}.", sender.stderr())


class ObsMessagesTest(ObsCase):
    LIMIT = 64 * 1024

    def seen(self, ws, name):
        return self.collect(ws, lambda m: m["type"] == "run_end" and m["agent_name"] == name, 20)

    def test_live_steps_from_the_own_and_a_foreign_process(self):
        for p, name in ((self.web, "eigen"), (self.agent, "fremd")):
            with self.subTest(name):
                ws = self.ws()
                ws.send({"type": "get_snapshot"})
                self.collect(ws, lambda m: m["type"] == "snapshot")
                p(f"run_agent({name!r}, 5)")
                got = [m for m in self.seen(ws, name) if m.get("agent_name") == name]
                self.assertEqual({m["step_id"] for m in got if m["type"] == "step"}, {1, 2, 3, 4, 5})
                end = got[-1]
                self.assertTrue(end["success"])
                self.assertEqual(end["run"]["total_iterations"], 5)
                self.assertNotIn("steps", end["run"])

    def test_long_run_stays_small_and_quiet(self):
        ws = self.ws()
        ws.send({"type": "get_snapshot"})
        self.collect(ws, lambda m: m["type"] == "snapshot")
        self.agent("run_agent('lang', 200, pause=0.01, wait=3)", 60)
        got = [m for m in self.seen(ws, "lang") if m.get("agent_name") == "lang"]
        steps = [m for m in got if m["type"] == "step"]
        self.assertEqual({m["step_id"] for m in steps}, set(range(1, 201)))
        self.assertLess(max(map(size, got)), self.LIMIT)
        self.assertEqual({m["llm"]["prompt_count"] for m in steps if m["step_id"] == 200}, {201})
        self.assertFalse([m for m in steps if m["llm"].get("input_messages")])
        for p in (self.agent, self.web):
            self.assertNotIn("MessageTooLarge", p.stderr())
            self.assertNotIn("web.push", p.stderr())

    def test_snapshot_and_run_detail_come_without_prompts(self):
        self.web("run_agent('ohne', 3, prompt='VERBORGEN')")
        ws = self.ws()
        ws.send({"type": "get_run", "agent_name": "ohne", "run_id": "lauf-ohne"})
        detail = self.collect(ws, lambda m: m["type"] in ("run_detail", "error"))[-1]
        self.assertEqual([s["llm"]["prompt_count"] for s in detail["run"]["steps"]], [2, 3, 4])
        self.assertEqual([s["llm"]["output_text"] for s in detail["run"]["steps"]],
                         ["Antwort 1", "Antwort 2", "Antwort 3"])
        self.assertNotIn("VERBORGEN", str(detail))

    def ask_prompt(self, ws, agent, run_id, step):
        ws.send({"type": "get_prompt", "agent_name": agent, "run_id": run_id,
                 "step_id": step["step_id"], "t_start": step["t_start"]})
        return self.collect(ws, lambda m: m["type"] in ("prompt", "error"))[-1]

    def test_prompt_of_one_step_running_and_finished(self):
        ws, other = self.ws(), self.ws()
        self.agent.begin("run_agent('frage', 4, pause=0.8)")
        step = self.collect(ws, lambda m: m["type"] == "step" and m["agent_name"] == "frage"
                            and m["step_id"] == 2)[-1]
        running = self.ask_prompt(ws, "frage", "lauf-frage", step)
        self.agent._answer(20)
        finished = self.ask_prompt(ws, "frage", "lauf-frage", step)
        for got in (running, finished):
            self.assertEqual((got["type"], got["agent_name"], got["run_id"], got["step_id"], got["t_start"]),
                             ("prompt", "frage", "lauf-frage", 2, step["t_start"]))
            self.assertEqual(len(got["input_messages"]), 3)
            self.assertTrue(got["input_messages"][-1]["content"].endswith("PROMPT-2-ENDE"))
        asked = self.ask_prompt(ws, "frage", "lauf-frage", {"step_id": 99, "t_start": 0})
        self.assertEqual((asked["type"], asked["step_id"], asked.get("input_messages")), ("prompt", 99, None))
        other.send({"type": "ping"})
        self.assertNotIn("prompt", [m["type"] for m in self.collect(other, lambda m: m["type"] == "ack")])

    def test_snapshot_of_a_running_run_has_all_steps_without_prompts(self):
        self.web.begin("run_agent('mitten', 6, pause=0.4, prompt='VERBORGEN')")
        ws = self.ws()
        self.collect(ws, lambda m: m["type"] == "step" and m["agent_name"] == "mitten" and m["step_id"] == 4)
        self.web._answer(20)
        self.web.do('''
            obs = ObservabilityLayer("offen", str(ROOT / "offen" / "obs")); live.register_agent_obs(obs)
            obs.begin_run("lauf-offen", "f")
            for n in range(1, 6):
                obs.begin_step(n); obs.record_llm_start("m", [{"role": "user", "content": "VERBORGEN"}] * n)
                obs.record_llm_end(1, 1, output_text="o"); obs.end_step()
        ''')
        ws.send({"type": "get_snapshot"})
        snap = self.collect(ws, lambda m: m["type"] == "snapshot")[-1]
        run, = snap["agents"]["offen"]["active_runs"]
        self.assertEqual([s["llm"]["prompt_count"] for s in run["steps"]], [1, 2, 3, 4, 5])
        self.assertNotIn("VERBORGEN", str(snap))
