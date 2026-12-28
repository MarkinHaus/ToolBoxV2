"""Agent runs in background workers: real processes, real agent, only the model provider is a stand-in (HTTP)."""
import importlib.util
import json
import re
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT / "toolboxv2/tests/test_isaa"))
from icli2_fake_llm import FakeLLM  # noqa: E402

from toolboxv2.tb_web.tests._helpers import Ws, environment, free_port, http  # noqa: E402

CHILD = '''
import sys
sys.modules["litellm"] = None                       # the native adapter, as in production without litellm
sys.path.insert(0, sys.argv[1])
from toolboxv2 import get_app
from toolboxv2.mods.isaa.base import local_embeddings
async def zero(texts, dimensions=None):             # the real model comes from the network
    import numpy as np
    return np.zeros((len(texts), dimensions or 768), dtype="float32")
local_embeddings.local_embed = zero
from toolboxv2.mods.isaa.ui.app import build_app
build_app(get_app("isaa-host")).serve(host="127.0.0.1", port=int(sys.argv[2]), background=sys.argv[3] == "bg")
'''


class StepLLM(FakeLLM):
    """STEPS n: n rounds with one tool call each, then the answer. `hold` makes it wait before round `at`."""

    def __init__(self):
        super().__init__()
        self.at, self.hold, self.reached, self.rounds = None, threading.Event(), threading.Event(), []

    def _decide(self, body):
        msgs = json.dumps(body.get("messages", []))
        if "STEPS" not in msgs or not body.get("tools"):
            return super()._decide(body)
        done = len(set(re.findall(r"round-(\d+)", msgs)))
        self.rounds.append(done)
        if done == self.at and not self.hold.is_set():
            hold = self.hold
            self.reached.set()
            hold.wait(40)
        if done < 4:
            return ("think", {"thought": f"round-{done}"}), None
        return ("final_answer", {"answer": f"finished after {done} rounds", "success": True}), None


@unittest.skipUnless(importlib.util.find_spec("faiss"), "faiss-cpu is missing (extra isaa)")
class AgentRuns(unittest.TestCase):

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="isaa_runs_", ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.llm = StepLLM().start()
        self.addCleanup(self.llm.stop)
        self.addCleanup(self.llm.hold.set)

    def spawn(self, kind):
        home, port = self.tmp / "home", free_port()
        home.mkdir(exist_ok=True)
        env = environment(home, {
            "OPENAI_API_BASE": self.llm.base, "OPENAI_API_KEY": "x", "NO_PROXY": "127.0.0.1", "no_proxy": "127.0.0.1",
            **{k: "openai/fake" for k in ("FASTMODEL", "COMPLEXMODEL", "BLITZMODEL", "SUMMARYMODEL")},
            "HOME": str(self.tmp / "h"), "XDG_DATA_HOME": str(self.tmp / "s"), "XDG_CONFIG_HOME": str(self.tmp / "c"),
            "ISAA_AUTO_PACK": "0"})
        err = open(self.tmp / f"{kind}-{port}.log", "w+")
        self.addCleanup(err.close)
        p = subprocess.Popen([sys.executable, "-c", CHILD, str(ROOT), str(port), kind], cwd=self.tmp, env=env,
                             stdout=err, stderr=err)
        self.addCleanup(p.wait)
        self.addCleanup(p.kill)
        p.port, p.log = port, err
        self.until(lambda: self.up(p), 60, "UI is up", p)
        return p

    @staticmethod
    def up(p):
        try:
            return http(p.port, "/health", timeout=2).status == 200
        except OSError:
            return False

    def until(self, fn, limit, what, p=None):
        end = time.monotonic() + limit
        while time.monotonic() < end:
            if got := fn():
                return got
            time.sleep(0.1)
        logs = "\n".join(f"== {f.name}\n{f.read_text(errors='replace')[-2500:]}" for f in self.tmp.glob("*.log"))
        self.fail(f"{what}: not within {limit} s, model rounds {self.llm.rounds}\n{logs}")

    def pause_model_at(self, round_, release=False):
        """The model waits before this round; returns when a worker has reached it."""
        self.llm.reached.clear()
        self.llm.at, old = round_, self.llm.hold
        if release:
            self.llm.hold = threading.Event()
            self.addCleanup(self.llm.hold.set)
            old.set()
        self.until(self.llm.reached.is_set, 60, f"round {round_}")

    def look(self, p, id_):
        return http(p.port, f"/api/agent_runs/{id_}").json

    def reaches(self, p, id_, status, limit=60):
        return self.until(lambda: (r := self.look(p, id_))["status"] == status and r, limit,
                          f"{status}, last {self.look(p, id_)}")

    def start(self, p, text):
        got = http(p.port, "/api/agent_runs", data={"text": text, "session": "chat-1"})
        self.assertEqual(got.status, 200, got.text)
        return got.json["id"]

    def test_runs_in_the_worker_and_twice_in_a_row(self):
        web, bg = self.spawn("web"), self.spawn("bg")
        for _ in range(2):
            id_ = self.start(web, "STEPS")
            self.assertIn("finished after 4", self.reaches(web, id_, "fertig")["result"]["answer"])
        self.assertIsNone(bg.poll())

    def test_goes_on_in_another_worker_after_a_crash(self):
        web, one = self.spawn("web"), self.spawn("bg")
        self.llm.at = 3
        id_ = self.start(web, "STEPS")
        self.assertTrue(self.llm.reached.wait(60), self.look(web, id_))
        one.kill()
        one.wait()
        before = len(self.llm.rounds)
        self.llm.hold.set()
        self.spawn("bg")
        self.assertIn("finished after 4", self.reaches(web, id_, "fertig")["result"]["answer"])
        self.assertGreaterEqual(min(self.llm.rounds[before:]), 2, "started from the beginning")

    def test_running_answer_goes_to_the_worker_and_comes_back(self):
        web, _ = self.spawn("web"), self.spawn("bg")
        self.assertEqual(http(web.port, "/api/chats/nothing/to_background", data={}).status, 409)
        chat = http(web.port, "/api/chats", data={}).json["chat_id"]
        ws = Ws(web.port, "/ws/open_chat")
        self.addCleanup(ws.close)
        ws.send({"op": "hello", "chat_id": chat})
        ws.send({"op": "send", "text": "STEPS"})
        self.pause_model_at(1)

        def to_background():                                        # answers when this process has let go
            got.append(http(web.port, f"/api/chats/{chat}/to_background", data={}, timeout=60))
        got = []
        t = threading.Thread(target=to_background)
        t.start()
        time.sleep(1)
        self.pause_model_at(3, release=True)
        t.join(60)
        self.assertEqual(got[0].status, 200, got)
        id_ = got[0].json["id"]
        self.assertFalse(http(web.port, f"/api/chats/{chat}").json["is_running"])
        self.assertEqual(http(web.port, f"/api/agent_runs/{id_}/take_back", data={}).status, 409, "it still runs")

        http(web.port, f"/api/agent_runs/{id_}/pause", data={})
        self.llm.at = None
        self.llm.hold.set()
        self.reaches(web, id_, "pausiert")
        before = len(self.llm.rounds)
        back = http(web.port, f"/api/agent_runs/{id_}/take_back", data={})
        self.assertEqual(back.status, 200, back.text)
        ws.send({"op": "send", "text": "go on"})
        self.until(lambda: "finished after 4" in http(web.port, f"/api/chats/{chat}").text, 60, "answer in the chat")
        self.assertGreaterEqual(min(self.llm.rounds[before:]), 3, "started from the beginning")
        self.assertEqual(self.look(web, id_)["status"], "abgebrochen")
        self.assertEqual(http(web.port, "/api/agent_runs/unknown").status, 404)
        self.assertEqual(http(web.port, "/api/agent_runs", data={}).status, 400)


if __name__ == "__main__":
    unittest.main()
