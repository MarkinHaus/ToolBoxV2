"""Shared by test_ws_push.py and test_obs_browser.py: real processes that record agent runs (tb_web_push/specs.md)."""
import json

from toolboxv2.tb_web.tests._helpers import WebCase, Ws

SETUP = '''
import asyncio, json, os, time
from toolboxv2.tb_web import _wire
from toolboxv2.tb_web.ws import hub as webhub
from toolboxv2.mods.isaa.extras import live_obs_server as live
from toolboxv2.mods.isaa.base.Agent.observability import ObservabilityLayer

ROOT = HOME / "Agents"

def run_agent(name, steps, pause=0.05, prompt="PROMPT", run_id="", wait=1.5):
    """What the engine does in a run; the messages of step n end with '<prompt>-<n>-ENDE'."""
    obs = ObservabilityLayer(name, str(ROOT / name / "obs"))
    live.register_agent_obs(obs)
    async def go():
        obs.begin_run(run_id or "lauf-" + name, "Frage an " + name)
        msgs = [{"role": "system", "content": "s" * 2000}]
        for n in range(1, steps + 1):
            msgs.append({"role": "tool", "content": "x" * 1500 + f" {prompt}-{n}-ENDE", "tool_call_id": str(n)})
            obs.begin_step(n)
            obs.record_llm_start("modell", list(msgs))
            obs.record_llm_end(10, 5, output_text=f"Antwort {n}")
            obs.end_step()
            await asyncio.sleep(pause)
        obs.end_run(True, "fertig")
        await asyncio.sleep(wait)              # the last pushes are tasks of this loop
    asyncio.run(go())
'''


class ObsCase(WebCase):
    """`web` serves the page and scans the disk, `agent` has no web server of its own."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.web, cls.agent = cls.spawn(2)
        for p in (cls.web, cls.agent):
            p.do(SETUP)
        cls.web.do('assert not app.mount_app(live.app, "/obs", "o")')
        cls.web.do("live.start_disk_scanner(str(ROOT), interval=0.5)")
        cls.web.serve()
        cls.port = cls.web.port

    def ws(self, path="/ws/live_obs", port=None):
        ws = Ws(port or self.port, path)
        self.addCleanup(ws.close)
        return ws

    def collect(self, ws, until, timeout=10):
        """Messages up to the first one for which until(m) holds."""
        out = []
        while True:
            try:
                out.append(ws.recv(timeout))
            except TimeoutError:
                raise AssertionError(f"only {[m.get('type') for m in out]} within {timeout} s") from None
            if until(out[-1]):
                return out


def size(m) -> int:
    return len(json.dumps(m, ensure_ascii=False).encode())
