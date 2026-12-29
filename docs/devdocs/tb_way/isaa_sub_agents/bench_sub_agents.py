"""Lastmessung der Sub-Agents: echter FlowAgent, echte Sub-Agent-Werkzeuge, Ersatz nur an der Prozessgrenze.

Ersetzt werden genau zwei Netzdienste:
  * LLM        -> MockRouter aus flow_agent.py, Wartezeit gleichverteilt 0,01-0,06 s je Aufruf
  * Embeddings -> Hash-Vektor

Der Main-Agent laeuft ueber ``a_stream`` und startet die Sub-Agents selbst (spawn_sub_agent wait=False,
danach wait_for). Eine Aktion = ein LLM-Aufruf mit einem Werkzeug-Aufruf im Sub-Agent
(60 % Rechenwerkzeug, 20 % Datei schreiben, 20 % Datei lesen).

    python bench_sub_agents.py --engine page --subs 100 --out messung/x.json
    python bench_sub_agents.py --engine v3 --subs 2 --actions 1000 --min-seconds 180 --cap 400 --out ...

    python bench_sub_agents.py --engine v3 --raw --subs 100 --out messung/raw_100.json

--raw: getrennte Agenten statt Sub-Agents. Je Agent eine eigene FlowAgent-Instanz mit eigener Session und
eigenem Protokoll, kein Main-Agent darueber, alle in einem Prozess.

Je Lauf ein eigener Prozess und ein eigenes TB_HOME (wird am Ende geloescht).
"""
import argparse, asyncio, contextvars, hashlib, json, os, random, re, shutil, sys, tempfile, time

ap = argparse.ArgumentParser()
ap.add_argument("--engine", choices=("page", "v3"), required=True)
ap.add_argument("--subs", type=int, required=True)
ap.add_argument("--actions", type=int, default=200)
ap.add_argument("--min-seconds", type=float, default=0, help="Sub-Agents arbeiten mindestens so lange weiter")
ap.add_argument("--cap", type=float, default=60, help="Messfenster in s ab Start des Main-Agenten")
ap.add_argument("--max-rss-mb", type=float, default=10_000)
ap.add_argument("--batch", type=int, default=100, help="spawn-Aufrufe je Main-Antwort")
ap.add_argument("--raw", action="store_true", help="getrennte FlowAgents statt Sub-Agents")
ap.add_argument("--shared", action="store_true", help="--raw: alle schreiben nach /global statt in eigene Dateien")
ap.add_argument("--latency", type=float, nargs=2, default=(0.01, 0.06), help="LLM-Wartezeit von/bis in s")
ap.add_argument("--out", required=True)
A = ap.parse_args()
OUT = os.path.abspath(A.out)

HOME = tempfile.mkdtemp(prefix="tb_subbench_")
os.environ.update(TB_HOME=HOME, HOME=HOME, MOCK_EXTERNAL_SERVICES="true", IS_OFFLINE_DB="true",
                  AGENT_NARRATOR_ENABLED="false", ISAA_SUB_AGENT_ENGINE=A.engine)
os.chdir(HOME)

import numpy as np
import psutil
from toolboxv2 import get_app

app = get_app("subbench")
from toolboxv2.mods.isaa.base.Agent.flow_agent import FlowAgent, MockRouter
from toolboxv2.mods.isaa.base.Agent.observability import _active_run_id
from toolboxv2.mods.isaa.base.Agent.types import AgentModelData

app.get_mod("isaa")
import toolboxv2.mods.isaa.extras.adapter  # noqa: F401


async def _embed(texts, dimensions=256, **_):
    return np.stack([np.random.default_rng(int(hashlib.md5(t.encode()).hexdigest()[:8], 16))
                     .random(dimensions, dtype=np.float32) for t in texts])


for _m in list(sys.modules.values()):
    if getattr(_m, "litellm_embed", None) is not None:
        _m.litellm_embed = _embed

T0 = 0.0
ROOT = "/global/sub" if not A.raw else "/global/raw" if A.shared else "/raw"
WHO = contextvars.ContextVar("subbench_who", default=None)
KEY = re.compile(r"KEY:(\d+);")


def call(tool_name, **args):
    return {"tool_calls": [{"name": tool_name, "arguments": args}]}


def harness(tool_name, **args):
    """Werkzeug des Agenten: V3 ruft direkt, Page ueber das Meta-Werkzeug `tool`."""
    return call(tool_name, **args) if A.engine == "v3" else call("tool", name=tool_name, args=args)


class LoadRouter(MockRouter):
    """MockRouter mit Wartezeit und einem Drehbuch je Lauf statt einer gemeinsamen Queue."""

    def __init__(self):
        super().__init__([])
        self.who, self.actions, self.first, self.last = {}, {}, {}, {}
        self.spawned = 0
        self.calls = 0
        self.main_step = "spawn"

    def _who(self, messages):
        if A.raw:                              # in run_raw gesetzt, Kind-Tasks erben ihn
            return WHO.get()
        # Page: ContextVar des Laufs, denn dort faellt die Aufgabe nach 10 Schritten aus dem Prompt (Befund B2)
        # V3: LLM-Aufrufe laufen in Kind-Tasks, dafuer ist die obs-Lauf-ID je Sub-Agent eindeutig
        if A.engine == "page" and WHO.get() is not None:
            return WHO.get()
        rid = _active_run_id.get()
        if A.engine == "v3" and rid in self.who:
            return self.who[rid]
        m = None if self._from_main(messages) else KEY.search(str(messages))
        who = int(m.group(1)) if m else "main"
        WHO.set(who)
        self.who[rid] = who
        return who

    @staticmethod
    def _from_main(messages):
        return any("BENCHMAIN" in str(m.get("content")) for m in messages)

    def _pop(self, **_):                       # call_log waere bei 2 Mio. Aufrufen selbst das Speicherleck
        self.calls += 1
        return self._next

    def _main(self):
        if self.main_step == "spawn":
            ids = range(self.spawned, min(A.subs, self.spawned + A.batch))
            self.spawned = ids.stop
            if self.spawned >= A.subs:
                self.main_step = "wait"
            return {"tool_calls": [{"name": "spawn_sub_agent", "arguments": {
                "task": f"KEY:{i}; Bearbeite Teilaufgabe {i}.", "output_dir": f"b{i}", "wait": False,
                "budget": 10_000_000, "max_iterations": 1_000_000}} for i in ids]}
        if self.main_step == "wait":
            self.main_step = "end"
            return call("wait_for", sub_agent_ids=list(manager()._sub_agents), timeout=1_000_000)
        return call("final_answer", answer="fertig", success=True)

    def _sub(self, k):
        n = self.actions.get(k, 0)
        now = time.perf_counter() - T0
        self.first.setdefault(k, now)
        if n >= A.actions and now - self.first[k] >= A.min_seconds:
            self.last[k] = now
            return call("final_answer", answer=f"ERGEBNIS {k}", success=True)
        self.actions[k] = n + 1
        path = f"{ROOT}/b{k}/f{(n // 5) % 10}.txt"
        if n % 5 == 0:
            return harness("vfs_shell", reason="Zwischenstand", command=f'write {path} "Stand {n} von {k}"')
        if n % 5 == 3:
            return harness("vfs_shell", reason="nachlesen", command=f"cat {path}")
        return harness("bench_work", step=n)

    async def stream(self, *, messages=None, **kw):
        who = self._who(messages)
        await asyncio.sleep(random.uniform(*A.latency))
        self._next = self._main() if who == "main" else self._sub(who)
        async for chunk in super().stream(messages=None, **kw):   # _pop laeuft vor dem ersten await
            yield chunk

    async def complete(self, **kw):
        await asyncio.sleep(random.uniform(*A.latency))
        self._next = {"content": "GOAL: x\nDONE: ok\nFILES: none\nTOOLS: none\nNEXT: none"}
        return await super().complete(**kw)


def bench_work(step: int = 0) -> str:
    """Rechenwerkzeug der Lastmessung"""
    return f"Schritt {step}: " + hashlib.sha256(str(step).encode()).hexdigest() * 6


def make_agent(name):
    a = FlowAgent(AgentModelData(name=name, fast_llm_model="openrouter/mock/mock",
                                 complex_llm_model="openrouter/mock/mock", enable_docker=False, enable_lsp=False,
                                 engine=A.engine if A.raw else "v3"),
                  auto_load_checkpoint=False)
    a.add_tool(bench_work, "bench_work", category=["bench"])
    return a


agent = make_agent("subbench")
router = agent._router = LoadRouter()
PROC = psutil.Process()


RAW_OK = {}                                    # Agent -> Ergebnis richtig?
RAW_AGENTS = {}


def manager():
    return None if A.raw else agent._get_execution_engine()._sub_agent_manager


def rss():
    return PROC.memory_info().rss / 2**20


def cpu():
    t = PROC.cpu_times()
    return t.user + t.system


async def main():
    global T0
    base_rss, lags, series = rss(), [], []
    T0, cpu0, io0 = time.perf_counter(), cpu(), PROC.io_counters().write_bytes
    main_done, errors = asyncio.Event(), []

    async def run_main():
        try:
            async for _ in agent.a_stream("BENCHMAIN: starte die Teilaufgaben", session_id="bench", max_iterations=1_000_000):
                pass
        except Exception as e:                 # gehoert ins Ergebnis, nicht verschluckt
            errors.append(f"{type(e).__name__}: {e}"[:300])
        main_done.set()

    async def run_one(k):
        WHO.set(k)
        a = RAW_AGENTS[k] = make_agent(f"raw{k}")
        a._router = router
        text = ""
        try:
            async for c in a.a_stream(f"KEY:{k}; Bearbeite Teilaufgabe {k}.", session_id="default",
                                      max_iterations=1_000_000):
                if c.get("type") == "final_answer":
                    text = str(c.get("answer", ""))
        except Exception as e:
            errors.append(f"{type(e).__name__}: {e}"[:300])
        RAW_OK[k] = text == f"ERGEBNIS {k}"

    async def run_raw():
        tasks = []
        for k in range(A.subs):
            tasks.append(asyncio.create_task(run_one(k)))
            await asyncio.sleep(0)
        await asyncio.gather(*tasks)
        main_done.set()

    async def lag():
        while True:
            t = time.perf_counter()
            await asyncio.sleep(0.05)
            lags.append((time.perf_counter() - t - 0.05) * 1000)

    jobs = [asyncio.create_task(run_raw() if A.raw else run_main())]
    jobs.append(asyncio.create_task(lag()))
    stop, last = "fertig", (0.0, cpu0, 0)
    while not main_done.is_set():
        await asyncio.sleep(0.5)
        now, c, n = time.perf_counter() - T0, cpu(), sum(router.actions.values())
        mgr = manager()
        series.append({"t": round(now, 2), "rss_mb": round(rss(), 1), "actions": n,
                       "cpu_pct": round(100 * (c - last[1]) / max(now - last[0], 1e-6), 1),
                       "started": len(router.first), "done": len(router.last),
                       "queue": mgr._chunk_queue.qsize() if mgr else 0, "threads": PROC.num_threads()})
        last = (now, c, n)
        if now > A.cap:
            stop = "Zeitfenster"
            break
        if rss() > A.max_rss_mb:
            stop = "Speichergrenze"
            break
    wall, used, n = time.perf_counter() - T0, cpu() - cpu0, sum(router.actions.values())
    mgr = manager()
    states = {**(mgr._completed if mgr else {}), **{k: v for k, v in (mgr._sub_agents if mgr else {}).items()}}
    ok = sum((s.result or "").startswith("ERGEBNIS ") and s.status.value == "completed" for s in states.values())
    status = {}
    for s in states.values():
        status[s.status.value] = status.get(s.status.value, 0) + 1
    if A.raw:
        ok, status = sum(RAW_OK.values()), {"completed": len(RAW_OK), "running": len(RAW_AGENTS) - len(RAW_OK)}
    lags.sort()
    pct = lambda p: round(lags[min(len(lags) - 1, int(len(lags) * p))], 1) if lags else None
    res = {"engine": A.engine, "subs": A.subs, "actions_target": A.actions, "stop": stop, "wall_s": round(wall, 2),
           "raw": A.raw, "shared": A.shared, "latency": A.latency, "spawned": len(RAW_AGENTS) if A.raw else len(states), "started": len(router.first), "results_ok": ok, "status": status,
           "actions": n, "actions_per_sub_max": max(router.actions.values(), default=0),
           "actions_per_s": round(n / wall, 1), "cpu_s": round(used, 2),
           "cpu_pct": round(100 * used / wall, 1), "cpu_ms_per_action": round(1000 * used / n, 2) if n else None,
           "rss_base_mb": round(base_rss, 1), "rss_peak_mb": round(max([x["rss_mb"] for x in series] + [rss()]), 1),
           "write_mb": round((PROC.io_counters().write_bytes - io0) / 2**20, 1),
           "lag_ms": {"p50": pct(.5), "p95": pct(.95), "max": pct(1)}, "errors": errors,
           "sessions_left": len(agent.session_manager.sessions), "llm_calls": router.calls, "series": series}
    with open(OUT, "w") as f:
        json.dump(res, f)
    print("RESULT", json.dumps({k: v for k, v in res.items() if k != "series"}), file=sys.stderr, flush=True)
    shutil.rmtree(HOME, ignore_errors=True)
    os._exit(0)


asyncio.run(main())
