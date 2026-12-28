"""Golden-Vergleich: Was sieht das LLM, was sieht die Oberflaeche, was steht im Protokoll?

    python golden.py aufnehmen alt.json      # auf dem alten Stand
    python golden.py aufnehmen neu.json      # auf dem neuen Stand
    python golden.py vergleichen alt.json neu.json

Das Drehbuch ist fest: Main-Agent mit Dateien, vfs_view, think, grossen Ausgaben (Offload und Komprimierung),
danach ein Folgeauftrag in derselben Session und ein Resume. Verglichen werden je LLM-Aufruf alle Nachrichten
und Werkzeug-Schemata, dazu alle Stream-Ereignisse und das von obs geladene Protokoll.
Uhrzeiten, Pfade des Testordners und Zufalls-IDs werden vorher durch feste Platzhalter ersetzt.
"""
import asyncio, hashlib, json, os, re, shutil, sys, tempfile, time

if sys.argv[1] == "vergleichen":
    a, b = (json.load(open(p)) for p in sys.argv[2:4])
    bad = 0
    for part in a:
        x, y = a[part], b[part]
        diff = [i for i in range(max(len(x), len(y))) if i >= len(x) or i >= len(y) or x[i] != y[i]]
        print(f"{part}: {len(x)} -> {len(y)}, abweichend: {len(diff)}")
        bad += len(diff)
        for i in diff[:3]:
            s, t = (json.dumps(z[i], ensure_ascii=False, sort_keys=True) if i < len(z) else "" for z in (x, y))
            k = next((n for n, (c, d) in enumerate(zip(s, t)) if c != d), min(len(s), len(t)))
            print(f"  [{i}] alt …{s[max(0, k - 80):k + 160]}\n  [{i}] neu …{t[max(0, k - 80):k + 160]}")
    sys.exit(bool(bad))

OUT, HOME = os.path.abspath(sys.argv[2]), tempfile.mkdtemp(prefix="tb_golden_")
os.environ.update(TB_HOME=HOME, HOME=HOME, MOCK_EXTERNAL_SERVICES="true", IS_OFFLINE_DB="true",
                  AGENT_NARRATOR_ENABLED="false", DEFAULT_MAX_HISTORY_LENGTH="100")
os.chdir(HOME)
import numpy as np
from toolboxv2 import get_app

app = get_app("golden")
from toolboxv2.mods.isaa.base.Agent.flow_agent import FlowAgent, MockRouter
from toolboxv2.mods.isaa.base.Agent.types import AgentModelData

app.get_mod("isaa")
import toolboxv2.mods.isaa.extras.adapter  # noqa: F401


async def _embed(texts, dimensions=256, **_):
    return np.stack([np.random.default_rng(int(hashlib.md5(t.encode()).hexdigest()[:8], 16))
                     .random(dimensions, dtype=np.float32) for t in texts])


for _m in list(sys.modules.values()):
    if getattr(_m, "litellm_embed", None) is not None:
        _m.litellm_embed = _embed


def tc(tool, **args):
    return {"tool_calls": [{"name": tool, "arguments": args}]}


def sh(cmd):
    return tc("vfs_shell", reason="golden", command=cmd)


def drehbuch():
    yield sh('write /notiz.md "eins"')
    yield tc("vfs_view", path="/notiz.md")
    yield {"content": "Ich denke kurz nach.", **tc("think", thought="Was fehlt?")}
    yield {"tool_calls": [{"name": "vfs_shell", "arguments": {"reason": "a", "command": "ls /"}},
                          {"name": "gross", "arguments": {"n": 1}}]}
    for i in range(2, 45):
        yield (tc("gross", n=i) if i % 3 else sh(f'write /global/g/d{i % 4}.txt "Stand {i}"') if i % 2
               else sh(f"cat /global/g/d{(i + 1) % 4}.txt"))
    yield tc("final_answer", answer="Lauf 1 fertig", success=True)
    yield sh("cat /notiz.md")
    yield tc("final_answer", answer="Lauf 2 fertig", success=True)
    yield sh("ls /global/g")
    yield sh("cat /global/g/d3.txt")
    yield sh("wc /notiz.md")
    yield tc("gross", n=99)
    yield tc("final_answer", answer="Resume fertig", success=True)


def gross(n: int = 0) -> str:
    """grosse, feste Ausgabe"""
    if n == 1:
        time.sleep(0.3)                     # laeuft parallel zu einem anderen Tool: Reihenfolge festhalten
    return "\n".join(f"{n}:{i}:" + hashlib.md5(f"{n}{i}".encode()).hexdigest() for i in range(300))


ids = {}
HEX = re.compile(r"\b(?:mock_)?[0-9a-f]{8}\b")


def norm(x):
    if isinstance(x, dict):
        return {str(k): norm(v) for k, v in x.items() if k not in
                ("t_start", "t_end", "duration_s", "ttft_s", "tokens_per_sec", "t_first_token", "avg_ttft_s",
                 "total_llm_time_s", "total_tool_time_s", "timestamp", "narrator_msg")}
    if isinstance(x, (list, tuple)):
        return [norm(v) for v in x]
    if not isinstance(x, (str, int, float, bool, type(None))):
        x = str(x)
    if isinstance(x, str):
        x = x.replace(HOME, "<HOME>")
        x = re.sub(r"\d\d\.\d\d\.\d{4}: ?\d\d\.\d\d|\d{4}-\d\d-\d\d[T ]\d\d:\d\d(:\d\d(\.\d+)?)?", "<ZEIT>", x)
        return HEX.sub(lambda m: ids.setdefault(m[0], f"<id{len(ids)}>"), x)
    return x


calls, chunks = [], []


class Router(MockRouter):
    def __init__(self):
        super().__init__(list(drehbuch()))

    async def stream(self, *, messages=None, tools=None, **kw):
        if kw.get("tool_choice") == "none" or not tools:                # think: eigener Hilfsaufruf
            calls.append(norm({"think": messages}))
            self.queue.appendleft("Gedanke: weiter so.")
        else:
            calls.append(norm({"messages": messages, "tools": tools}))
        async for c in super().stream(**kw):
            yield c

    async def complete(self, *, messages=None, **kw):                   # Nachlauf im Hintergrund
        self.queue.appendleft("GOAL: x\nDONE: ok\nFILES: none\nTOOLS: none\nNEXT: none")
        return await super().complete(**kw)


async def main():
    agent = FlowAgent(AgentModelData(name="golden", fast_llm_model="openrouter/mock/mock",
                                     complex_llm_model="openrouter/mock/mock", enable_docker=False,
                                     enable_lsp=False), auto_load_checkpoint=False)
    agent.add_tool(gross, "gross", category=["core"])
    agent._router = Router()
    eng, runs = agent._get_execution_engine(), []

    async def lauf(stream):
        async for c in stream:
            chunks.append(norm(c))
        await eng.wait_all_pending_finalizes()
        await asyncio.sleep(2)                  # Lernen im Hintergrund schreibt nach /global/.memory

    for q in ("Erster Auftrag", "Zweiter Auftrag"):
        await lauf(agent.a_stream(q, session_id="g", max_iterations=60))
        runs.append(eng._session_last_run["g"])
    fn, ctx = await eng.execute_stream("Dritter Auftrag", "h", max_iterations=2)
    await lauf(fn(ctx))
    fn, ctx = await eng.resume(ctx.run_id, max_iterations=9, content="mach weiter", stream=True)
    await lauf(fn(ctx))
    runs.append(ctx.run_id)
    proto = [norm(agent.obs.get_run(r).to_dict()) for r in runs]
    schritte = [s for p in proto for s in p.pop("steps")]
    json.dump({"LLM-Aufrufe": calls, "Stream": chunks, "Protokoll": proto, "Protokoll-Schritte": schritte},
              open(OUT, "w"), ensure_ascii=False)
    print("OK", len(calls), "Aufrufe", len(chunks), "Ereignisse", len(schritte), "Schritte", file=sys.stderr, flush=True)
    shutil.rmtree(HOME, ignore_errors=True)
    os._exit(0)


asyncio.run(main())
