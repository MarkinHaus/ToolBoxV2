"""Messung zu OODA1_analyse.md: A = Webserver mit OBS, B = Agentenprozess am selben TB_HOME, beide echt.

Aus dem Repo-Ordner: python docs/devdocs/tb_way/tb_web_push/messung.py   (braucht das gebaute tbjs/dist)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from toolboxv2.tb_web.tests._helpers import WebCase, Ws
SETUP = '''
import time, asyncio, json, os
from toolboxv2.mods.isaa.extras.live_obs_server import app as obs, LiveObsHub, register_agent_obs
from toolboxv2.mods.isaa.base.Agent.observability import ObservabilityLayer
'''
RUN = '''
def run(name, steps, kb):
    o = ObservabilityLayer(name, str(HOME / "Agents_{pid}" / name / "obs"))
    register_agent_obs(o)
    sizes = []
    hub = LiveObsHub.get()
    if not hasattr(hub, "_orig"):
        hub._orig = hub._do_broadcast
        async def spy(m):
            t = time.perf_counter(); await hub._orig(m)
            hub.log.append((m["type"], len(json.dumps(m)), round((time.perf_counter() - t) * 1000)))
        hub._do_broadcast = spy
    hub.log = []
    async def go():
        o.begin_run("r-" + name, "frage")
        msgs = [{"role": "system", "content": "s" * 20000}]
        for i in range(steps):
            msgs.append({"role": "tool", "content": (str(i) + " \\n") * (kb * 1024 // 4), "tool_call_id": str(i)})
            o.begin_step(i); o.record_llm_start("m", list(msgs)); o.record_llm_end(1, 1, output_text="ok"); o.end_step()
            await asyncio.sleep(0.05)
        o.end_run(True, "fertig")
        await asyncio.sleep(3)
    asyncio.run(go())
    return {"log": hub.log, "disk": os.path.getsize(o._run_path("r-" + name))}
'''
class C(WebCase): pass
C.setUpClass()
try:
    a, b = C.spawn(2)
    for p in (a, b):
        p.do(SETUP); p.do("from toolboxv2.tb_web.ws import hub as webhub"); p.do(RUN.replace("{pid}", str(p.pid)))
    a.do('assert not app.mount_app(obs, "/obs", "o")')
    a.serve()
    ws = Ws(a.port, "/ws/live_obs")
    ws.send({"type": "get_snapshot"}); print("snapshot:", ws.recv()["type"])
    def drain():
        got = {}
        while True:
            try: m = ws.recv(1.5)
            except Exception as e: return got
            got[m["type"]] = got.get(m["type"], 0) + 1
    print("Kanaele in A:", a("{k: len(v) for k, v in webhub().conns._channel_connections.items()}"))
    r = a("run('klein-a', 3, 1)", 60); print("1 gleicher Prozess, klein :", r["log"], "Browser bekam", drain())
    r = b("run('klein-b', 3, 1)", 60); print("2 fremder Prozess, klein :", r["log"], "Browser bekam", drain())
    b.do("webhub().install(tb)")                # ab hier hat B die Bruecke, wie mit eigenem Webserver
    a.do("cid = webhub().conns.get_all_connections()[0].conn_id; webhub().conns.join_channel(cid, '/ws/live_obs')")
    r = a("run('klein-a2', 3, 1)", 60); print("3 = 1, aber beigetreten  :", "Browser bekam", drain())
    r = b("run('klein-b2', 3, 1)", 60); print("4 = 2, aber beigetreten  :", "Browser bekam", drain())
    r = b("run('gross-b', 40, 30)", 120)
    print("5 fremd, gross, beigetreten: Browser bekam", drain(), "Datei", r["disk"])
    print("  Groesse Schritt 1/10/20/40:", [r["log"][i][1] for i in (1, 10, 20, 40)], "Ende:", r["log"][-1])
    print("  >1 MiB:", sum(x[1] > 1 << 20 for x in r["log"]), "von", len(r["log"]))
    err = b.stderr(); print("  Log B:", err.count("MessageTooLarge"), [l for l in err.splitlines() if "MessageTooLarge" in l][-1:])
    print("6 Ende ganz / ohne Prompts / ohne Schritte:", b('''(lambda o: (lambda d: [len(json.dumps(d)), len(json.dumps({**d, "steps": [{**s, "llm": {**s["llm"], "input_messages": None}} for s in d["steps"]]})), len(json.dumps({k: v for k, v in d.items() if k != "steps"}))])(o.get_run("r-gross-b").to_dict()))(LiveObsHub.get()._registered["gross-b"])'''))
    a.do('''
from toolboxv2.tb_web import _wire
got = []
_wire.com().on_stream("probe.push", lambda s: got.append(len(s.read())))
''')
    addr = a("_wire.com().get_address()")
    b.do("from toolboxv2.tb_web import _wire; import io; data = b'x' * 8609801; _wire.com().get_address()")
    b.do(f"t = time.perf_counter(); _wire.com().send_stream({addr!r}, 'probe.push', io.BytesIO(data)); dt = time.perf_counter() - t")
    print("7 send_stream 8,6 MB:", round(b("dt") * 1000), "ms, empfangen", a("got"))
    b.do("t = time.perf_counter(); n = _wire.com().send('web.push', {'op': 'send', 'channel': 'niemand', 'data': 'x' * 1000, 'id': 'q'}); dt = time.perf_counter() - t")
    print("8 kleine Nachricht an Kanal ohne Zuhoerer: erreicht", b("n"), "Prozesse,", round(b("dt") * 1000, 1), "ms")
    ws.close()
finally:
    C.doClassCleanups()
