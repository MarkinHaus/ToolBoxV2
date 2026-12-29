"""Eine kleine echte Anwendung fuer die tb_web-Tests: echte ToolBox-App, echte Mods-Funktionen, FastTB.

Die Kindprozesse laden sie, auch ueber `python -m toolboxv2.tb_web web|bg toolboxv2.tb_web.tests._app:app`.
"""
import asyncio
import os
import time
from pathlib import Path

from toolboxv2 import RequestData, Result, get_app
from toolboxv2.tb_web import FastTB

tb = get_app("web-test")
tb.get_mod("CloudM")
app = FastTB("Test", app_instance=tb)
HOME = Path(os.environ["TB_HOME"])


def note(name, value=""):
    """Zeile in eine Datei: so zaehlt ein Test ueber Prozesse hinweg, auch nach einem Absturz."""
    with open(HOME / f"{name}.log", "a", encoding="utf-8") as f:
        f.write(f"{os.getpid()} {value}\n")


def login(name, level=1):
    """Echtes Konto in CloudM anlegen -> echtes Zugangstoken."""
    from toolboxv2.mods.CloudM.auth.jwt_tokens import _generate_tokens
    from toolboxv2.mods.CloudM.auth.models import UserData
    from toolboxv2.mods.CloudM.auth.user_store import _save_user
    user = UserData(user_id=f"id-{name}", username=name, email=f"{name}@example.test", level=level)
    asyncio.run(_save_user(tb, user))
    return _generate_tokens(user)["access_token"]


# ---------------------------------------------------------------- Mod-Funktionen

for _mod in ("Probe", "Offen", "ToolBox", "Stufe", "CloudM.Extra"):
    @tb.tb(mod_name=_mod, name="hallo", api=True)
    def _hallo(name="x"):
        return Result.ok({"hallo": name})

    @tb.tb(mod_name=_mod, name="open_hallo", api=True)
    def _open_hallo(name="x"):
        return Result.ok({"hallo": name})


@tb.tb(mod_name="Probe", name="intern", api=False)
def _intern():
    return "geheim"


@tb.tb(mod_name="Probe", name="open_intern", api=False)
def _open_intern():
    return "geheim"


@tb.tb(mod_name="Probe", name="open_wer", api=True, request_as_kwarg=True)
def _wer(request: RequestData = None):
    return Result.ok({"user": request.session.user_id})


@tb.tb(mod_name="Probe", name="open_strom", api=True)
async def _strom(n=3):
    async def gen():
        for i in range(int(n)):
            yield {"i": i}
            await asyncio.sleep(0.05)
    return Result.sse(gen())


async def _ws_echo(payload=None, conn_id=None, session=None, request=None, **_):
    await tb.ws_send(conn_id, {"mod": payload})     # Mods antworten selbst, ihr Rueckgabewert zaehlt nicht


for _mod, _name in (("Probe", "echo"), ("Probe", "open_echo"), ("ToolBox", "echo")):
    @tb.tb(mod_name=_mod, websocket_handler=_name)
    def _register(app=None):
        return {"on_message": _ws_echo}


# ---------------------------------------------------------------- HTTP und SSE

@app.get("/frei", auth=False)
def frei():
    return {"ok": True}


@app.get("/zu", auth=True)
def zu():
    return {"ok": True}


@app.get("/normal")
def normal():
    return {"ok": True}


@app.get("/oeffentlich")
def open_seite():
    return {"ok": True}


@app.get("/wer", auth=False)
def wer(session, request):
    return {"user": session.user_id, "level": session.level, "ip": request.client_ip}


@app.get("/mal/{a}/{b}", auth=False)
def mal(a: int, b: int, plus: int = 0):
    return {"r": a * b + plus}


@app.post("/post", auth=False)
def post(name):
    return {"name": name}


@app.post("/upload", auth=False)
def upload(request):
    f = request.files["datei"]
    return {"name": f.filename, "size": len(Path(f.temp_path).read_bytes()) if f.temp_path else f.size}


@app.get("/kaputt", auth=False)
def kaputt():
    raise ValueError("mit Absicht")


@app.get("/schlaf/{s}", auth=False)
async def schlaf(s: float):
    await asyncio.sleep(s)
    return {"s": s}


@app.get("/blockiert/{s}", auth=False)
async def blockiert(s: float):
    time.sleep(s)               # der Fehler, den Entwickler machen: blockiert in async def
    return {"s": s}


@app.sse("/ticks", auth=False)
async def ticks(n: int = 3, pause: float = 0.05):
    try:
        for i in range(n):
            yield {"event": "tick", "id": str(i), "data": {"i": i}}
            await asyncio.sleep(pause)
    finally:
        note("ticks_ende")


# ---------------------------------------------------------------- WS

class _Echo:
    async def on_connect(self, conn_id, session):
        note("ws_auf", conn_id)

    async def on_message(self, payload, conn_id, session, request):
        note("ws_nachricht", conn_id)
        if isinstance(payload, dict) and "pause" in payload:
            await asyncio.sleep(payload["pause"])
        if payload == "wer":
            return {"user": session["user_id"], "id": conn_id}
        if isinstance(payload, dict) and "raum" in payload:
            await tb.ws_join_channel(conn_id, payload["raum"])
            return {"drin": payload["raum"]}
        return {"echo": payload, "params": session["params"]}

    async def on_disconnect(self, conn_id, session):
        note("ws_zu", conn_id)


app.websocket("/ws/frei", auth=False)(_Echo)
app.websocket("/ws/raum/{name}", auth=False)(_Echo)
app.websocket("/ws/zu", auth=True)(_Echo)
app.websocket("/ws/normal")(_Echo)
app.websocket("/ws/open_normal")(_Echo)


# ---------------------------------------------------------------- Laeufe

@app.background("rechnen")
async def rechnen(run, n, s=0.02, log="", reihe=None):
    """n Schritte, jeder gesichert."""
    if reihe is not None:
        note("reihe", reihe)
    done = run.state or 0
    while done < n:
        await asyncio.sleep(s)
        if log:
            note(log, done)
        done += 1
        await run.save(done)
        run.progress(done / n, f"Schritt {done}")
    return done


@app.background("viele", parallel=8)
async def viele(run, n, s=0.2, log=""):
    return await rechnen(run, n, s, log)


@app.background("stumm")
async def stumm(run, s):
    """Sichert nie einen Stand."""
    note("stumm")
    await asyncio.sleep(s)
    return "fertig"


@app.background("sync")
def sync_(run, n):
    for i in range(n):
        time.sleep(0.02)
        run.save(i + 1)
    return n


@app.background("wirft")
async def wirft(run):
    raise ValueError("mit Absicht")


@app.background("nicht_json")
async def nicht_json(run):
    return object()


@app.background("knapp", limit_s=0.5)
async def knapp(run):
    await asyncio.sleep(30)


@app.background("eigensinn")
async def eigensinn(run, s):
    """Laeuft nach einem Einfrieren weiter und versucht zu sichern."""
    try:
        for i in range(200):
            await asyncio.sleep(s)
            await run.save(i)
            note("eigensinn", i)
    except (Exception, asyncio.CancelledError) as e:    # RunLost von save() oder vorher schon abgebrochen
        note("eigensinn_ende", type(e).__name__)
        raise


@app.background("meldet")
async def meldet(run, n):
    for i in range(n):
        run.progress(i / n, str(i))
    return n


@app.get("/start", auth=False)
async def start_():
    run = await app.runs.start("rechnen", n=2)
    return {"id": run.id}
