"""Kindprozess: laedt Mods und Flows, fuehrt sie aus, streamt Ausgabe (specs E16, §7).

Protokoll, je Zeile ein JSON. Hinein: {"cmd": "run", "run_id", "item", "args", "who"}, {"cmd": "stop", "run_id"}.
Heraus: {"type": "started" | "output" | "result" | "error" | "stopped", "run_id", …}.
Endet stdin, beendet sich der Prozess: er ueberlebt den Server nie.

`call()` nutzen auch `tb -m <ablauf>` und das Terminal-Menue, ohne Kindprozess.
"""
import asyncio
import contextvars
import functools
import importlib
import importlib.util
import json
import os
import re
import sys
import threading
import time
import types
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..lang import T
from . import blocks as B
from . import catalog as C
from . import shapes
from . import webrequest as W

MAX_DEPTH = 10  # Ablauf ruft Ablauf
_run = contextvars.ContextVar("localui_run", default=None)
_who = contextvars.ContextVar("localui_who", default=None)  # signed-in person who started the run
_depth = contextvars.ContextVar("localui_depth", default=0)
_ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_HTML = re.compile(r"\s*<(!doctype|[a-z][a-z0-9]*)[\s>/]", re.I)
_BASE = "toolboxv2.mods."

_pool = ThreadPoolExecutor(32, thread_name_prefix="localui")
_busy = Counter()  # Laeufe, deren Thread noch arbeitet
_stamps, _owners = {}, {}


async def _in_thread(fn):
    """Blockierendes in einen Thread, damit Stopp und andere Laeufe weitergehen."""
    rid = _run.get()
    _busy[rid] += 1

    def work():
        try:
            return fn()
        finally:
            _busy[rid] -= 1
    return await asyncio.get_running_loop().run_in_executor(_pool, contextvars.copy_context().run, work)


# ---------------------------------------------------------------- Mods

def _loaded_files(load):
    return {n: Path(m.__file__) for n, m in list(sys.modules.items())
            if (n == _BASE + load or n.startswith(_BASE + load + ".")) and getattr(m, "__file__", None)}


def _stamp(load):
    out = {}
    for n, f in _loaded_files(load).items():
        st = f.stat() if f.exists() else None
        out[n] = st and (st.st_mtime_ns, st.st_size)
    return out


async def _forget(app, load):
    """Geaenderten Mod entladen, damit der naechste Import die neue Datei liest."""
    for owner in _owners.pop(load, {load}):
        await app.a_remove_mod(owner, delete=True)
        app.modules.pop(owner, None)
    for n, f in _loaded_files(load).items():
        # Der Bytecode gilt als gueltig, wenn Groesse und Sekunde gleich sind: schnelle Aenderung ginge unter.
        Path(importlib.util.cache_from_source(str(f))).unlink(missing_ok=True)
        sys.modules.pop(n, None)
    _stamps.pop(load, None)


def _mod_file(owner):
    """Dateiname zum Mod: meist gleich, sonst (Name = "Anders") aus dem Katalog."""
    from toolboxv2.utils.system.code_paths import roots
    name = owner.split(".")[0]
    if any((Path(r["mods"]) / p).is_file() for r in roots() for p in (f"{name}.py", f"{name}/__init__.py")):
        return name
    return next((i["load"] for i in C.load()["items"] if i["kind"] == "function" and i["mod"] == owner), name)


async def _ensure_mod(app, owner, item=None):
    load = item["load"] if item else next((k for k, s in _owners.items() if owner in s), None)
    if load is None:
        if owner in app.functions:
            return  # nicht von hier geladen: ein Mod des Pakets, aendert sich zur Laufzeit nicht
        load = _mod_file(owner)
    if load in _stamps and _stamps[load] != _stamp(load):
        await _forget(app, load)
    if load in _stamps or owner in app.functions:
        return
    from toolboxv2 import mods
    from toolboxv2.utils.system.code_paths import link_mods
    link_mods(mods)
    importlib.invalidate_caches()
    before = set(app.functions)
    try:
        importlib.import_module(_BASE + load)  # zeigt den echten Fehler; app.get_mod verschluckt ihn
    except (Exception, SystemExit) as e:
        raise RuntimeError(T("Mod {0} lädt nicht: {1}: {2}", load, type(e).__name__, e)) from e
    app.get_mod(load)
    if item is None or item.get("editable"):
        _owners[load], _stamps[load] = set(app.functions) - before | {load}, _stamp(load)


@functools.lru_cache(512)
def _asks(rid, name):
    """What the function wants from a request. Read once per run: a loop calls it many times."""
    return (C.find(C.load(), "function", name) or {}).get("request")


def _with_request(name, args, item):
    """args with a real request object where the function takes one."""
    rid = _run.get()
    asks = item["request"] if item else _asks(rid, name) if rid else _asks.__wrapped__(rid, name)
    if not asks:
        return args
    if not W.allowed(asks["level"], _who.get()):
        raise RuntimeError(T("{0} braucht eine Anmeldung ab Level {1}", name, asks['level']))
    given = args.get("request")
    rest = {k: x for k, x in args.items() if k != "request"}
    if given is None and not asks["needed"]:
        return rest
    return {**rest, "request": W.build(given, _who.get(), "/api/" + name.replace(".", "/"))}


async def _function(app, name, args, item=None):
    owner, _, fn = name.rpartition(".")
    await _ensure_mod(app, owner, item)
    entry = app.functions.get(owner, {}).get(fn) or {}
    if "request" in args or not entry or "request" in (entry.get("params") or ()):  # no entry: loaded by the call
        args = _with_request(name, args, item)
    args = shapes.build(entry.get("func"), args)

    def go():
        return app.a_run_any((owner, fn), get_results=True, kwargs_=args)
    if not entry or asyncio.iscoroutinefunction(entry.get("func")):
        return await go()
    return await _in_thread(lambda: asyncio.run(go()))


# ---------------------------------------------------------------- Flows

def _flow_path(name):
    """Schneller Weg ueber den Dateinamen, sonst der ganze Katalog."""
    from toolboxv2.utils.system.code_paths import roots
    for r in roots():
        p = Path(r["flows"]) / f"{name}.py"
        if p.is_file() and re.search(rf"^NAME\s*=\s*['\"]{re.escape(name)}['\"]", p.read_text(encoding="utf-8-sig"),
                                     re.M):
            return p
    item = C.find(C.load(), "flow", name)
    if not item:
        raise RuntimeError(T("Ablauf {0!r} gibt es nicht", name))
    return Path(item["path"])


async def _flow(app, name, args, item=None, on_step=None):
    """Immer frisch aus der Datei. Bloecke liefern {"type", "value"}, Code seinen Rueckgabewert."""
    if _depth.get() >= MAX_DEPTH:
        raise RuntimeError(T("Abläufe rufen sich mehr als {0}-mal ineinander auf", MAX_DEPTH))
    _depth.set(_depth.get() + 1)
    path = Path(item["path"]) if item else _flow_path(name)
    text = path.read_text(encoding="utf-8-sig")
    own = B.read_flow(text)
    if own:
        return await B.run(own["blocks"], args, lambda kind, target, a: call(app, kind, target, a),
                           on_step=on_step)
    module = types.ModuleType(path.stem)
    module.__file__ = str(path)
    exec(compile(text, str(path), "exec"), module.__dict__)
    if asyncio.iscoroutinefunction(module.run):
        return await module.run(app, app.args_sto, **args)
    return await _in_thread(lambda: module.run(app, app.args_sto, **args))


# ---------------------------------------------------------------- gemeinsamer Einstieg

def _value(res):
    """Result auspacken; ein Fehler darin ist ein Fehler des Laufs."""
    if hasattr(res, "as_result"):
        res = res.as_result()
    if not (hasattr(res, "is_error") and hasattr(res, "result")):
        return res, None
    if res.is_error():
        text = getattr(res.info, "help_text", "") or getattr(res.result, "data_info", "") or T("Fehler ohne Text")
        raise RuntimeError(str(text))
    data, kind = res.result.data, str(res.result.data_type or "")
    if kind == "special_html":
        return data["html"], "html"
    return data, "html" if kind == "html" else None


async def call(app, kind, name, args):
    """Funktion oder Ablauf ausfuehren, Ergebnis als einfacher Wert. Kopiert den Kontext je Aufruf (Tiefe)."""
    async def go():
        if kind == "function":
            return _value(await _function(app, name, args))[0]
        out = await _flow(app, name, args)
        return out["value"] if _typed(out) else _value(out)[0]
    return await asyncio.create_task(go())


def _typed(x):
    return isinstance(x, dict) and x.keys() == {"type", "value"} and x["type"] in (*B.FORMATS, "json")


def output(res):
    """Rueckgabewert -> {"type", "value"}; HTML wird erkannt, Unbekanntes als Text gezeigt."""
    if _typed(res):
        return res
    if callable(own := getattr(res, "_repr_html_", None)) and not isinstance(res, type):  # data that can show itself, as in Jupyter
        return {"type": "html", "value": str(own())}
    value, kind = _value(res)
    if kind == "html" or isinstance(value, str) and _HTML.match(value) and value.rstrip().endswith(">"):
        return {"type": "html", "value": str(value)}
    if isinstance(value, str):
        return {"type": "text", "value": value}
    try:
        json.dumps(value)
        return {"type": "json", "value": value}
    except (TypeError, ValueError):
        return {"type": "text", "value": str(value)}


class Steps:
    """What each block of a run did. A loop reports at most five times a second, the end always counts."""
    PREVIEW = 4000

    def __init__(self, send):
        self.send, self.all, self.told = send, {}, {}

    def __call__(self, block, status, value, seconds):
        s = self.all.setdefault(block, {"status": status, "seconds": 0, "count": 0, "kind": None, "size": None})
        s["status"] = status
        if status != "running":
            s["seconds"], s["count"] = round(s["seconds"] + seconds, 3), s["count"] + 1
            s["kind"], s["size"] = self.kind(value) if status == "ok" else (None, None)
        now = time.monotonic()
        if status == "error" or s["count"] < 2 or now - self.told.get(block, 0) > 0.2:
            self.told[block] = now
            self.send(type="step", block=block, preview=self.preview(value) if status == "ok" else None, **s)

    @staticmethod
    def kind(x):
        if x is None:
            return "none", None
        for types_, name in ((bool, "bool"), ((int, float), "number"), (str, "text"), ((list, tuple), "list"), (dict, "dict")):
            if isinstance(x, types_):
                return name, len(x) if name in ("text", "list", "dict") else None
        return "object", None

    @classmethod
    def preview(cls, x):
        if not isinstance(x, str):
            try:
                x = json.dumps(x, ensure_ascii=False)
            except (TypeError, ValueError):
                x = str(x)
        return x if len(x) <= cls.PREVIEW else x[:cls.PREVIEW] + " …"


# ---------------------------------------------------------------- isaa

async def ask(app, agent_name, text):
    await _ensure_mod(app, "isaa")
    isaa = app.get_mod("isaa")
    await isaa.init_isaa()
    agent = await isaa.get_agent(agent_name)
    # Text aus dem Internet darf keinen Dauerauftrag anlegen (specs §4a).
    for tool in ("createJob", "resumeJob", "fireJob"):
        agent.tool_manager.unregister(tool)
    answer = await isaa.run_agent(agent_name, text, session_id="localui")
    if hasattr(answer, "is_error"):
        answer = _value(answer)[0]
    if not str(answer or "").strip():
        raise RuntimeError(T("Keine Antwort vom Modell"))
    return {"type": "text", "value": str(answer)}


# ---------------------------------------------------------------- Prozess

class _Tee:
    """stdout: gehoert die Ausgabe zu einem Lauf, geht sie an ihn, sonst in das Protokoll des Prozesses."""
    encoding, errors = "utf-8", "replace"

    def __init__(self, real, send):
        self.real, self.send, self.parts = real, send, {}

    def write(self, text):
        rid = _run.get()
        if rid is None:
            return self.real.write(text)
        buf = self.parts.get(rid, "") + text
        done, nl, rest = buf.rpartition("\n")
        if len(rest) > 4000:
            done, nl, rest = buf, "", ""
        self.parts[rid] = rest
        if done or nl:
            self.send(type="output", run_id=rid, text=_ANSI.sub("", done + nl))
        return len(text)

    def finish(self, rid):
        if rest := self.parts.pop(rid, ""):
            self.send(type="output", run_id=rid, text=_ANSI.sub("", rest))

    def flush(self):
        self.real.flush()

    def isatty(self):
        return False

    def fileno(self):
        return self.real.fileno()


async def _serve(prefix, lines, send, tee):
    from toolboxv2 import get_app
    app = get_app(from_="localUI.runner", name=prefix)
    type(app).sprint = lambda self, text="", *a, **k: False  # keine "System$…"-Vorsilbe in der Ausgabe
    app._web_context = ""  # Result.html haengt sonst die Seite von SimpleCore davor
    app.loop = loop = asyncio.get_running_loop()
    queue, tasks = asyncio.Queue(), {}

    def read():
        for line in lines:
            loop.call_soon_threadsafe(queue.put_nowait, json.loads(line))
        # Server weg: sauber beenden, spaetestens nach 3 s hart. Ein haengender Mod haelt nichts auf.
        threading.Timer(3, os._exit, (0,)).start()
        loop.call_soon_threadsafe(queue.put_nowait, None)
    threading.Thread(target=read, daemon=True).start()

    async def one(m):
        rid, item = m["run_id"], m["item"]
        _run.set(rid)
        _who.set(m.get("who"))
        send(type="started", run_id=rid)
        steps = Steps(lambda **m: send(run_id=rid, **m))
        try:
            if item["kind"] == "ask":
                res = await ask(app, item["name"], m["args"]["text"])
            elif item["kind"] == "function":
                res = await _function(app, item["name"], m["args"], item)
            else:
                res = await _flow(app, item["name"], m["args"], item, steps)
            end = {"type": "result", "output": output(res)}
        except asyncio.CancelledError:
            while _busy[rid]:  # erst melden, wenn wirklich nichts mehr laeuft; sonst beendet der Server uns
                await asyncio.sleep(0.05)
            end = {"type": "stopped"}
        except (Exception, SystemExit) as e:
            end = {"type": "error", "error": str(e) or type(e).__name__, "block": getattr(e, "block", None)}
        _busy.pop(rid, None)
        tee.finish(rid)
        send(run_id=rid, steps=steps.all, **end)

    while (m := await queue.get()) is not None:
        if m["cmd"] == "run":
            t = tasks[m["run_id"]] = asyncio.create_task(one(m))
            t.add_done_callback(lambda t, rid=m["run_id"]: (
                tasks.pop(rid, None), t.cancelled() and send(type="stopped", run_id=rid)))
        elif t := tasks.get(m["run_id"]):
            t.cancel()
    await app.a_exit()


def main(prefix="main"):
    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Strg+C gilt dem Server, der beendet uns ueber stdin
    out = os.fdopen(os.dup(1), "w", encoding="utf-8")
    lines = os.fdopen(os.dup(0), "r", encoding="utf-8")
    os.dup2(2, 1)
    os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
    lock = threading.Lock()

    def send(**m):
        with lock:
            out.write(json.dumps(m) + "\n")
            out.flush()
    sys.stdout = sys.stderr = tee = _Tee(sys.__stderr__, send)
    try:
        asyncio.run(_serve(prefix, lines, send, tee))
    finally:
        os._exit(0)
