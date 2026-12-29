"""Laeufe, Verlauf, Ausloeser und Dateien: die Logik hinter den Routen, auch fuer das Terminal-Menue."""
import collections
import json
import keyword
import os
import queue
import re
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

from toolboxv2.tb_logger import get_logger
from toolboxv2.tb_manifest._fileio import atomic_write_text

from ..lang import N_, T
from . import blocks as B
from . import catalog as C
from . import functions as F
from . import commands, tips, triggers
from .commands import Commands
from .outbox import Outbox
from .problem import Problem
from .store import Store, new_id

TIMEOUT, GRACE = 300, 3
MASK = "•••"
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}")
_RESERVED = {"con", "prn", "aux", "nul", *(f"{d}{i}" for d in ("com", "lpt") for i in range(1, 10))}  # Windows
FLOW_CODE = N_('''"""{title}"""
NAME = "{name}"


async def run(app, args_sto=None, wer: str = "Welt", **kwargs):
    # Rückgabe: Text, Zahl, Liste oder HTML. Parameter erscheinen als Formular.
    return f"Hallo {{wer}}"
''')


def check_name(name):
    if not isinstance(name, str) or not _NAME.fullmatch(name) or keyword.iskeyword(name) or name.lower() in _RESERVED:
        raise Problem(400, T("Name: Buchstaben, Ziffern und _, höchstens 64 Zeichen, nicht mit einer Ziffer beginnend"))
    return name


def check_timeout(seconds):
    if seconds is not None and (type(seconds) not in (int, float) or not 0 < seconds <= 86400):
        raise Problem(400, T("Zeitgrenze: 1 bis 86400 Sekunden"))
    return seconds


def now():
    return datetime.now()


def store_id(prefix):
    """Dieselbe id wie die App mit diesem Namen, damit Browser, Terminal und Desktop dasselbe zeigen."""
    from toolboxv2.tb_data.cli import default_app_id
    from toolboxv2.tb_manifest import data_root
    f = data_root() / "last-app-prefix.txt"
    last = (f.read_text(encoding="utf-8").strip() if f.is_file() else "") or "main"
    return prefix + default_app_id().removeprefix(last)


class Files:
    """Katalog, Mods und Ablaeufe auf der Platte. Laeuft auch ohne Server (isaa-Tools)."""

    def __init__(self, prefix="main"):
        self.prefix = prefix
        self.store = Store(store_id(prefix))

    def isaa_on(self):
        return self.store.state()["settings"]["isaa"] and commands.isaa_feature()

    def catalog(self):
        """Fuer die Anzeige: ohne isaa, wenn es aus ist (E22)."""
        cat = C.load()
        if self.isaa_on():
            return cat
        cat = C.hide_isaa(cat)
        return {**cat, "items": [{k: v for k, v in i.items() if k != "by_isaa"} for i in cat["items"]]}

    def item(self, kind, name):
        i = C.find(C.load(), kind, name) if isinstance(kind, str) and isinstance(name, str) else None
        if i is None:
            raise Problem(404, T("{0!r} gibt es nicht", name))
        return i

    def _taken(self, kind, name):
        from toolboxv2.flows import normalize_flow_name as norm
        same = norm if kind == "flow" else str.lower
        return any(i["kind"] == kind and same(i["name"]) == same(name) for i in C.load()["items"])

    def _new_path(self, kind, name):
        from toolboxv2.utils.system.code_paths import home_dirs
        check_name(name)
        folder = home_dirs()[kind == "flow"]
        path = folder / f"{name}.py"
        if self._taken(kind, name) or path.exists() or (folder / name).exists():
            raise Problem(409, T("{0!r} gibt es schon", name))
        return path

    def new_flow(self, name, code, title="", copy=None):
        path = self._new_path("flow", name)
        if copy is not None:
            old = self.get_flow(copy)
            text = B.render_flow(name, old["blocks"], title, desc=old.get("desc", ""), timeout=old.get("timeout"))
            atomic_write_text(path, text)
            return path
        text = T(FLOW_CODE).format(name=name, title=title or name) if code else B.render_flow(name, [], title)
        atomic_write_text(path, text)
        return path

    async def new_mod(self, name, template, description):
        path = self._new_path("mod", name)
        if template not in {t["name"] for t in C.templates()}:
            raise Problem(400, T("Vorlage {0!r} gibt es nicht", template))
        from toolboxv2 import get_app
        from toolboxv2.mods.CloudM.ModManager import create_module_from_blueprint
        r = await create_module_from_blueprint(app=get_app("localUI"), module_name=name, module_type=template,
                                               description=str(description or ""), location=str(path.parent),
                                               create_config=False)
        if r.is_error():
            raise Problem(400, r.info.help_text)
        return path if path.exists() else path.with_suffix("") / "__init__.py"

    def _own_flow(self, name, item=None):
        i = item or self.item("flow", name)
        if not (i["editable"] and i.get("blocks")):
            raise Problem(403, T("{0!r} wurde nicht hier erstellt und bleibt unverändert", name))
        return i

    def get_flow(self, name, item=None):
        i = item or self.item("flow", name)
        own = B.read_flow(Path(i["path"]).read_text(encoding="utf-8-sig"))
        if own is None:
            raise Problem(400, T("{0!r} besteht aus Code, nicht aus Blöcken", name))
        return own

    def flow_details(self, name):
        return {"desc": "", "timeout": None, **self.get_flow(name), "versions": self.store.versions(name)}

    def save_flow(self, name, title, blocks, by_isaa=False, create=None, desc=None, timeout=None):
        """create: True = nur neu, False = nur vorhandene, None = beides. desc/timeout None: bleibt, wie es ist."""
        check_name(name)
        check_timeout(timeout)
        cat = C.load()
        old = C.find(cat, "flow", name)
        if old and create is not True:
            path = Path(self._own_flow(name, old)["path"])
            kept = self.get_flow(name, old)
            desc, timeout = kept.get("desc") if desc is None else desc, timeout or kept.get("timeout")
        elif create is False:
            raise Problem(404, T("{0!r} gibt es nicht", name))
        else:
            path = self._new_path("flow", name)
        errors = B.validate(blocks, name=name,
                            functions={i["name"]: i["params"] for i in cat["items"]
                                       if i["kind"] == "function" and i["callable"]},
                            flows={i["name"] for i in cat["items"] if i["kind"] == "flow" and i["callable"]})
        if errors:
            e = errors[0]
            raise Problem(400, f"Block {e['block']}: {e['message']}" if e["block"] else e["message"])
        try:
            text = B.render_flow(name, json.loads(json.dumps(blocks)), str(title or ""), by_isaa,
                                 str(desc or ""), timeout)
        except (TypeError, ValueError) as e:
            raise Problem(400, str(e)) from None
        if path.exists():
            before = path.read_text(encoding="utf-8")
            if before == text:
                return path
            self.store.push_version(name, before)
        atomic_write_text(path, text)
        return path

    def undo_flow(self, name):
        i = self._own_flow(name)
        text = self.store.pop_version(name)
        if text is None:
            raise Problem(404, T("Es gibt keine ältere Fassung"))
        atomic_write_text(Path(i["path"]), text)

    def delete_flow(self, name):
        Path(self._own_flow(name)["path"]).unlink()
        self.store.forget_versions(name)
        self.store.change_triggers(lambda ts: [t for t in ts if name not in (t["flow"], t.get("after"))])
        coll = [c for c in self.store.state()["collection"] if (c["kind"], c["name"]) != ("flow", name)]
        self.store.change_state({"collection": coll})

    def mod(self, name):
        i = self.item("mod", name)
        return C.detail(C.load(), i)

    def _source_path(self, i, file):
        if not i["path"]:
            raise Problem(404, T("Dazu gibt es keinen Quelltext"))
        if not file:
            return Path(i["path"])
        path = C.files(i).get(file) if i["kind"] == "mod" else None  # only names from the list, never a path
        if path is None:
            raise Problem(404, T("{0!r} gehört nicht zu {1!r}", file, i['name']))
        return path

    def source(self, kind, name, file=None):
        i = self.item(kind, name)
        path = self._source_path(i, file)
        return {"text": path.read_text(encoding="utf-8-sig"), "path": str(path), "editable": i["editable"]}

    def new_function(self, mod, name, desc, params, code):
        """Append an exported function to an own mod; a mod that does not exist yet is created."""
        check_name(name)
        cat = C.load()
        old = C.find(cat, "mod", mod) if isinstance(mod, str) else None
        if old and not old["editable"]:
            raise Problem(403, T("{0!r} gehört zum Paket und ist nur lesbar", mod))
        path = Path(old["path"]) if old else self._new_path("mod", mod)
        if C.find(cat, "function", f"{mod}.{name}"):
            raise Problem(409, T("{0}.{1} gibt es schon", mod, name))
        before = path.read_text(encoding="utf-8-sig") if old else F.new_mod(mod)
        try:
            text = F.add_function(before, mod, name, str(desc or ""), params, code)
        except F.Taken as e:
            raise Problem(409, str(e)) from None
        except ValueError as e:
            raise Problem(400, str(e)) from None
        atomic_write_text(path, text)
        return f"{mod}.{name}"

    def save_source(self, kind, name, text, file=None):
        i = self.item(kind, name)
        if not i["editable"]:
            raise Problem(403, T("{0!r} gehört zum Paket und ist nur lesbar", name))
        if not isinstance(text, str):
            raise Problem(400, T("Text fehlt"))
        try:
            C.parse(text)
        except ValueError as e:
            raise Problem(400, str(e)) from None
        path = self._source_path(i, file)
        if kind == "flow":
            self.store.push_version(name, path.read_text(encoding="utf-8-sig"))
        atomic_write_text(path, text)


class Service(Files):
    """Dazu: Laeufe im Kindprozess, Verlauf, Ausloeser."""

    account_sync = None         # set by app.build()

    def __init__(self, prefix="main", schedule=False):
        super().__init__(prefix)
        self.live, self.listeners = {}, []
        self.outbox = Outbox(self._deliver)
        self.cli = Commands(self.store, self._emit)
        self.lock = threading.RLock()
        self.proc, self.log = None, collections.deque(maxlen=60)
        self.closed = threading.Event()
        self.schedule = schedule and self._only_one()
        self.base, self.missed = {}, {}
        if self.schedule:
            seen = self.store.seen()
            for t in self.store.triggers():
                since = datetime.fromisoformat(max(seen or t["since"], t["since"]))
                self.missed[t["id"]] = triggers.missed(t, since, now())
        self._ticker = threading.Thread(target=self._tick, daemon=True, name="localui-tick")
        self._ticker.start()

    def _only_one(self):
        """Zeitplaene laufen nur in einem Prozess je TB_HOME, auch wenn zwei Oberflaechen offen sind."""
        from toolboxv2.tb_manifest import info_dir
        from toolboxv2.tb_manifest._fileio import _try_lock
        info_dir().mkdir(parents=True, exist_ok=True)
        self._lockfile = open(info_dir() / "localui.lock", "a+b")
        try:
            _try_lock(self._lockfile)
            return True
        except OSError:
            get_logger().warning(T("localUI: Zeitpläne laufen schon in einem anderen Fenster"))
            return False

    # ------------------------------------------------------------ Laeufe

    def run(self, kind, name, args=None, timeout=None, trigger="button", depth=0, quiet=None, who=None):
        """who: webrequest.person(session) of the signed-in person who starts it, never from the request body."""
        if kind == "ask":
            item = {"kind": "ask", "name": name, "params": [{"name": "text", "type": "str", "secret": False}]}
        else:
            item = self.item(kind, name)
            if kind not in ("function", "flow"):
                raise Problem(400, T("Nur Funktionen und Abläufe lassen sich ausführen"))
            if not item["callable"]:
                raise Problem(400, item["reason"])
            try:
                args = C.arguments(item, args or {})
            except ValueError as e:
                raise Problem(400, str(e)) from None
        timeout = check_timeout(timeout) or item.get("timeout")
        secret = {p["name"] for p in item["params"] if p["secret"]}
        r = {"id": new_id(), "kind": kind, "name": name, "status": "running", "output": None, "error": None,
             "args": {k: MASK if k in secret else v for k, v in args.items()}, "block": None, "seconds": 0,
             "steps": {}, "trigger": trigger, "started": now().isoformat(timespec="seconds"),
             "_t": time.monotonic(), "_limit": timeout or TIMEOUT, "_depth": depth, "_end": None, "_quiet": quiet,
             "_secrets": [str(args[k]) for k in secret if len(str(args.get(k) or "")) > 3]}
        with self.lock:
            if self.closed.is_set():
                raise Problem(400, T("localUI wird gerade beendet"))
            self.live[r["id"]] = r
            self._send({"cmd": "run", "run_id": r["id"], "item": item, "args": args, "who": who})
            r["_proc"] = self.proc
        return r["id"]

    def value_of(self, kind, name, args, timeout):
        """Run something the page itself needs and wait for it: no entry in the history, no events."""
        known = {p["name"] for p in self.item(kind, name)["params"]}
        done = queue.SimpleQueue()
        self.run(kind, name, {k: v for k, v in args.items() if k in known}, timeout, quiet=done.put)
        try:
            r = done.get(timeout=timeout + 2 * GRACE)
        except queue.Empty:
            raise Problem(504, T("Keine Antwort vom Ablauf")) from None
        if r["status"] != "ok":
            raise Problem(400, r["error"] or T("Der Ablauf ist fehlgeschlagen"))
        return r["output"]["value"]

    def stop(self, run_id):
        if run_id in self.cli.live:
            return self.cli.stop(run_id)
        with self.lock:
            r = self.live.get(run_id)
            if r is None:
                raise Problem(404, T("Dieser Lauf ist schon beendet"))
            self._abort(r, "stopped", T("Gestoppt"))

    def runs(self):
        with self.lock:
            live = [self._public(r) for r in self.live.values() if not r["_quiet"]] + self.cli.runs()
        ids = {r["id"] for r in live}
        rows = sorted(live + [r for r in self.store.runs() if r["id"] not in ids], key=lambda r: r["id"], reverse=True)
        if not self.isaa_on():
            rows = [r for r in rows if r["kind"] != "ask" and not r["name"].lower().startswith("isaa")]
        return rows[:200]

    def brief_runs(self):
        """The list without long results: 200 runs with full logs are tens of megabytes. run_of() has the rest."""
        def short(r):
            value = (r.get("output") or {}).get("value")
            long = value is not None and len(value if isinstance(value, str) else json.dumps(value)) > 2000
            return {**r, "output": None, "cut": True} if long else r
        return [short(r) for r in self.runs()]

    def run_of(self, run_id):
        r = next((r for r in self.runs() if r["id"] == run_id), None)
        if r is None:
            raise Problem(404, T("Diesen Lauf gibt es nicht mehr"))
        return r

    @staticmethod
    def _public(r):
        return {k: v for k, v in r.items() if not k.startswith("_")}

    def _abort(self, r, status, message):
        """Erst bitten; laeuft der Code nach GRACE Sekunden noch, wird der Prozess beendet."""
        if r["_end"] is None:
            r["_end"] = status, message, time.monotonic() + GRACE
            self._send({"cmd": "stop", "run_id": r["id"]})

    @staticmethod
    def _mask(r, x):
        """Secret arguments must not show up in a result, a message or a step."""
        for s in r["_secrets"]:
            x = json.loads(json.dumps(x).replace(json.dumps(s)[1:-1], MASK))
        return x

    def _finish(self, r, status, output=None, error=None, block=None, steps=None):
        with self.lock:
            if self.live.pop(r["id"], None) is None:
                return
            output, error = self._mask(r, output), self._mask(r, error)
            r.update(status=status, output=output, error=error, block=block, steps=steps or r["steps"], seconds=round(time.monotonic() - r["_t"], 2))
            run = self._public(r)
        if r["_quiet"]:
            return r["_quiet"](run)
        self.store.save_run(run)
        self._emit({"type": "result" if status == "ok" else "error", "run_id": r["id"], "status": status,
                    "output": output, "error": error, "block": block, "steps": r["steps"]})
        if self.schedule and r["kind"] == "flow" and not self.closed.is_set():
            for t in triggers.followers(self.store.triggers(), r["name"], status, r["_depth"]):
                self._fire(t, "after", r["_depth"] + 1)

    # ------------------------------------------------------------ Kindprozess

    def _send(self, msg):
        with self.lock:
            if self.proc is None or self.proc.poll() is not None:
                self._start()
            try:
                self.proc.stdin.write(json.dumps(msg) + "\n")
                self.proc.stdin.flush()
            except OSError:
                pass  # gerade gestorben: _read() meldet jedem offenen Lauf den Absturz

    def _start(self):
        # Ohne den aktuellen Ordner im Suchpfad: dort liegende Dateien duerfen keine Module verdecken.
        root = str(Path(__file__).resolve().parents[3])
        code = (f"import sys; sys.path.pop(0); sys.path.append({root!r}); "
                f"from toolboxv2.tb_core.localUI.runner import main; main({self.prefix!r})")
        flags = {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32" else {}
        self.proc = p = subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=subprocess.PIPE, encoding="utf-8", errors="replace",
                                         env={**os.environ, "PYTHONIOENCODING": "utf-8"}, **flags)
        self.log = log = collections.deque(maxlen=60)
        err = threading.Thread(target=lambda: log.extend(p.stderr), daemon=True)
        err.start()
        threading.Thread(target=self._read, args=(p, err, log), daemon=True).start()

    def _read(self, p, err, log):
        for line in p.stdout:
            try:
                m = json.loads(line)
            except ValueError:
                continue  # halbe Zeile eines abgestuerzten Prozesses
            with self.lock:
                r = self.live.get(m["run_id"])
            if r is None:
                continue
            if m["type"] == "started":
                r["_t0"] = time.monotonic()
            elif m["type"] in ("output", "step") and r["_quiet"]:
                continue
            elif m["type"] == "output":
                self._emit(m)
            elif m["type"] == "step":  # the preview goes to open pages only, the history keeps status, time and size
                r["steps"][m["block"]] = {k: m[k] for k in ("status", "seconds", "count", "kind", "size")}
                self._emit({**m, "preview": self._mask(r, m["preview"])})
            elif r["_end"]:
                self._finish(r, r["_end"][0], error=r["_end"][1])
            elif m["type"] == "result":
                self._finish(r, "ok", output=m["output"], steps=m.get("steps"))
            else:
                self._finish(r, "error", error=m.get("error"), block=m.get("block"), steps=m.get("steps"))
        code = p.wait()
        err.join(2)
        with self.lock:
            if self.proc is p:
                self.proc = None
            left = [r for r in self.live.values() if r.get("_proc") is p]
        if not left:
            return
        planned = any(r["_end"] for r in left)
        tail = "\n".join(line.rstrip() for line in list(log)[-8:])
        for r in left:
            if r["_end"]:
                self._finish(r, r["_end"][0], error=r["_end"][1])
            elif planned or self.closed.is_set():
                self._finish(r, "stopped", error=T("Mit abgebrochen, weil ein anderer Lauf hing"))
            else:
                self._finish(r, "error", error=T("Der Prozess ist abgestürzt (Exit-Code {0}).\n{1}", code, tail).strip())

    def subscribe(self, fn):
        self.listeners.append(fn)
        return lambda: self.listeners.remove(fn) if fn in self.listeners else None

    def _emit(self, event):
        if event["type"] == "output":
            return self.outbox.add(event["run_id"], event["text"])
        if event["type"] != "step":  # everything printed comes before the end of the run
            self.outbox.flush(event["run_id"])
        self._deliver(event)

    def _deliver(self, event):
        for fn in list(self.listeners):
            fn(event)

    # ------------------------------------------------------------ Uhr

    def _tick(self):
        seen = 0
        while not self.closed.wait(0.25):
            try:
                self.outbox.flush()
                t = time.monotonic()
                with self.lock:
                    for r in list(self.live.values()):
                        if r["_end"] is None and t - r.get("_t0", t) > r["_limit"]:
                            self._abort(r, "error", T("Zeitgrenze von {0:g} s überschritten", r['_limit']))
                        elif r["_end"] and t > r["_end"][2] and self.proc:
                            self.proc.kill()
                if self.schedule:
                    self._due(now())
                    if t - seen > 60 or not seen:
                        seen = t
                        self.store.seen(now().isoformat())
            except Exception:  # eine Stoerung (Speicher belegt) darf die Uhr nicht anhalten
                get_logger().exception("localUI: Uhr")

    def _due(self, at):
        for t in self.store.triggers():
            due = triggers.next_run(t, self.base.setdefault(t["id"], at))
            if due is None or due > at:
                continue
            self.base[t["id"]] = at
            if (at - due).total_seconds() > 90:  # Rechner schlief: anzeigen, nicht nachholen (E13)
                self.missed[t["id"]] = self.missed.get(t["id"], 0) + 1 + triggers.missed(t, due, at)
            elif not any(r["name"] == t["flow"] and r["trigger"] == "schedule" for r in list(self.live.values())):
                self._fire(t, "schedule")

    def _fire(self, t, trigger, depth=0):
        try:
            self.run("flow", t["flow"], {}, trigger=trigger, depth=depth)
        except Problem as e:  # Ablauf geloescht oder braucht jetzt eine Eingabe: im Verlauf zeigen
            stamp = now().isoformat(timespec="seconds")
            self.store.save_run({"id": new_id(), "kind": "flow", "name": t["flow"], "args": {}, "status": "error",
                                 "output": None, "error": str(e), "block": None, "seconds": 0, "trigger": trigger,
                                 "started": stamp})

    def triggers(self):
        at, out = now(), []
        for t in self.store.triggers():
            due = triggers.next_run(t, self.base.get(t["id"], at)) if self.schedule else None
            out.append({**t, "next": due.isoformat(timespec="seconds") if due else None,
                        "missed": self.missed.get(t["id"], 0)})
        return out

    def trigger(self, action, data):
        if action == "set":
            t = {k: data[k] for k in ("flow", "type", "minutes", "time", "days", "after", "on") if k in data}
            if msg := triggers.validate(t):
                raise Problem(400, msg)
            for name in [t["flow"], *([t["after"]] if t["type"] == "after" else [])]:
                self.item("flow", name)
            item = self.item("flow", t["flow"])
            if need := [p["name"] for p in item["params"] if p["required"]]:
                raise Problem(400, T("Der Ablauf braucht {0!r}. Gib der Eingabe eine Vorgabe, dann geht es von allein", need[0]))
            if not item["callable"]:
                raise Problem(400, item["reason"])
            t.update(id=new_id(), paused=False, since=now().isoformat())
            self.store.change_triggers(lambda ts: [*ts, t])
            self.base[t["id"]] = now()
            return t["id"]
        tid = data.get("id")
        if action not in ("pause", "resume", "delete"):
            raise Problem(400, T("{0!r} gibt es nicht", action))
        if not any(t["id"] == tid for t in self.store.triggers()):
            raise Problem(404, T("Diesen Auslöser gibt es nicht"))
        if action == "delete":
            self.store.change_triggers(lambda ts: [t for t in ts if t["id"] != tid])
        else:
            self.store.change_triggers(lambda ts: [
                {**t, "paused": action == "pause", "since": now().isoformat()} if t["id"] == tid else t for t in ts])
        self.base[tid] = now()
        self.missed.pop(tid, None)
        return tid

    # ------------------------------------------------------------ Uebersicht

    def state(self):
        s = self.store.state()
        on = s["settings"]["isaa"] = s["settings"]["isaa"] and commands.isaa_feature()
        runs = [r for r in self.runs() if r["kind"] != "ask"]
        s["tip"] = tips.pick({"collection": s["collection"], "runs": runs, "triggers": self.store.triggers(),
                              "dismissed": s.pop("dismissed"), "isaa": on and not C.isaa_problem(), "now": now()})
        return s

    def ask(self, text):
        s = self.store.state()["settings"]
        if not self.isaa_on():
            raise Problem(403, T("Das ist abgeschaltet"))
        if not isinstance(text, str) or not text.strip():
            raise Problem(400, T("Schreib erst eine Frage"))
        if problem := C.isaa_problem():
            raise Problem(400, problem)
        return self.run("ask", s["agent"], {"text": text.strip()}, trigger="ask")

    def close(self):
        self.closed.set()
        if self.account_sync:
            self.account_sync.close()
        self.cli.close()
        with self.lock:
            p = self.proc
        if p:
            p.stdin.close()
            try:
                p.wait(5)
            except subprocess.TimeoutExpired:
                p.kill()
