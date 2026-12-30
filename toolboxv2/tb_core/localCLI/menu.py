"""The CLI `tb`: start page with search and jobs, services, jobs, errors, devices and tools (specs.md §2).

Catalog, collection, forms and rights are the ones of localUI; what is started here runs as a job (jobs.py).
"""
import difflib
import os
import platform
import re
import shlex
import sys
import threading
import time
from pathlib import Path

from ..lang import N_, T
from ..cliAdapter import Action, Page, Row, Tool, ToolError, guard, load, names
from . import devices, foreground, jobs, ssh_names, status, tunnels
from .output import Output
from .pages import LOG, Choice, Clear, Confirm, Foreground, Form, Home, Local, Open, Place, Quit, Screen

KINDS = {"function": N_("Funktion"), "flow": N_("Ablauf"), "mod": "Mod", "app": "App", "command": N_("Befehl"),
         "tool": N_("Werkzeug"),
         "cli": "CLI"}
SHARED = ("function", "flow", "mod", "app")         # kinds localUI knows too: their pins are in its collection
USUAL = ("status", "services status", "workers status", "logs", "manifest")
MARKS = {"running": ("●", "warn"), "ok": ("✓", "ok"), "error": ("✗", "error"), "stopped": ("■", "off"), "lost": ("✗", "error")}
BOOT = "from toolboxv2.__main__ import main_runner; main_runner()"
CLEAR = ("clear", "cls")
OWN = {"local-cli", "!"}                            # the CLI itself is no entry of its own search


def search(catalog, collection, text):
    """Hits, pinned ones first. Without a text only the pinned ones."""
    coll = {(c["kind"], c["name"]) for c in collection}
    words = text.lower().split()
    hits = []
    for e in catalog:
        own = (e["kind"], e["name"]) in coll
        name = f"{e['name']} {e['title']}".lower()
        if words:
            if not all(w in name or w in e["desc"].lower() for w in words):
                continue
        elif not own:
            continue
        hits.append((not (e["kind"] == "cli" and words == [e["name"]]), not own, not all(w in name for w in words),
                     len(e["name"]), e["name"], len(hits), e))
    return [h[-1] for h in sorted(hits)]


def desktop():
    if os.getenv("SSH_CONNECTION") or os.getenv("SSH_TTY"):
        return False
    return not sys.platform.startswith("linux") or bool(os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY"))


def over_ssh():
    return bool(os.getenv("SSH_CONNECTION") or os.getenv("SSH_TTY"))


def _python(argv):
    from ..localUI.commands import _python
    return _python(foreground.CTTY + BOOT, *argv)


def _whole(argv, env=None):
    """`tb <argv>` with this terminal."""
    name = jobs.short(shlex.join(argv))
    return _alone(name, Foreground(lambda: foreground.run(_python(argv), {**os.environ, **(env or {})}, name)))


def _alone(name, start):
    """One application at a time: another one that was left has to be closed first."""
    if not (other := foreground.running()):
        return start

    def instead():
        foreground.close()
        return start
    return Open(Choice(name, T("{0} läuft noch und muss zuerst geschlossen werden", other.name),
                       (T("{0} schließen und {1} starten", other.name, name), instead),
                       (T("zurück zu {0}", other.name), lambda: Foreground(foreground.attach))))


def _away():
    """For the head line: devices that are open in the browser, the application that was left."""
    s = foreground.current()
    there = "".join(f" ⇄ {n}" for n in tunnels.names())
    if s is None:
        return there and there + " "
    return (T(" ● {0} läuft · F6 ", s.name) if s.code is None else T(" {0} ist fertig · F6 zeigt es ", s.name)) + there


def _leave():
    """The CLI ends and takes the application along: ask before."""
    if not (s := foreground.running()):
        return None
    return Choice(T("Beenden"), T("{0} läuft noch. Sicher beenden?", s.name),
                  (T("zurück zu {0}", s.name), lambda: Foreground(foreground.attach)),
                  (T("{0} schließen und die CLI beenden", s.name), Quit))              # _main() closes it


def run_command(argv, env=None):
    """A Command of a tool: a job, or the terminal when its output holds a secret."""
    if guard.terminal_only(argv):
        return _whole(argv, env)
    jobs.start(list(argv), env=env)
    return T("gestartet: {0}. F3 zeigt die Ausgabe", jobs.short(shlex.join(argv)))


class Person:
    """What belongs to the person: isaa on or off, pins, last used, rights. Nothing is kept longer than seconds."""

    def __init__(self):
        from toolboxv2.tb_data import open_store
        from toolboxv2.tb_data.cli import default_app_id

        from ..localUI.store import Store
        id = default_app_id()
        self.store, self.ns = Store(id), open_store(id).namespace("localcli")
        self._admin = (0.0, False)

    def isaa(self):
        from ..localUI.commands import isaa_feature
        return self.store.state()["settings"]["isaa"] and isaa_feature()

    def veil(self, page):
        """isaa off: its name is nowhere (A16)."""
        if self.isaa():
            return page
        hidden = [r for r in page.rows if "isaa" in " ".join((r.id, *r.cells)).lower()]
        return Page("" if "isaa" in page.title.lower() else page.title, page.columns,
                    tuple(r for r in page.rows if r not in hidden),
                    page.text and "\n".join(x for x in page.text.split("\n") if "isaa" not in x.lower()),
                    "" if "isaa" in page.note.lower().replace(T("„isaa“"), "") else page.note,
                    page.total and page.total - len(hidden))

    def admin(self):
        """Asked again after a minute: signing in and out happens in other processes."""
        if time.monotonic() - self._admin[0] > (60 if self._admin[1] else 5):
            self._admin = time.monotonic(), status.admin()
        return self._admin[1]

    def pins(self):
        return [*self.store.state()["collection"], *(self.ns.get_json("pins") or [])]

    def pin(self, item):
        me = {"kind": item["kind"], "name": item["name"]}

        def change(old):
            return [c for c in old if c != me] if me in old else [*old, me]
        if item["kind"] in SHARED:
            self.store.change_state({"collection": change(self.store.state()["collection"])})
        else:
            self.ns.update_json("pins", lambda old: change(old or []))

    def recent(self):
        return self.ns.get_json("recent") or []

    def used(self, item):
        me = {k: item[k] for k in ("kind", "name", "title", "desc")}
        self.ns.update_json("recent", lambda old: [me, *(r for r in old or [] if (r["kind"], r["name"]) !=
                                                         (me["kind"], me["name"]))][:8])

    def asks(self, name=None):
        """Commands that wanted an answer in the background; with a name: one more."""
        if name:
            self.ns.update_json("asks", lambda old: sorted({*(old or []), name}))
        return self.ns.get_json("asks") or []


# ---------------------------------------------------------------- what can be found

def _entry(kind, name, title="", desc="", **more):
    return {"kind": kind, "name": name, "title": title or name, "desc": desc, **more}


def _tool_hits():
    for name in names():
        try:
            tool = load(name)
        except ToolError as e:
            yield _entry("tool", name, desc=str(e))
            continue
        if type(tool).page is not Tool.page:
            yield _entry("tool", name, desc=T(tool.title))


def _command_hits():
    """Commands as localUI reads them. A command with fixed actions is a hit for each of them."""
    from ..localUI import commands
    tools = set(names())
    for e in commands.entries():
        if e["name"] in OWN or e["free"] and e["name"] in tools:
            continue
        desc = e["help"] or commands.summary(e["doc"])
        choice = next((f for f in e["fields"] if not f["flags"]), None)
        choice = choice if choice and choice["choices"] else None
        if choice is None or not choice["required"]:
            yield _entry("command", e["id"], desc=desc, entry=e, values={})
        for c in (choice or {}).get("choices") or ():
            yield _entry("command", f"{e['id']} {c}", desc=desc, entry=e, values={choice["key"]: c})


def _catalog_hits():
    from ..localUI import catalog
    return [_entry(i["kind"], i["name"], i["title"] if i["kind"] != "function" else i["name"], i["desc"], item=i)
             for i in catalog.load()["items"] if i["callable"] or i["terminal"]]


# ---------------------------------------------------------------- start page

class Start(Local):
    title, live, typing = "ToolBox", 1.0, True

    def __init__(self, person):
        self.me, self.ready, self.problem = person, threading.Event(), ""
        fixed = [_entry("cli", CLEAR[0], desc=T(
            "Bildschirm leeren: Log, Meldungen, fertige Aufträge (auch {0} oder Strg+L)", CLEAR[1]))]
        # The rest is loaded later: the first picture must not wait.
        self.catalog = [*fixed, *(_entry("tool", n) for n in names())]
        self.gone = set()                   # finished jobs that `clear` took off this page; F3 keeps them
        self.incomplete = True
        self.mine = {}                      # jobs started here that still run: {id: name}
        self._refresh()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        """Commands and functions side by side; what arrives first can be found first."""
        lock = threading.Lock()

        def part(hits):
            try:
                got = list(hits())
                with lock:
                    self.catalog = self.catalog + got
            except Exception as e:
                self.problem = T("Nicht alles lässt sich lesen: {0}", e)
        other = threading.Thread(target=part, args=(_catalog_hits,), daemon=True)
        other.start()
        part(_command_hits)
        other.join()
        tools = list(_tool_hits())
        self.catalog = [*tools, *(e for e in self.catalog if e["kind"] != "tool")]
        self.incomplete = False
        self.ready.set()
        self.is_admin = self.me.admin()

    is_admin = False

    def _refresh(self):
        self.state, self.jobs, self.at = status.read(), jobs.all()[:5], time.monotonic()

    def head(self):
        s = self.state
        run, told = s["services"]["running"], s["services"]["expected"]
        return [("head", f"ToolBox {s['version']}"),
                ("", f" · {s['device']} · {(s['profile'] or T('kein Profil')).title()}" + (" · SSH" if s["remote"] else "")),
                ("ok", " · Admin" if self.is_admin else ""), ("", T("   Dienste ")),
                ("warn" if run < told else "ok" if told else "dim", f"{run}/{told}"), ("", T(" · Fehler 24 h: ")),
                ("error" if s["errors"] else "ok", str(s["errors"]))]

    def paint(self, row):
        return "", row.id.partition(":")[0], ""

    def clear(self):
        self.gone |= {j["id"] for j in jobs.all() if j["status"] != "running"}

    def keys(self):
        return [T("Enter starten"), "Tab Details", T("+ anheften"), T("F2 Dienste"), T("F3 Aufträge"), T("F4 Fehler"),
                T("F5 Geräte"), "F6 Terminal", *(["F7 Browser"] if desktop() or over_ssh() else []), T("F8 Werkzeuge")]

    def below(self):
        rows = [j for j in self.jobs if j["id"] not in self.gone and (self.isaa_on or "isaa" not in j["line"].lower())]
        if not rows:
            return []
        out = [("", ""), ("title", T("Aufträge"))]
        wide = min(34, max(len(jobs.short(j["line"])) for j in rows))
        for j in rows:
            mark, style = MARKS[j["status"]]
            last = T("wollte eine Eingabe: F6 führt den Befehl im Terminal aus") if j["asked"] else j["last"]
            out.append((style if j["status"] != "ok" else "",
                        f"  {mark} {jobs.short(j['line'])[:wide]:<{wide}}  {jobs.state(j):<13} {last}"))
        return out

    isaa_on = True

    def page(self, path, query, limit):
        self.isaa_on = self.me.isaa()
        if time.monotonic() - self.at > 0.9:
            self._refresh()
        for j in self.jobs:
            if j["id"] in self.mine and j["status"] != "running":
                name = self.mine.pop(j["id"])
                if j["asked"]:
                    self.me.asks(name)
        if query.startswith("!"):
            from ..localUI import vault
            folder = vault.current()
            return Page("ToolBox", note=T("Enter schreibt den Gedanken in den Vault: {0}", folder) if folder else T(NO_VAULT))
        pins = self.me.pins()
        own = {(c["kind"], c["name"]) for c in pins}
        found, note = self._hits(query, pins), self.problem
        if query.strip() and not found:
            pool = {e["name"].lower(): e for e in self.catalog if self.isaa_on or "isaa" not in str(e).lower()}
            near = difflib.get_close_matches(_bare(query).lower(), pool, 5, 0.5)
            found = [pool[n] for n in near]
            note = T("Nichts gefunden zu „{0}“.", query.strip()) + (T(" Ähnlich:") if near else "")
        if query and not self.ready.is_set():
            note = T("Befehle und Funktionen werden noch gelesen …")
        rows = tuple(Row(f"{e['kind']}:{e['name']}", (("★ " if (e["kind"], e["name"]) in own else "") + e["title"],
                                                     T(KINDS[e["kind"]]), e["desc"] or (e["name"] if e["title"] != e["name"]
                                                                                    else "")))
                     for e in found[:limit])
        return Page("ToolBox", rows=rows, note=note, total=len(found))

    def _hits(self, query, pins):
        query = _bare(query)
        if query.strip():
            pool = self.catalog
            if not self.isaa_on:
                pool = [e for e in pool if "isaa" not in f"{e['name']} {e['title']} {e['desc']}".lower()]
            return search(pool, pins, query)
        known = {(e["kind"], e["name"]): e for e in self.catalog}
        recent = self.me.recent()
        listed = [known.get((c["kind"], c["name"])) or
                  (None if self.ready.is_set() else _entry(c["kind"], c["name"], c.get("title", ""), c.get("desc", "")))
                  for c in [*pins, *recent]]
        if not any(listed):
            kinds = {n: next((k for k in ("tool", "command") if (k, n) in known), None) for n in USUAL}
            listed = [known.get((kinds[n], n)) or (None if self.ready.is_set() else _entry("command", n)) for n in USUAL]
        return list({(e["kind"], e["name"]): e for e in listed if e}.values())

    # ---- doing

    def _find(self, row_id):
        if row_id is None:
            raise ToolError(T("Tippe zuerst, was du suchst"))
        kind, _, name = row_id.partition(":")
        self.ready.wait(60)
        item = next((e for e in self.catalog if (e["kind"], e["name"]) == (kind, name)), None)
        if item is None:
            raise ToolError(T("{0!r} gibt es hier nicht (mehr)", name))
        return item

    def pin(self, row_id):
        if row_id is not None:
            self.me.pin(self._find(row_id))

    def enter(self, path, row_id, whole=False, all=False, text="", chosen=False):
        """chosen: the marker was moved by hand."""
        if text.startswith("!"):
            return self._thought(text[1:])
        if _bare(text).lower() in CLEAR and not chosen:
            return Clear()
        if text.strip() and not (chosen and row_id):
            self.ready.wait(60)
            if not self._hits(text, self.me.pins()):        # only similar names are on the screen: never start one unasked
                raise ToolError(T("Den Befehl „{0}“ gibt es nicht.", _bare(text))
                                + (T(" Einen ähnlichen wählst du mit ↓ und Enter") if row_id else ""))
            if row_id is None:
                return Home(text, T("Jetzt gelesen. Enter startet den markierten Treffer"))
        e = self._find(row_id)
        if e["kind"] == "cli":
            return Clear()
        if e["kind"] == "tool":
            return e["desc"] if all else Open(load(e["name"]))
        if e["kind"] == "mod":
            return Home(e["name"] + ".")
        if e["kind"] == "app":
            return e["desc"] if all else open_browser(e["item"])
        if e["kind"] == "command":
            return self._command(e, whole, all)
        return self._function(e, whole, all)

    @staticmethod
    def _thought(text):
        from ..localUI import vault
        if vault.current() is None:
            raise ToolError(T(NO_VAULT))
        return Home("", T("Im Vault notiert: {0}", vault.dump(text.strip())))

    def _command(self, e, whole, all):
        entry = e["entry"]
        fields = [f for f in entry["fields"] if f["key"] not in e["values"]]
        if entry["free"]:
            fields = [{"dest": "extra", "label": T("Argumente"), "kind": "text", "help": T("wie in der Befehlszeile")}]

        def request(values):
            if entry["free"]:
                return {"id": entry["id"], "extra": values.get("extra", "")}
            return {"id": entry["id"], "values": {**e["values"], **_changed(fields, values)}}
        return self._start(e, fields, request, whole, all, entry["doc"])

    def _function(self, e, whole, all):
        item = e["item"]
        fields = [{"dest": p["name"], "kind": "text", "help": p["type"], "required": p["required"], "secret": p["secret"],
                   "default": p["default"] if isinstance(p["default"], (str, int, float, type(None)))
                   or p["default"] is None else None} for p in item["params"]]
        for f in fields:
            f["default"] = str(f["default"]) if isinstance(f["default"], bool) else f["default"]
        kind = "flow" if e["kind"] == "flow" else "function"
        return self._start(e, fields, lambda v: {kind: item["name"], "values": _changed(fields, v)},
                           whole or item["terminal"], all, item["desc"])

    def _start(self, e, fields, request, whole, all, doc):
        """Rights first, then what is missing, then the job or the terminal."""
        from ..localUI import commands
        whole = whole or e["name"] in self.me.asks()

        def check(values):
            """Everything commands.resolve() decides about, before a field is asked."""
            argv, shown, info = commands.resolve(request(values), self.me.admin())
            if info["feature"]:
                raise ToolError(T("Das Feature {0} ist aus. Einschalten: tb manifest enable {0}", info["feature"]))
            if not info["allowed"]:
                raise ToolError(T("Dafür brauchst du Admin-Rechte. Anmelden: tb login"))
            return argv, shown, info

        def run(values, typed=None):
            argv, shown, info = check(values)
            if info["danger"] and typed != info["line"]:
                raise Confirm(info["line"])
            self.me.used(e)
            if whole or guard.terminal_only(argv):
                return _whole(argv)
            self.mine[jobs.start(argv, shown)] = e["name"]
            self._refresh()
            return ""
        missing = [f for f in fields if f.get("required")]
        if e["kind"] == "command" and e["entry"]["admin"] and not self.me.admin():
            raise ToolError(T("Dafür brauchst du Admin-Rechte. Anmelden: tb login"))
        if not missing and not all:
            try:
                return run({})
            except Confirm as c:
                return Form(e["title"], tuple(fields), {}, run, str(c))
        return Form(e["title"], tuple(fields), {}, run, all=all, hint=doc if all else e["desc"])


NO_VAULT = N_("Noch kein Vault-Ordner. Wähle ihn mit: tb manifest set paths.vault_dir <Ordner>")


def _bare(text):
    """`tb logs` means the same as `logs` here."""
    text = text.strip()
    return text[3:].strip() if text.lower().startswith("tb ") else text


def _changed(fields, values):
    """Only what differs from the default, so the command line stays readable."""
    out = {}
    for f in fields:
        v = values.get(f.get("key") or f["dest"])
        if v in (None, "", [], False) or not f.get("required") and f.get("kind") != "bool" and v == str(f.get("default")):
            continue
        out[f.get("key") or f["dest"]] = v
    return out


def open_browser(item=None):
    """localUI in the browser, started in the background if needed. item: an app that opens there."""
    import json
    import urllib.error
    import urllib.request
    import webbrowser

    from toolboxv2.utils.extras.fallback_tray import _start_local_ui
    from toolboxv2.tb_web.endpoint import local_ui_port

    from ..localUI.app import HOST, is_localui
    if not desktop():
        raise ToolError(T("Hier ist kein Desktop: Der Browser lässt sich nicht öffnen"))
    port = local_ui_port()
    if not is_localui(port):
        _start_local_ui()
        for _ in range(60):
            time.sleep(0.5)
            if is_localui(port):
                break
        else:
            raise ToolError(T("Die Oberfläche antwortet nicht. `tb local-ui` zeigt den Grund"))
    url = f"http://{HOST}:{port}"
    if item:
        req = urllib.request.Request(url + "/api/local/run", method="POST", headers={"Content-Type": "application/json"},
                                     data=json.dumps({"kind": "app", "name": item["name"]}).encode())
        try:
            with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=60) as r:
                url += json.load(r)["url"]
        except urllib.error.HTTPError as e:
            raise ToolError(json.load(e)["error"]) from None
    webbrowser.open(url)
    return T("Geöffnet: {0}", url)


# ---------------------------------------------------------------- F2 services

class Services(Local):
    title, live = N_("Dienste"), 2.0

    def __init__(self):
        from toolboxv2.utils.clis.service_manager import ServiceManager
        self.mgr, self.rows, self.wanted, self.started = ServiceManager(), {}, [], set()

    def page(self, path, query, limit):
        from toolboxv2.tb_manifest import ManifestError, get_manifest, manifest_file
        from toolboxv2.tb_manifest.loader import read_raw
        from toolboxv2.tb_manifest.schema import PROFILE_DEFAULTS
        self.rows = self.mgr.get_all_status(include_registry=True)
        try:
            m, path = get_manifest(reload=True), manifest_file()
            if "autostart" in (read_raw(path) if path.exists() else {}):
                told = m.autostart.services if m.autostart.enabled else []
            else:                           # nothing written: what the profile stands for
                told = PROFILE_DEFAULTS.get(getattr(m.app.profile, "value", None), {}).get("autostart.services", [])
            told = {n for n in told if n in self.rows}
        except ManifestError:
            told = set()
        self.wanted = sorted(n for n in told if not self.rows[n]["auto_start"])
        words, notes = query.lower().split(), []
        found = [s for s in sorted(self.rows.values(), key=lambda s: s["name"])
                 if all(w in f"{s['name']} {s['description']}".lower() for w in words)]
        if self.wanted:
            notes.append(T("Manifest nennt für den Autostart auch: {0}. m übernimmt sie", ', '.join(self.wanted)))
        for n in sorted(self.started):
            if not self.rows.get(n, {}).get("running"):
                notes.append(T("{0} hat sich beendet: ", n) + (self.mgr.last_output(n, 3) or T("ohne Ausgabe")))
        rows = tuple(Row(s["name"], (s["name"], T("läuft") if s["running"] else T("steht"),
                                     "Auto" if s["auto_start"] else "",
                                     s["description"]), "ok" if s["running"] else "") for s in found[:limit])
        return Page(T("Dienste"), (T("Dienst"), T("Zustand"), "Start", T("Beschreibung")), rows, note="\n".join(notes),
                    total=len(found))

    def keys(self):
        return [T("Enter starten/stoppen"), *(f"{a.key} {a.label}" for a in self.actions(())), T("/ suchen"),
                T("Esc zurück")]

    def enter(self, path, name, whole=False, all=False):
        if name is None:
            return None
        if self.rows[name]["running"]:
            self.started.discard(name)
            if not self.mgr.stop_service(name):
                _log_error(T("Dienst {0} lässt sich nicht stoppen", name))
                raise ToolError(T("{0} lässt sich nicht stoppen", name))
            return T("{0} gestoppt", name)
        r = self.mgr.start_service(name)
        if r.success:
            threading.Thread(target=self._watch, args=(name, r.pid), daemon=True).start()
        else:
            self._ended(name, r.error or "")
        self.started.add(name)              # looked at again by every page(): a late end is told as well
        return T("{0} startet (Prozess {1})", name, r.pid) if r.success else ""

    def _watch(self, name, pid):
        """Lives as long as the CLI, not as the page: a later end belongs in F4 as well."""
        while (now := self.mgr.is_service_running(name)) == (True, pid):
            time.sleep(2)
        if now[0]:
            return                          # started again by someone: not a crash
        out = self.mgr.last_output(name, 20)
        if self.mgr.STOPPED not in out.rpartition("── Start ")[2]:
            self._ended(name, out)

    @staticmethod
    def _ended(name, out):
        lines = [x for x in out.split("\n") if x.strip() and not x.startswith("── Start ")]
        last = lines[-1].strip() if lines else T("ohne Ausgabe")
        _log_error(T("Dienst {0} hat sich beendet: {1}\n", name, last) + "\n".join(lines))

    def _auto(self, path, name):
        on = not self.rows[name]["auto_start"]
        self.mgr.configure_service(name, auto_start=on)
        return T("{0}: Autostart {1}", name, T("an") if on else T("aus"))

    def _new(self, path, _, name, command, auto=False):
        if not re.fullmatch(r"\w[\w.-]*", name.strip()):
            raise ToolError(T("Name: Buchstaben, Ziffern, Punkt, - und _"))
        if name.strip() in self.mgr.get_all_status():
            raise ToolError(T("{0!r} gibt es schon", name.strip()))
        try:
            args = shlex.split(command.removeprefix("tb "))
        except ValueError:
            raise ToolError(T("Befehl: ein Anführungszeichen fehlt")) from None
        self.mgr.configure_service(name.strip(), args=args, custom=True, auto_start=auto, description=f"tb {shlex.join(args)}")
        return T("{0} angelegt. Enter startet ihn", name.strip())

    def _take(self, path, _):
        names = self.wanted
        for n in names:
            self.mgr.configure_service(n, auto_start=True)
        return T("Autostart an: {0}. Gestartet wird jetzt nichts", ', '.join(names))

    def actions(self, path):
        return (Action("a", "Autostart", self._auto),
                Action("n", T("eigener Dienst"), self._new, (
                    {"dest": "name", "label": "Name", "required": True},
                    {"dest": "command", "label": T("Befehl nach tb"), "required": True, "help": T("z. B. -m mein_ablauf")},
                    {"dest": "auto", "label": "Autostart", "kind": "bool", "help": T("beim Start des Rechners")}), needs_row=False),
                *([Action("m", T("Liste des Manifests übernehmen"), self._take, needs_row=False)] if self.wanted else []))


# ---------------------------------------------------------------- F3 jobs, F4 errors

class Jobs(Local):
    title, live = N_("Aufträge"), 1.0

    def page(self, path, query, limit):
        if path:
            j = jobs.get(path[0])
            if j is None:
                raise ToolError(T("Diesen Auftrag gibt es nicht mehr"))
            return Page(T("Aufträge · {0}", jobs.short(j['line'])), text=jobs.output(j["id"]) or T("Noch keine Ausgabe"),
                        note=f"{j['line']} · {jobs.state(j)}")
        words = query.lower().split()
        found = [j for j in jobs.all() if all(w in j["line"].lower() for w in words)]
        return Page(T("Aufträge"), (T("Befehl"), T("Zustand"), "Start", T("Letzte Ausgabe")), tuple(
            Row(j["id"], (jobs.short(j["line"]), jobs.state(j), time.strftime("%d.%m. %H:%M", time.localtime(j["started"])),
                          j["last"]), MARKS[j["status"]][1], True) for j in found[:limit]), total=len(found))

    def follow(self, path):
        return True

    def actions(self, path):
        def stop(p, row):
            jobs.stop(p[0] if p else row)
            return T("wird gestoppt")
        return (Action("x", T("stoppen"), stop, needs_row=not path),)


class Errors(Local):
    title, live = N_("Fehler"), 3.0

    def page(self, path, query, limit):
        from ..localUI import hub
        rows = hub.errors()
        if path:
            e = next((e for e in rows if e["id"] == path[0]), None)
            if e is None:
                raise ToolError(T("Dieser Fehler ist älter als 24 Stunden"))
            return Page(T("Fehler"), text=e["detail"], note=T("{0}× · zuletzt {1} · {2}", e["count"], e["ts"],
                                                                    e["logger"]))
        found = [e for e in rows if all(w in f"{e['text']} {e['logger']}".lower() for w in query.lower().split())]
        return Page(T("Fehler"), (T("Zeit (UTC)"), T("Mal"), T("Meldung")), tuple(
            Row(e["id"], (str(e["ts"])[5:16].replace("T", " "), str(e["count"]), e["text"]), "error", True)
            for e in found[:limit]), note="" if rows else T("Keine Fehler in den letzten 24 Stunden"), total=len(found))

    def actions(self, path):
        return (Action("l", T("im Log ansehen"), lambda p, r: Open(load("logs"), ("filter", "cat=error")), needs_row=False),)


# ---------------------------------------------------------------- F5 devices

class Log(Local):
    """F9: what this process printed or logged since the CLI is open (output.py). Older: the tool `logs`."""
    title, live = LOG, 0.5

    def __init__(self, entries):
        self.entries = entries

    def page(self, path, query, limit):
        rows = self.entries()[1]
        if path:
            e = next((e for e in rows if e.id == path[0]), None)
            if e is None:
                raise ToolError(T("Dieser Eintrag ist nicht mehr da"))
            return Page(T(LOG), text="\n".join((e.text, *e.more)), note=f"{e.at} {e.level}")
        words = query.lower().split()
        found = [e for e in reversed(rows) if all(w in f"{e.level} {e.text}".lower() for w in words)]
        return Page(T(LOG), (T("Zeit"), T("Stufe"), T("Meldung")), tuple(
            Row(e.id, (e.at, e.level, e.text), e.style if e.style != "dim" else "", True) for e in found[:limit]),
            total=len(found))

    def actions(self, path):
        return (Action("c", T("leeren"), lambda p, r: Clear(), needs_row=False),
                Action("l", T("alle Logs"), lambda p, r: Open(load("logs")), needs_row=False))


class Devices(Local):
    title, live = N_("Geräte"), 1.0

    def __init__(self):
        self.states = {}

    def _ask(self, d):
        key = tuple(d.items())
        if key not in self.states:
            self.states[key] = ("", T("wird gefragt …"))
            threading.Thread(target=lambda: self.states.update({key: devices.ask(d)}), daemon=True).start()
        return self.states[key]

    def page(self, path, query, limit):
        saved, rows = devices.all(), []
        found = [d for d in [*saved, *ssh_names.found(saved)]
                 if all(w in f"{d['name']} {d['target']} {d.get('shown', '')}".lower() for w in query.lower().split())]
        for d in found[:limit]:         # a server that is only offered is not contacted
            state, text = ("off", T("aus {0} · Enter übernimmt", d["file"].replace(str(Path.home()), "~"))) if "file" in d \
                else self._ask(d)
            rows.append(Row(d["name"], (d["name"], devices.address(d), text), state))
        return Page(T("Geräte"), ("Name", T("Adresse"), T("Zustand")), tuple(rows), total=len(found),
                    note="" if rows else T("Kein Gerät. n trägt eines ein; angemeldet wird mit deinem SSH-Schlüssel"))

    def keys(self):
        return [T("Enter verbinden oder übernehmen"), *(f"{a.key} {a.label}" for a in self.actions(())),
                *(["F7 Browser"] if desktop() else []), T("/ suchen"), T("Esc zurück")]

    @staticmethod
    def _get(name):
        d = devices.find(name)
        if d is None:
            raise ToolError(T("Das Gerät {0!r} gibt es nicht (mehr)", name))
        return d

    def enter(self, path, name, whole=False, all=False):
        if name is None:
            return None
        d = self._get(name)
        if "file" in d:
            return self._save(path, None, d["name"], d["target"], str(d["port"]), d["tb"])
        self.states.clear()
        return _alone(d["name"], Foreground(lambda: devices.cli(d, menu=True), hold=False))

    def browser(self, name):
        return tunnels.show(self._get(name)) if name else open_browser()

    def _save(self, path, old, name, target, port, tb):
        try:
            devices.save(name.strip(), target.strip(), port.strip() or 22, tb.strip() or "tb", old)
        except ValueError as e:
            raise ToolError(str(e)) from None
        tunnels.end(old)
        return T("{0} gespeichert", name.strip())

    def _delete(self, path, name):
        d = self._get(name)
        if "file" in d:
            raise ToolError(T("Das ist nur ein Vorschlag aus {0}, dort wird nichts geändert", d["file"]))
        devices.remove(name)
        tunnels.end(name)
        return T("Gelöscht, die Adresse war {0}", devices.address(d))

    def _again(self, path, row):
        self.states.clear()

    def actions(self, path):
        fields = ({"dest": "name", "label": "Name", "required": True, "help": T("kleine Buchstaben, Ziffern, - und _")},
                  {"dest": "target", "label": T("Adresse"), "required": True, "help": T("nutzer@adresse oder ein Name, den ssh kennt")},
                  {"dest": "port", "label": "Port", "default": "22", "help": T("22: ssh entscheidet")},
                  {"dest": "tb", "label": T("Pfad zu tb"), "default": "tb", "help": T("auf dem Gerät")})
        return (Action("n", T("neu"), lambda p, r, **v: self._save(p, None, **{"port": "22", "tb": "tb", **v}), fields,
                       needs_row=False),
                Action("e", T("ändern"), lambda p, r, **v: self._save(p, r, **v), fields,
                       values=lambda p, r: {k: str(v) for k, v in self._get(r).items() if k in devices.FIELDS}),
                Action("d", T("löschen"), self._delete), Action("r", T("neu abfragen"), self._again, needs_row=False))


# ---------------------------------------------------------------- F8 tools

class Tools(Local):
    title, live = N_("Werkzeuge"), 2.0

    def __init__(self):
        self.auto = None

    def _automatic(self):
        from ..localUI import commands
        self.auto = {d["name"]: commands.summary(d["help"] or (d["parser"] or {}).get("help") or d["doc"])
                     for d in commands.definitions() if d["name"] and d["name"] not in OWN}

    def page(self, path, query, limit):
        rows = []
        for name in names():
            try:
                t = load(name)
                native = type(t).page is not Tool.page
                rows.append(Row(name, (name, T("nativ") if native else T("angebunden"), T(t.title)), "ok"))
            except ToolError as e:
                rows.append(Row(name, (name, T("defekt"), str(e)), "error"))
        if self.auto is None:
            self.auto = {}
            threading.Thread(target=self._automatic, daemon=True).start()
        have = {r.id for r in rows}
        rows += [Row(n, (n, T("automatisch"), text)) for n, text in sorted(self.auto.items()) if n not in have]
        rows = [r for r in rows if all(w in " ".join(r.cells).lower() for w in query.lower().split())]
        return Page(T("Werkzeuge"), ("Name", T("Stufe"), T("Beschreibung")), tuple(rows[:limit]), total=len(rows),
                    note="" if self.auto else T("weitere Befehle werden gelesen …"))

    def enter(self, path, name, whole=False, all=False):
        if name is None:
            return None
        if name in names() and type(load(name)).page is not Tool.page:
            return Open(load(name))
        return Home(name + " ")


# ---------------------------------------------------------------- the program

def _log_error(text):
    """Into the logger, so that F4 shows it."""
    from toolboxv2 import tb_logger
    tb_logger.get_logger().error(text)
    tb_logger.flush(1)


def _failed(e):
    """A crash on a page belongs in the log like any other (specs.md §2)."""
    from toolboxv2 import tb_logger
    tb_logger.get_logger().error("localCLI: %s", e, exc_info=e)


def _tray(profile):
    """On a desktop the CLI brings its tray along (specs.md §5)."""
    from toolboxv2.utils.clis.service_manager import ServiceManager
    from toolboxv2.utils.extras.fallback_tray import wanted
    try:
        mgr = ServiceManager()
        set_to = (mgr.load_config().get("services", {}).get("tray") or {}).get("auto_start")
        if wanted(profile, mgr.is_service_running("tray")[0], set_to):
            mgr.start_service("tray")
    except Exception as e:                  # never a reason not to open the CLI
        _failed(e)


def main(tool=None):
    """The CLI; with a name: that tool's page is open. -> exit code"""
    with Output() as out:
        return _main(tool, out)


def _main(tool, out):
    import asyncio

    from prompt_toolkit.output import create_output

    from toolboxv2 import tb_logger
    tb_logger.start()
    person = Person()
    start = Start(person)
    ssh = bool(os.getenv("SSH_CONNECTION"))

    def log():
        rows = list(out.entries)
        return out.count, rows if start.isaa_on else [e for e in rows if "isaa" not in f"{e.text} {e.more}".lower()]

    def whole(screen):
        if foreground.current():
            screen.result(Foreground(foreground.attach), screen.place)
        elif screen.place.tool is start:
            screen.enter(whole=True)

    def browser(screen):
        if not desktop():
            screen.result(Foreground(lambda: print(T(
                "Auf deinem PC ausführen und dort den Link öffnen, den der Befehl nennt:\n\n{0}\n\n"
                "Einfacher: das Gerät auf dem PC unter F5 eintragen, dann öffnet F7 den Browser von selbst.\n",
                tunnels.by_hand()))), screen.place)
        elif isinstance(tool := screen.place.tool, Devices):
            screen.place.message = ""
            screen._row(lambda name: screen.do(lambda: tool.browser(name), T("Browser wird geöffnet")))
        else:
            screen.do(open_browser, "Browser")

    def page(cls):
        return lambda screen: screen.push(cls(), base=1)
    keys = {2: page(Services), 3: page(Jobs), 4: page(Errors), 5: page(Devices), 6: whole,
            **({7: browser} if desktop() or over_ssh() else {}), 8: page(Tools),
            9: lambda screen: screen.push(Log(log), base=1)}
    screen = Screen(start, run=run_command, admin=person.admin, veil=person.veil, device=platform.node(), ssh=ssh,
                    tools=keys, failed=_failed, log=log, wipe=out.clear, paused=out.paused,
                    output=create_output(out.terminal), away=_away, leave=_leave)
    if tool:
        screen.stack.append(Place(load(tool)))
    threading.Thread(target=_tray, args=(start.state["profile"],), daemon=True).start()
    try:
        code = asyncio.run(screen.run())
    finally:
        foreground.close()
        tunnels.close()
    tb_logger.flush(2)
    return code
