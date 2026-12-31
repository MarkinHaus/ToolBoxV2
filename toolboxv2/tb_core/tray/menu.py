"""The menu as plain data and what its entries do (md/specs.md §2). Knows no icon library."""
from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import asdict, dataclass

from ..lang import T
from . import processes as P

PROCS, JOBS, NOTICE_S, LEAVES = 15, 5, 10, "TB_TRAY_LEAVES"


@dataclass(frozen=True)
class Entry:
    id: str
    label: str
    state: str = ""
    enabled: bool = True
    children: tuple[Entry, ...] = ()


def _dot(p):
    return "●" if p.state == "running" else "○"


def _job(label):
    """`Mod.function` is `Mod function` here; the dot of a file name stays."""
    return label.replace(".", " ") if label.replace(".", "", 1).isidentifier() else label


def _procs(procs):
    out = []
    for p in [p for p in procs if p.kind in ("service", "daemon", "localui")][:PROCS]:
        run = p.state == "running"
        does = ([] if run and p.kind != "service" else [Entry(f"proc:{p.id}:{'restart' if run else 'start'}",
                                                             T("Neu starten") if run else T("Starten"))])
        does += [Entry(f"proc:{p.id}:stop", T("Stoppen"))] if run else []
        does += [Entry(f"proc:{p.id}:log", T("Log"))] if p.kind == "service" else []
        out.append(Entry(f"proc:{p.id}", f"{_dot(p)} {p.label}", p.state, children=tuple(does)))
    return tuple(out)


def build(procs, app):
    line = Entry("", "")
    work = [p for p in procs if p.kind in ("service", "daemon", "localui") and p.state == "running"]
    jobs = [p for p in procs if p.kind == "job"]
    active = [p for p in jobs if p.state == "running"]
    n = len(work) + len(active)
    head = T("ToolBox · 1 Prozess läuft") if n == 1 else T("ToolBox · {0} Prozesse laufen", n)
    out = [Entry("head", head, enabled=False), line,
           Entry("open", T("ToolBox öffnen"))]
    if app["running"]:
        out.append(Entry("app", T("App"), "running", children=(
            Entry("app:mode_app", T("App-Modus")), Entry("app:mode_hud", T("HUD-Modus")),
            Entry("app:quit", T("App schließen")))))
    elif app["installed"]:
        out.append(Entry("app", T("App"), "stopped", children=(Entry("app:start", T("App starten")),)))
    out += [Entry("terminal", T("Terminal öffnen")), line]
    if rows := _procs(procs):
        out.append(Entry("procs", T("Prozesse"), children=rows))
    if jobs:
        title = (T("Aufträge") if not active else T("Aufträge (1 läuft)") if len(active) == 1 else
                 T("Aufträge ({0} laufen)", len(active)))
        out.append(Entry("jobs", title, children=tuple(
            Entry(f"proc:{p.id}", f"{_dot(p)} {_job(p.label)}", p.state, bool(p.state == "running"),
                  (Entry(f"proc:{p.id}:stop", T("Stoppen")),) if p.state == "running" else ()) for p in jobs[:JOBS])))
    ask = (T("1 Auftrag läuft: trotzdem beenden") if len(active) == 1 else
           T("{0} Aufträge laufen: trotzdem beenden", len(active)))
    out += [line, Entry("quit", T("Beenden"), children=(Entry("quit:force", ask),) if active else ())]
    return out


def data(was_running=()):
    """For the icon: the menu, what to watch cheaply, and what to tell the person."""
    from toolboxv2.tb_manifest import get_manifest, info_dir, manifest_file
    from toolboxv2.tb_web.endpoint import endpoint_file

    from ..localCLI import jobs
    from . import icon, why_not
    info = info_dir()
    paths = [str(x) for x in (info / "pids", info / "jobs", info / "services.json", info / "app.json", manifest_file(),
                              endpoint_file())]
    times, procs = icon.times(paths), P.find()
    ended = [j for j in jobs.all() if j["id"] in was_running and j["status"] != "running" and j["seconds"] > NOTICE_S]
    return {"entries": [asdict(e) for e in build(procs, P.app())],
            "pids": [p.pid for p in procs if p.pid],
            "paths": paths, "times": times,
            "enabled": not why_not(),
            "notifications": get_manifest(reload=True).app.notifications,
            "running": [p.id[4:] for p in procs if p.kind == "job" and p.state == "running"],
            "notes": [f"{j['line']}: {jobs.state(j)}" for j in ended]}


def _open():
    app = P.app()
    if app["running"]:
        return P.tell_app("show")
    if app["installed"]:
        return _start_app(app)
    from ..localCLI.menu import open_browser
    open_browser()


def _start_app(app):
    own = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if sys.platform == "win32"
           else {"start_new_session": True})
    subprocess.Popen([app["exe"]], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **own)


def _terminal(*argv):
    from .terminal import open_terminal
    open_terminal(argv)


def ids(entries):
    return [i for e in entries for i in (e.id, *ids(e.children))]


def run(id):
    """What a click does. Raises ProcessError with the reason."""
    word, _, rest = id.partition(":")
    if word == "quit":
        if rest != "force" and any(p.kind == "job" and p.state == "running" for p in P.find()):
            raise P.ProcessError(T("Ein Auftrag läuft noch"))
        return quit_all()
    if word == "app" and rest:
        return _start_app(P.app()) if rest == "start" else P.stop("app") if rest == "quit" else P.tell_app(rest)
    if id == "open":
        return _open()
    if id == "terminal":
        return _terminal()
    if word == "proc" and rest.count(":") > 0:
        proc, _, do = rest.rpartition(":")
        if do == "log":
            return _terminal("tray", "proc", "log", proc.partition(":")[2])
        if do in ("start", "stop", "restart"):
            return getattr(P, do)(proc)
    raise P.ProcessError(T("Den Eintrag {0} gibt es nicht", id))


def _inside():
    """Does this process belong to something that is about to end (a click that came through localUI)?"""
    import psutil
    here = {psutil.Process().pid, *(p.pid for p in psutil.Process().parents())}
    return any(p.pid in here for p in P.find(everything=True) if p.can_stop and p.state == "running")


def quit_all():
    from . import command, stop
    if not os.getenv(LEAVES) and _inside():
        # a process that nobody ends along with localUI does it
        own = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW}
               if sys.platform == "win32" else {"start_new_session": True})
        subprocess.Popen(command("do", "quit:force"), env={**os.environ, LEAVES: "1"}, stdin=subprocess.DEVNULL,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **own)
        return
    left = P.quit_all()
    if left:
        raise P.ProcessError(T("Läuft noch: {0}", ", ".join(left)))
    stop()


def tell(text):
    """The icon shows this as a message."""
    from . import _info, running
    if running() is not None:
        (_info() / "tray.note").write_text(text, encoding="utf-8")
