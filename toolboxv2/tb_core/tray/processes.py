"""What belongs to this TB_HOME and runs, and how it is started and ended (md/specs.md §4, §6)."""
from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from ..cliAdapter import ToolError
from ..lang import N_, T

GRACE, WATCH_S = 10, 3


class ProcessError(Exception):
    """It did not work; the text says why."""


@dataclass(frozen=True)
class Proc:
    id: str
    label: str
    kind: str
    state: str
    pid: int | None = None
    since: float | None = None
    can_stop: bool = True


def _manager():
    from toolboxv2.utils.clis.service_manager import ServiceManager
    return ServiceManager()


def _since(pid):
    import psutil
    try:
        p = psutil.Process(pid)
        return None if p.status() == psutil.STATUS_ZOMBIE else p.create_time()
    except psutil.Error:
        return None


def _what(argv):
    """(kind, name) of a command line, None if it is no `tb`."""
    names = [os.path.basename(a).lower().removesuffix(".exe") for a in argv]
    if {"--tray", "--tb-tray"} & {*argv[:4]}:           # packed: the icon and its clicks (tray.command)
        return "own", ""
    if any(n.startswith("tb-worker") for n in names[:1]) or "toolboxv2.tb_core.localui.desktop" in names:
        return "localui", ""
    if "icon.py" in names[:3] or "job_runner.py" in names:
        return "own", ""
    if "toolboxv2" in names[:4]:
        rest = argv[names.index("toolboxv2") + 1:]
    elif names[:1] == ["tb"] or names[1:2] == ["tb"]:
        rest = argv[names.index("tb") + 1:]
    elif any("toolboxv2" in a for a in argv[:4]):
        rest = argv[3:]
    else:
        return None
    if "-bgr" in rest or "-bg" in rest:
        return "daemon", "main"
    if rest[:1] == ["local-ui"]:
        return "localui", ""
    return "cli", " ".join(["tb", *rest[:3]])


def _scan(everything=False):
    """[(pid, parent pids, kind, name, since)] of every `tb` with this TB_HOME, without this process."""
    import psutil

    from toolboxv2.tb_manifest.paths import default_home, home
    here, out = os.path.realpath(home()), []
    for p in psutil.process_iter(["pid", "cmdline"]):
        argv = p.info["cmdline"] or []
        if p.pid == os.getpid() and not everything or not (what := _what(argv)) or what[0] == "own":
            continue
        try:
            if p.status() == psutil.STATUS_ZOMBIE:
                continue
            if os.path.realpath(p.environ().get("TB_HOME") or default_home()) != here:
                continue
            out.append((p.pid, {x.pid for x in p.parents()}, *what, p.create_time()))
        except (psutil.Error, OSError):
            continue
    return out


def app():
    """What the desktop app said about itself, and whether it is there now."""
    from toolboxv2.tb_manifest import info_dir
    try:
        said = json.loads((info_dir() / "app.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        said = {}
    exe = said.get("exe") if os.path.exists(said.get("exe") or "") else None
    if not exe:
        from .desktop_app import installed_path
        exe = str(installed_path() or "") or None
    pid = said.get("pid")
    now = _since(pid) if pid else None
    there = bool(now and abs(now - (said.get("born") or 0)) < 2)       # the clock of Linux may be set meanwhile
    return {"installed": bool(exe), "exe": exe, "running": there, "pid": pid if there else None,
            "version": said.get("version"), "since": said.get("born") if there else None}


def find(everything=False):
    """[Proc]: jobs, services, daemon, localUI, app, open terminals. everything: also this process itself."""
    from ..localCLI import jobs
    out, known = [], set()
    for j in jobs.all():
        run = j["status"] == "running"
        out.append(Proc(f"job:{j['id']}", jobs.short(j["line"]), "job", "running" if run else "stopped", j["pid"] if run
                        else None, j["started"]))
        known |= {j["pid"]} if run else set()
    for name, s in _manager().get_all_status().items():
        if name == "tray" or not (s["running"] or s["auto_start"]):
            continue
        known |= {s["pid"]} if s["running"] else set()
        now = ("running", s["pid"], _since(s["pid"])) if s["running"] else ("stopped",)
        out.append(Proc(f"service:{name}", name, "service", *now))
    a = app()
    if a["running"]:
        known.add(a["pid"])
        out.append(Proc("app", T("ToolBox-App"), "app", "running", a["pid"], a["since"]))
    rows = _scan(everything)
    ours = known | {r[0] for r in rows if r[2] != "cli"}
    twice = {(pid, name) for pid, _, _, name, _ in rows}     # Windows: tb.exe and a venv start the real one with the same line
    for pid, parents, kind, name, since in rows:
        if pid in known or parents & ours or any((x, name) in twice for x in parents):
            continue
        id = {"localui": "localui", "daemon": f"daemon:{name}"}.get(kind, f"cli:{pid}")
        label = {"localui": T("localUI"), "daemon": T("Daemon")}.get(kind, name)
        out.append(Proc(id, label, kind, "running", pid, since, kind != "cli"))
    return out


def get(id):
    p = next((p for p in find() if id in (p.id, p.id.partition(":")[2])), None)
    if p is None:
        name = id.partition(":")[2] or id
        if name in _manager().get_all_status():
            return Proc(f"service:{name}", name, "service", "stopped")
        raise ProcessError(T("Den Prozess {0} gibt es nicht", id))
    return p


def start(id):
    p = get(id)
    if p.state == "running":
        return
    if p.kind != "service":
        raise ProcessError(T("{0} lässt sich hier nicht starten", p.label))
    r = _manager().start_service(p.label)
    if not r.success:
        raise ProcessError(f"{p.label}: {r.error}")
    end = time.monotonic() + WATCH_S            # under load a broken one lives longer than the half second of the manager
    while time.monotonic() < end:
        if not _manager().is_service_running(p.label)[0]:
            raise ProcessError(f"{p.label}: {_manager().last_output(p.label)}")
        time.sleep(0.2)


def _end(pid, since=None):
    """Asks, waits, ends hard; with all children. -> gone?"""
    import psutil
    try:
        p = psutil.Process(pid)
        if since and abs(p.create_time() - since) > 1:
            return True
        family = [p, *(c for c in p.children(recursive=True) if c.pid != os.getpid())]
        p.terminate()
    except psutil.NoSuchProcess:
        return True
    except psutil.Error as e:
        raise ProcessError(T("PID {0}: {1}", pid, e)) from e
    _, left = psutil.wait_procs(family[:1], GRACE)
    left += [c for c in family[1:] if c.is_running()]
    for c in left:
        try:
            c.kill()
        except psutil.NoSuchProcess:
            continue
    return not psutil.wait_procs(left, 3)[1]


def stop(id):
    p = id if isinstance(id, Proc) else get(id)
    if p.state != "running":
        return
    if not p.can_stop:
        raise ProcessError(T("{0} gehört zu einem Terminal und bleibt offen", p.label))
    if p.kind == "job":
        import psutil

        from ..localCLI import jobs
        try:
            job = psutil.Process(p.pid)
            jobs.stop(p.id.partition(":")[2])
            job.wait(GRACE)
            ok = True
        except (psutil.NoSuchProcess, ToolError):
            ok = True                   # it ended by itself just now
        except psutil.TimeoutExpired:
            ok = _end(p.pid)
    elif p.kind == "service":
        import psutil
        try:
            family = [c for c in psutil.Process(p.pid).children(recursive=True) if c.pid != os.getpid()]
        except psutil.Error:
            family = []
        ok = _manager().stop_service(p.label)
        for c in family:
            if c.is_running():
                _end(c.pid)
    else:
        if p.kind == "app":
            try:
                tell_app("quit")
            except ProcessError:
                pass                    # localUI is gone; then the process is asked itself
            else:
                import psutil
                try:
                    psutil.Process(p.pid).wait(GRACE)
                except psutil.Error:
                    pass
        ok = _end(p.pid, p.since)
    if not ok:
        raise ProcessError(T("{0} lässt sich nicht beenden", p.label))


def restart(id):
    p = get(id)
    stop(p)
    start(p.id)


def tell_app(do):
    from toolboxv2.tb_web.endpoint import local_ui_url
    post(local_ui_url(), "app", do=do)


def post(url, command, **args):
    import urllib.request
    data = json.dumps({"command": command, "args": args}).encode()
    try:
        with urllib.request.urlopen(urllib.request.Request(url + "/tray/command", data, {
                "Content-Type": "application/json"}), timeout=5) as r:
            got = json.loads(r.read())
    except (OSError, ValueError) as e:
        raise ProcessError(T("localUI antwortet nicht: {0}", e)) from e
    if not got.get("ok"):
        raise ProcessError(str(got.get("error")))


def quit_all():
    """Ends everything but the terminals of the person and the icon. -> names of what is still there"""
    def one(p):
        try:
            stop(p)
        except Exception as e:          # one that fails must not save the others; what is left is named
            from toolboxv2.tb_logger import get_logger
            get_logger().warning("tray: %s: %s", p.id, e)
    first = lambda p: p.kind in ("job", "daemon", "app") or p.id in ("service:workers", "service:daemon")   # noqa: E731
    todo = [p for p in find() if p.state == "running" and p.can_stop]
    for step in ([p for p in todo if first(p)], [p for p in todo if not first(p)]):
        if step:
            with ThreadPoolExecutor(len(step)) as pool:
                list(pool.map(one, step))
    time.sleep(0.5)
    return [p.label for p in find() if p.state == "running" and p.can_stop]


KINDS = {"service": N_("Dienst"), "job": N_("Auftrag"), "localui": "localUI", "daemon": N_("Daemon"), "app": N_("App"),
         "cli": N_("Terminal")}
