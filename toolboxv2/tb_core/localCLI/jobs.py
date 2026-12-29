"""Background jobs: one folder each in TB_HOME/.info/jobs, so every CLI sees the same ones and none has to live."""
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from ..lang import N_, T
from ..cliAdapter import ToolError, guard

KEEP = 50
_RULER = re.compile(r"^[\s\-=═─]*(EndOfD)?[\s\-=═─]*$|^System\$\S+ Running in")      # frame around a result, not the result


NO_TERMINAL = N_("braucht ein Terminal")            # part of the message of a command that wants a person
STATES = {"ok": N_("fertig"), "stopped": N_("gestoppt"), "lost": N_("abgebrochen")}


def short(line):
    """What a person calls it: `tb -c Probe add --kwargs a=1` is Probe.add."""
    line = line.removeprefix("tb ")
    if m := re.match(r"-c (\S+) (\S+)", line):
        return ".".join(m.groups())
    return line.removeprefix("-m ").partition(" --kwargs")[0]


def state(job):
    s = job["seconds"]
    if job["status"] == "running":
        return T("läuft {0}:{1:02}", int(s // 60), int(s % 60))
    if job["status"] == "error":
        return T("Exit-Code {0}", job['code'])
    took = f"{s:.1f} s".replace(".", ",") if s < 60 else f"{int(s // 60)}:{int(s % 60):02} min"
    return f"{T(STATES.get(job['status'], job['status']))} {took if job['status'] == 'ok' else ''}".strip()


def _root():
    from toolboxv2.tb_manifest import info_dir
    return Path(info_dir()) / "jobs"


def _json(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _born(pid):
    """Start time of a process: with it a reused number is recognised."""
    import psutil
    try:
        p = psutil.Process(pid)
        return None if p.status() == psutil.STATUS_ZOMBIE else p.create_time()
    except psutil.Error:
        return None


def _alive(proc):
    return bool(proc) and _born(proc.get("pid", -1)) == proc.get("born", 0)


def start(argv, shown=None, env=None):
    """Runs `tb <argv>` in the background. -> id. `shown` is argv with hidden secrets."""
    from ..localUI.commands import _python, command_line
    from ..localUI.store import new_id
    if guard.terminal_only(argv):
        raise ToolError(T("tb {0} gibt ein Geheimnis aus und läuft nur im Terminal", ' '.join(argv[:2])))
    _prune()
    id = new_id()
    folder = _root() / id
    old = os.umask(0o077)
    try:
        folder.mkdir(parents=True)
        os.chmod(_root(), 0o700)
        (folder / "job.json").write_text(json.dumps(
            {"line": command_line(shown or argv), "started": time.time()}, ensure_ascii=False), encoding="utf-8")
        hide = [a.partition("=")[2] or a for a, b in zip(argv, shown or argv) if a != b]
        group = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW}
                 if sys.platform == "win32" else {"start_new_session": True})
        p = subprocess.Popen(
            [sys.executable, str(Path(__file__).with_name("job_runner.py")), str(folder),
             *_python("from toolboxv2.__main__ import main_runner; main_runner()", *argv)],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1", "NO_COLOR": "1",
                 "COLUMNS": "120", **(env or {}),
                 "TB_JOB_HIDE": json.dumps([h for h in hide if len(h) > 3])}, **group)
        (folder / "proc.json").write_text(json.dumps({"pid": p.pid, "born": _born(p.pid)}))
    finally:
        os.umask(old)
    return id


def get(id):
    folder = _root() / id
    job, end, proc = _json(folder / "job.json"), _json(folder / "end.json"), _json(folder / "proc.json")
    if not job:
        return None
    if not end and proc and not _alive(proc):
        end = _json(folder / "end.json") or {"status": "lost"}      # it may have ended just now
    text = _text(folder, 4000)
    return {"id": id, "line": job["line"], "started": job["started"], "status": end.get("status", "running"),
            "code": end.get("code"), "seconds": end.get("seconds", round(time.time() - job["started"], 1)),
            "last": next((x.strip() for x in reversed(text.split("\n")) if x.strip() and not _RULER.match(x)), ""),
            "asked": bool(end.get("code")) and any(
                x in text for x in ("EOFError", "EOF when reading", NO_TERMINAL, T(NO_TERMINAL))),
            "pid": proc.get("pid")}


def all():
    """All jobs, newest first."""
    try:
        ids = sorted((d.name for d in os.scandir(_root()) if d.is_dir()), reverse=True)
    except FileNotFoundError:
        return []
    return [j for j in map(get, ids) if j]


def _text(folder, last=None):
    from ..localUI.commands import _ANSI, _SPINNER
    data = b""
    for name in ("out.old", "out"):
        try:
            with open(folder / name, "rb") as f:
                if last:
                    f.seek(max(0, os.fstat(f.fileno()).st_size - last))
                data += f.read()
        except FileNotFoundError:
            continue
    lines = [x.rstrip("\r").split("\r")[-1] for x in _ANSI.sub("", data.decode("utf-8", "replace")).split("\n")]
    return "\n".join(x for x in lines if not _SPINNER.match(x))


def output(id):
    folder = _root() / id
    return (T("… Anfang gekürzt\n") if (folder / "out.cut").exists() else "") + _text(folder)


def stop(id):
    """Ends the job and what it started, only if the number still belongs to it."""
    proc = _json(_root() / id / "proc.json")
    if not _alive(proc):
        raise ToolError(T("Dieser Auftrag läuft nicht mehr"))
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc["pid"])], capture_output=True)
    else:
        os.killpg(proc["pid"], signal.SIGTERM)


def _prune():
    done = [j["id"] for j in all() if j["status"] != "running"]
    for id in done[KEEP - 1:]:
        shutil.rmtree(_root() / id, ignore_errors=True)
