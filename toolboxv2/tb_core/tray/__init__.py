"""The one tray of the ToolBox: a process of its own for the icon, and `tb tray` for everything else (md/specs.md)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

START_S = 80            # a busy Windows needs its time; if the icon ends, nobody waits


class NoDesktop(Exception):
    """No icon possible; the text says why."""


def _info():
    from toolboxv2.tb_manifest import info_dir
    folder = Path(info_dir())
    (folder / "pids").mkdir(parents=True, exist_ok=True)
    return folder


def _state():
    try:
        return json.loads((_info() / "tray.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def running():
    """PID of the icon, None if there is none. The lock decides, not a number that somebody else may have by now."""
    from toolboxv2.tb_manifest._fileio import _try_lock, _unlock
    with open(_info() / "tray.lock", "a+b") as f:
        try:
            _try_lock(f)
        except OSError:
            return _state().get("pid") or 0
        _unlock(f)
    return None


def why_not():
    """Why there can be no icon here; '' if there can."""
    from toolboxv2.tb_manifest import get_manifest

    from ..lang import T
    m = get_manifest(reload=True)
    if not m.tray.enabled:
        return T("Das Tray ist im Manifest ausgeschaltet (tray.enabled)")
    if os.getenv("SSH_CONNECTION") or os.getenv("SSH_TTY"):
        return T("Über SSH gibt es kein Icon. `tb tray` zeigt die Prozesse hier")
    if m.app.profile and m.app.profile.value == "server":
        return T("Im Profil Server gibt es kein Icon. `tb tray` zeigt die Prozesse")
    if sys.platform.startswith("linux") and not (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")):
        return T("Hier ist kein Desktop. `tb tray` zeigt die Prozesse")
    import importlib.util
    need = "dbus_fast" if sys.platform.startswith("linux") else "pystray"
    if importlib.util.find_spec(need) is None:
        return T("Es fehlt das Paket {0}: pip install \"toolboxv2[tray]\"", need)
    return ""


def packed():
    """Is this the sidecar `tb-worker` of the desktop app, a program without `python -m`?"""
    return bool(getattr(sys, "frozen", False) or "__compiled__" in vars(sys.modules["toolboxv2"])
                or Path(sys.executable).stem.startswith("tb-worker"))


def tb(*args):
    """Command line of `tb <args>`; None: the packed app is there, but no ToolBox is installed."""
    if not packed():
        return [sys.executable, "-m", "toolboxv2", *args]
    import shutil

    from toolboxv2.tb_manifest import home
    found = shutil.which("tb", path=str(home() / "bin")) or shutil.which("tb")
    return [found, *args] if found else None


def command(*args):
    """Command line of `tb tray <args>`."""
    return tb("tray", *args) or [sys.executable, "--tb-tray", *args]


def _spawn():
    info = _info()
    python = sys.executable
    if sys.platform == "win32" and not packed():
        quiet = Path(python).with_name(Path(python).name.lower().replace("python.exe", "pythonw.exe"))
        python = str(quiet) if quiet.exists() else python
    if sys.platform == "win32":
        how = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW}
    else:
        how = {"start_new_session": True}
    with open(info / "tray.log", "wb") as log:
        icon = ["--tray"] if packed() else [str(Path(__file__).with_name("icon.py"))]
        return subprocess.Popen([python, *icon, str(info), *command()],
                                stdin=subprocess.DEVNULL, stdout=log, stderr=log, **how)


def start():
    """The icon is there afterwards, or NoDesktop says why not. -> PID"""
    from ..lang import T
    if reason := why_not():
        raise NoDesktop(reason)
    p, end = None if running() is not None else _spawn(), time.monotonic() + START_S
    while time.monotonic() < end:
        now = running()
        if now is not None and _state().get("ready"):
            return now
        if p is not None and p.poll() and running() is None:
            break
        time.sleep(0.05)
    if _state().get("reason") == "no bar":
        raise NoDesktop(T("Dieser Desktop zeigt keine Tray-Icons. `tb tray` zeigt die Prozesse"))
    raise NoDesktop(T("Das Icon ist nicht gestartet: {0}", (_info() / "tray.log").read_text(errors="replace")[-800:]))


def ensure():
    """Starts the icon if it may and does not run yet. Never waits, never raises for "not here"."""
    if why_not() or running() is not None:
        return
    if sys.platform == "win32":         # not as our child: taskkill /T on a service would end the icon too
        subprocess.Popen(command("start"), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         creationflags=subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW)
    else:
        _spawn()


def stop():
    """Ends the icon, only the icon."""
    pid = running()
    if pid is None:
        return
    (_info() / "tray.stop").touch()
    from .processes import _since
    end = time.monotonic() + 6          # the lock falls a moment before the process is gone
    while (running() is not None or pid and _since(pid)) and time.monotonic() < end:
        time.sleep(0.05)
    if running() is not None and pid:
        import psutil
        psutil.Process(pid).kill()


def status():
    pid = running()
    reason = "" if pid is not None else why_not()
    if pid is None and not reason and _state().get("reason") == "no bar":
        from ..lang import T
        reason = T("Dieser Desktop zeigt keine Tray-Icons. `tb tray` zeigt die Prozesse")
    return {"running": pid is not None, "pid": pid, "reason": reason}
