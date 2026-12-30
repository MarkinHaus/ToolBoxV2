"""Installs, updates and uninstalls the ToolBox with its real installer (started by .github/workflows/tray.yml).

For a machine that is thrown away: it enters the start after login for this person.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).parents[4]
WINDOWS = sys.platform == "win32"
where = Path(tempfile.mkdtemp()) / "ToolBox"
wheel = next((REPO / "wheel").glob("*.whl"))
env = {**{k: v for k, v in os.environ.items() if k not in ("TB_HOME", "PYTHONPATH")}, "TB_WHEEL": str(wheel)}


def installer(windows, other, answers=""):
    cmd = (["powershell", "-ExecutionPolicy", "Bypass", "-File", REPO / "installer.ps1", "-Path", where, *windows] if WINDOWS
           else ["bash", REPO / "installer.sh", f"--path={where}", *other])
    p = subprocess.run(cmd, env=env, input=answers, text=True, capture_output=True, encoding="utf-8", errors="replace",
                       timeout=600, cwd=where.parent)
    print(p.stdout[-3500:], p.stderr[-3500:], f"-> {p.returncode}", flush=True)
    assert p.returncode == 0


def tb(*args):
    p = subprocess.run([where / "bin" / ("tb.exe" if WINDOWS else "tb"), *args], env=env, input="", text=True,
                       capture_output=True, encoding="utf-8", errors="replace", timeout=120, cwd=where.parent)
    assert p.returncode == 0, (args, p.stdout[-1500:], p.stderr[-1500:])
    return p.stdout


def icon():
    return json.loads(tb("tray", "status", "--json"))["icon"]


def entry():
    if not WINDOWS:
        return (Path.home() / "Library" / "LaunchAgents" / "com.toolboxv2.tray.plist").exists()
    import winreg
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Run") as key:
            return winreg.QueryValueEx(key, "ToolBoxV2")[0]
    except FileNotFoundError:
        return False


installer(["-Mode", "uv", "-AssumeYes", "yes", "-TbProfile", "local", "-Ui", "none"],
          ["--mode=uv", "--yes", "--profile=local", "--ui=none"])
print("entry:", entry(), flush=True)
assert entry(), "the start after login is preselected"
tb("tray", "start")
first = icon()
assert first["running"], first
print("icon runs; now the update", flush=True)
installer(["-Update"], ["--update"])
second = icon()
assert second["running"] and second["pid"] != first["pid"], (first, second)
print("a new icon runs; now the end", flush=True)
installer(["-Uninstall"], ["--uninstall"], "y\ny\n")
assert not entry(), "the entry is left"
import psutil  # noqa: E402  (installed by the workflow's python only here)
end = time.monotonic() + 15
while psutil.pid_exists(second["pid"]) and time.monotonic() < end:
    time.sleep(0.2)
assert not psutil.pid_exists(second["pid"]), "the icon is left"
print("left:", list(where.rglob("*"))[:5] if where.exists() else "nothing")
shutil.rmtree(where.parent, ignore_errors=True)
