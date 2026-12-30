"""Runs on Windows or in Wine (started by test_windows.py): operates the tray, writes what it saw as JSON.

    python _win_run.py <result.json> <repo>
"""
import json
import os
import subprocess
import sys
import time
import traceback
import winreg
from pathlib import Path

RESULT, REPO = sys.argv[1:3]
sys.path[:0] = [REPO]
import _win_menu as M  # noqa: E402
import psutil  # noqa: E402

RUN = r"Software\Microsoft\Windows\CurrentVersion\Run"
seen = {}


def tb(*args):
    # an empty pipe as input: Wine has no usable NUL for it
    return subprocess.run([sys.executable, "-m", "toolboxv2", *args], input="", capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=90)


def status():
    return json.loads(tb("tray", "status", "--json").stdout)


def menu():
    return json.loads(tb("tray", "menu", "--json").stdout)["entries"]


def state(id):
    return next((p for p in status()["processes"] if p["id"] == id), {})


def gone(pid, timeout=30):
    end = time.monotonic() + timeout
    while psutil.pid_exists(pid) and time.monotonic() < end:
        time.sleep(0.1)
    return not psutil.pid_exists(pid)


def run_entries():
    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, RUN) as key:
        out = {}
        for i in range(winreg.QueryInfoKey(key)[1]):
            name, value, _ = winreg.EnumValue(key, i)
            out[name] = value
        return out


def service():
    from toolboxv2.utils.clis.service_manager import ServiceManager
    m = ServiceManager()
    m.configure_service("ruhe", auto_start=True, custom=True, args=["-c", "Nap", "rest"])
    r = m.start_service("ruhe")
    assert r.success, r.error
    return r.pid


def main():
    pid = seen["service"] = service()
    starts = [subprocess.Popen([sys.executable, "-m", "toolboxv2", "tray", "start"], stdin=subprocess.PIPE,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) for _ in range(5)]
    seen["starts"] = [p.wait(90) for p in starts]
    icon = status()["icon"]["pid"]
    time.sleep(3)
    seen["icons"], seen["icon"] = M.icon_processes(), icon
    seen["threads"] = M.threads(icon)
    seen["memory_mb"] = round(psutil.Process(icon).memory_info().private / 2**20, 1)
    seen["menu"] = M.read(icon)

    M.click(icon, menu(), "Prozesse", "ruhe", "Stoppen")
    seen["stopped"] = gone(pid)
    seen["state_after_stop"] = state("service:ruhe").get("state")

    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, RUN) as key:
        winreg.SetValueEx(key, "Musik", 0, winreg.REG_SZ, "musik.exe")
    seen["autostart"] = [tb("tray", "autostart", "on").returncode, run_entries(),
                         tb("tray", "autostart", "off").returncode, run_entries()]

    pid = service()
    M.click(icon, menu(), "Beenden")
    seen["quit"] = [gone(pid), gone(icon)]


try:
    main()
except BaseException:
    seen["error"] = traceback.format_exc()
    for log in Path(os.environ["TB_HOME"]).glob(".info/tray.*"):
        seen["error"] += f"\n--- {log.name}\n{log.read_text(encoding='utf-8', errors='replace')[-1500:]}"
with open(RESULT, "w", encoding="utf-8") as f:
    json.dump(seen, f)
os._exit(0)
