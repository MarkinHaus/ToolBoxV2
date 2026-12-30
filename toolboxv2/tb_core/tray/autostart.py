"""The entry that runs `tb --sm` after the login of this person. No admin rights, nothing of others is touched."""
import os
import plistlib
import shlex
import subprocess
import sys
from pathlib import Path

from ..lang import T
from .processes import ProcessError

NAME = "ToolBoxV2"
RUN = r"Software\Microsoft\Windows\CurrentVersion\Run"


def _home():
    from toolboxv2.tb_manifest import home
    return str(home())


def _login():
    from . import tb
    cmd = tb("--sm")
    if cmd is None:
        raise ProcessError(T("Die ToolBox ist nicht installiert, nur die App"))
    return cmd


def _windows(on):
    import winreg
    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, RUN) as key:
        if on:
            python, *rest = _login()
            code = f"import os,runpy,sys;os.environ['TB_HOME']={_home()!r};sys.argv[1:]=['--sm'];" \
                   "runpy.run_module('toolboxv2',run_name='__main__')"
            winreg.SetValueEx(key, NAME, 0, winreg.REG_SZ, subprocess.list2cmdline(
                [python, "-c", code] if rest[0] == "-m" else [python, *rest]))
        else:
            try:
                winreg.DeleteValue(key, NAME)
            except FileNotFoundError:
                pass


def _mac_file():
    return Path.home() / "Library" / "LaunchAgents" / "com.toolboxv2.tray.plist"


def _mac(on):
    path = _mac_file()
    if not on:
        return path.unlink(missing_ok=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(plistlib.dumps({
        "Label": "com.toolboxv2.tray", "RunAtLoad": True, "EnvironmentVariables": {"TB_HOME": _home()},
        "ProgramArguments": _login()}))


def _linux_file():
    return Path(os.getenv("XDG_CONFIG_HOME") or Path.home() / ".config") / "autostart" / "toolboxv2.desktop"


def _linux(on):
    path = _linux_file()
    if not on:
        return path.unlink(missing_ok=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    run = shlex.join(["env", f"TB_HOME={_home()}", *_login()])
    path.write_text(f"[Desktop Entry]\nType=Application\nName=ToolBox\nExec={run}\nTerminal=false\n", encoding="utf-8")


def is_on():
    if sys.platform != "win32":
        return (_mac_file() if sys.platform == "darwin" else _linux_file()).exists()
    import winreg
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN) as key:
            winreg.QueryValueEx(key, NAME)
            return True
    except FileNotFoundError:
        return False


def switch(on):
    from toolboxv2.utils.clis.service_manager import ServiceManager
    {"win32": _windows, "darwin": _mac}.get(sys.platform, _linux)(on)
    ServiceManager().configure_service("tray", auto_start=on)
