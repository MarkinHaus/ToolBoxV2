"""The entry that runs `tb --sm` after the login of this person. No admin rights, nothing of others is touched."""
import os
import plistlib
import subprocess
import sys
from pathlib import Path

from toolboxv2.tb_manifest import info_dir

from ..lang import T
from .processes import ProcessError

NAME = "ToolBoxV2"
RUN = r"Software\Microsoft\Windows\CurrentVersion\Run"
LOGIN = '''"""Started by Windows after the login (tb tray autostart on)."""
import os
import runpy
import sys

sys.path.pop(0)
sys.stdout = sys.stderr = open(__file__ + ".log", "w", encoding="utf-8")      # there is no window
os.environ["TB_HOME"] = {home!r}
runpy.run_module("toolboxv2", run_name="__main__")
'''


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
            cmd = _login()
            if cmd[1] == "-m":              # Windows takes at most 260 characters here, and python.exe opens a window
                file = info_dir() / "login.py"
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_text(LOGIN.format(home=_home()), encoding="utf-8")
                quiet = Path(cmd[0]).with_name("pythonw.exe")
                cmd = [str(quiet) if quiet.exists() else cmd[0], str(file), "--sm"]
            winreg.SetValueEx(key, NAME, 0, winreg.REG_SZ, subprocess.list2cmdline(cmd))
        else:
            try:
                winreg.DeleteValue(key, NAME)
            except FileNotFoundError:
                pass
            (info_dir() / "login.py").unlink(missing_ok=True)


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


def _quote(word):
    """For Exec= (Desktop Entry Specification): double quotes only, and % starts a field code."""
    for c in '\\"`$':
        word = word.replace(c, "\\" + c)
    return '"' + word.replace("\\", "\\\\").replace("%", "%%") + '"'


def _linux_file():
    return Path(os.getenv("XDG_CONFIG_HOME") or Path.home() / ".config") / "autostart" / "toolboxv2.desktop"


def _linux(on):
    path = _linux_file()
    if not on:
        return path.unlink(missing_ok=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    run = " ".join(map(_quote, ["env", f"TB_HOME={_home()}", *_login()]))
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
