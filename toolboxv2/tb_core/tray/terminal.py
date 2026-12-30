"""A terminal window of its own with `tb <argv>`."""
import shlex
import shutil
import subprocess
import sys

from ..lang import T
from .processes import ProcessError


def terminal_command(argv):
    """Argument list that shows `argv` in a visible terminal, None if there is no terminal program."""
    if sys.platform == "darwin":
        line = shlex.join(argv).replace("\\", "\\\\").replace('"', '\\"')
        return ["osascript", "-e", f'tell application "Terminal" to do script "{line}"',
                "-e", 'tell application "Terminal" to activate']
    for name, flag in (("x-terminal-emulator", "-e"), ("gnome-terminal", "--"), ("konsole", "-e"), ("xterm", "-e")):
        if path := shutil.which(name):
            return [path, flag, *argv]
    return None


def open_terminal(argv=()):
    from . import tb
    cmd = tb(*argv)
    if cmd is None:
        raise ProcessError(T("Die ToolBox ist nicht installiert, nur die App"))
    if sys.platform == "darwin":            # the shell in Terminal does not get our environment
        from toolboxv2.tb_manifest import home
        cmd = ["env", f"TB_HOME={home()}", *cmd]
    if sys.platform == "win32":
        python = cmd[0].replace("pythonw.exe", "python.exe")
        subprocess.Popen([python, *cmd[1:]], creationflags=subprocess.CREATE_NEW_CONSOLE)
    elif cmd := terminal_command(cmd):
        subprocess.Popen(cmd, start_new_session=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL)
    else:
        raise ProcessError(T("Kein Terminalprogramm gefunden"))
