"""The icon: `python icon.py <info folder> <command line of tb tray>`. A thin shell, so that it costs next to nothing all day.

It must not import toolboxv2 (that alone is 44 MB). The menu and every click are a short `tb tray …` of their own.
The icon runs in the main thread: macOS demands it, Windows wants window and messages in the same thread.
"""
import importlib
import json
import os
import sys
import time
from pathlib import Path


def lock(path):
    """Held until the process ends, also after a crash. None: another icon has it."""
    f = open(path, "a+b")
    try:
        if os.name == "nt":
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        return None
    return f


class Shell:
    """What is the same for every desktop: watching, calling `tb`, saying why something failed."""

    look_s, ico = 2, Path(__file__).parents[1] / "localUI" / "static" / "favicon.ico"

    def __init__(self, info, tray):
        self.info, self.tray = Path(info), tray
        self.menu, self.seen, self.running = {"entries": [], "pids": [], "paths": []}, None, []

    def tell(self, **state):
        tmp = self.info / f"tray.json.{os.getpid()}"
        tmp.write_text(json.dumps({"pid": os.getpid(), **state}), encoding="utf-8")
        os.replace(tmp, self.info / "tray.json")

    def look(self):
        """Has something changed? Only file times and known numbers: 0.1 ms."""
        import psutil
        now = [psutil.pid_exists(p) for p in self.menu["pids"]]
        for path in self.menu["paths"]:
            try:
                now.append(os.stat(path).st_mtime_ns)
            except OSError:
                now.append(0)
        changed, self.seen = now != self.seen, now
        return changed

    def note(self):
        """A message somebody left for the person; '' if none."""
        path = self.info / "tray.note"
        try:
            text = path.read_text(encoding="utf-8")
            path.unlink()
            return text
        except FileNotFoundError:
            return ""

    def stopped(self):
        if not self.info.is_dir():      # uninstalled: nobody could reach this icon any more
            return True
        try:
            os.unlink(self.info / "tray.stop")
            return True
        except FileNotFoundError:
            return False

    def argv(self, *args):
        return [*self.tray, *args]

    def menu_argv(self):
        return self.argv("menu", "--json", "--was-running", ",".join(self.running))

    def take(self, out):
        """The answer of `tb tray menu`. -> [notes]"""
        self.menu = json.loads(out.decode("utf-8").strip().splitlines()[-1])
        self.look()
        self.running = self.menu["running"]
        return self.menu["notes"]


def main(info, *tray):
    for _ in range(10):             # `running()` holds it for a moment, another icon for good
        held = lock(Path(info) / "tray.lock")
        if held is not None:
            break
        time.sleep(0.05)
    if held is None:
        return 0
    shell = Shell(info, tray)
    shell.stopped()                 # a request from before this start
    shell.tell(ready=False)
    name = "icon_dbus" if sys.platform.startswith("linux") else "icon_pystray"
    reason = importlib.import_module(f".{name}" if __package__ else name, __package__ or None).run(shell)
    shell.tell(ready=False, reason=reason)
    return 3 if reason else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
