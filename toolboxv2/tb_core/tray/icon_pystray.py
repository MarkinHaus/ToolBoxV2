"""The icon on Windows and macOS with pystray: the icon in the main thread, watching in a second one."""
import subprocess
import sys
import threading

import pystray
from PIL import Image

QUIET = {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32" else {}


class Icon:
    def __init__(self, shell):
        self.shell, self.again = shell, threading.Event()
        self.icon = pystray.Icon("toolbox", Image.open(shell.ico).convert("RGBA"), "ToolBox", menu=pystray.Menu(self.items))

    def items(self):
        return self.rows(self.shell.menu["entries"])

    def rows(self, entries):
        return [pystray.Menu.SEPARATOR if not e["label"] else pystray.MenuItem(
            e["label"], pystray.Menu(*self.rows(e["children"])) if e["children"] else self.click(e["id"]),
            enabled=e["enabled"]) for e in entries]

    def tb(self, argv):
        return subprocess.run(argv, input=b"", capture_output=True, **QUIET)

    def click(self, id):
        def run():
            p = self.tb(self.shell.argv("do", id))
            if p.returncode:
                self.icon.notify(p.stderr.decode("utf-8", "replace").strip()[-250:], "ToolBox")
            self.shell.seen = None
            self.again.set()
        return lambda icon, item: threading.Thread(target=run, daemon=True).start()

    def watch(self):
        ready = False
        while not self.shell.stopped():
            if self.shell.look():
                p = self.tb(self.shell.menu_argv())
                if p.returncode == 0:
                    old = self.shell.menu["entries"]
                    for text in self.shell.take(p.stdout):
                        self.icon.notify(text[-250:], "ToolBox")
                    if self.shell.menu["entries"] != old:
                        self.icon.update_menu()
                    if not self.shell.menu.get("enabled", True):
                        break
                else:
                    print(p.stderr.decode("utf-8", "replace"), file=sys.stderr, flush=True)
            if not ready:
                ready = True
                self.icon.visible = True
                self.shell.tell(ready=True)
            if text := self.shell.note():
                self.icon.notify(text[-250:], "ToolBox")
            self.again.wait(self.shell.look_s)
            self.again.clear()
        self.icon.stop()

    def run(self):
        self.icon.run(setup=lambda icon: self.watch())


def run(shell):
    Icon(shell).run()
    return ""
