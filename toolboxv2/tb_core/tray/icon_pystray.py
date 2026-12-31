"""The icon on Windows and macOS with pystray: the icon in the main thread, watching in a second one."""
import subprocess
import sys
import threading

import pystray
from PIL import Image

QUIET = {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32" else {}


class MacIcon(pystray.Icon):
    """AppKit may only be changed by the main thread, and never while the menu is open: the click would hit another entry."""

    def __init__(self, *args, **kw):
        import AppKit
        AppKit.NSApplication.sharedApplication().setActivationPolicy_(1)        # accessory: no Python in the Dock
        super().__init__(*args, **kw)

    def _later(self, do):
        import CoreFoundation as C
        loop = C.CFRunLoopGetMain()
        C.CFRunLoopPerformBlock(loop, C.kCFRunLoopDefaultMode, do)
        C.CFRunLoopWakeUp(loop)

    def _show(self):
        self._later(super()._show)

    def _hide(self):
        self._later(super()._hide)

    def _update_menu(self):
        self._later(super()._update_menu)

    def _stop(self):
        self._later(super()._stop)


class Icon:
    def __init__(self, shell):
        self.shell, self.again = shell, threading.Event()
        kind = MacIcon if sys.platform == "darwin" else pystray.Icon
        self.icon = kind("toolbox", Image.open(shell.ico).convert("RGBA"), "ToolBox", menu=pystray.Menu(self.items))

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
                self.note(p.stderr.decode("utf-8", "replace").strip())
            self.shell.seen = None
            self.again.set()
        return lambda icon, item: threading.Thread(target=run, daemon=True).start()

    def note(self, text):
        if self.shell.quiet(text):
            return
        try:
            self.icon.notify(text[-250:], "ToolBox")
        except Exception as e:          # a message that cannot be shown is no reason to lose the icon
            print(f"{text}\n{type(e).__name__}: {e}", file=sys.stderr, flush=True)

    def watch(self):
        try:
            self._watch()
        finally:                        # never an icon that nobody looks after
            self.icon.stop()

    def _watch(self):
        ready = False
        while not self.shell.stopped():
            if self.shell.look():
                p = self.tb(self.shell.menu_argv())
                if p.returncode == 0:
                    old = self.shell.menu["entries"]
                    for text in self.shell.take(p.stdout):
                        self.note(text)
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
                self.note(text)
            self.again.wait(self.shell.look_s)
            self.again.clear()

    def run(self):
        self.icon.run(setup=lambda icon: self.watch())


def run(shell):
    Icon(shell).run()
    return ""
