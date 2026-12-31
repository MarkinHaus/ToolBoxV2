"""tb tray: what runs of the ToolBox, start, stop, quit; and the icon on a desktop (tb_core/tray/md/specs.md §5)."""
from __future__ import annotations

import argparse
import json
import sys
import time

from ...lang import N_, T
from .. import Action, Command, Page, Row, Tool, ToolError


def _state(p):
    return {"running": T("läuft"), "stopped": T("steht")}.get(p.state, T("Fehler"))


def _ago(since):
    if not since:
        return ""
    s = int(time.time() - since)
    return f"{s} s" if s < 60 else f"{s // 60} min" if s < 3600 else f"{s // 3600} h" if s < 86400 else f"{s // 86400} d"


class Tray(Tool):
    title, group, live = "Tray", N_("Status & Übersicht"), 1.0

    def parser(self):
        p = argparse.ArgumentParser(prog="tb tray", description=T("Laufende Teile der ToolBox und das Icon in der Leiste"))
        sub = p.add_subparsers(dest="do")
        sub.add_parser("status", help=T("was läuft")).add_argument("--json", action="store_true")
        sub.add_parser("start", help=T("Icon zeigen"))
        sub.add_parser("stop", help=T("nur das Icon schließen"))
        one = sub.add_parser("proc", help=T("ein Prozess"))
        one.add_argument("what", choices=("start", "stop", "restart", "log"))
        one.add_argument("name")
        sub.add_parser("quit", help=T("alles beenden")).add_argument("--yes", action="store_true", help=T("ohne Rückfrage"))
        sub.add_parser("autostart", help=T("nach der Anmeldung starten")).add_argument("to", choices=("on", "off"))
        menu = sub.add_parser("menu", help=T("das Menü des Icons"))
        menu.add_argument("--json", action="store_true")
        menu.add_argument("--was-running", default="", help=argparse.SUPPRESS)
        sub.add_parser("do", help=T("ein Klick auf einen Eintrag")).add_argument("id")
        return p

    def main(self, argv):
        from ... import tray
        from ...tray import processes
        a = self.parser().parse_args(argv)
        try:
            return getattr(self, "_" + (a.do or "bare"))(a) or 0
        except (tray.NoDesktop, processes.ProcessError) as e:
            print(e, file=sys.stderr)
            return 1

    def _bare(self, a):
        from ... import tray
        if not tray.why_not():
            return self._start(a)
        a.json = False
        return self._status(a)

    def _status(self, a):
        from dataclasses import asdict

        from ... import tray
        from ...tray import processes
        icon = tray.status()
        if a.json:
            print(json.dumps({"icon": icon, "processes": [asdict(p) for p in processes.find()]}))
            return
        for p in processes.overview():
            print(f"{'●' if p.state == 'running' else '○'} {p.label:24} {T(processes.KINDS[p.kind]):10} {_state(p):8} "
                  f"{p.pid or '':>8} {_ago(p.since) if p.pid else ''}")
        print(T("Icon: läuft") if icon["running"] else T("Icon: aus. {0}", icon["reason"]))

    def _start(self, a):
        from ... import tray
        tray.start()

    def _stop(self, a):
        from ... import tray
        tray.stop()

    def _proc(self, a):
        from ...tray import processes
        if a.what == "log":
            return self._log(a.name)
        getattr(processes, a.what)(a.name)

    def _log(self, name):
        from toolboxv2.utils.clis.service_manager import ServiceManager
        path = ServiceManager().log_path(name)
        if not path.exists():
            raise ToolError(T("{0} hat noch nichts geschrieben", name))
        with open(path, encoding="utf-8", errors="replace") as f:
            try:
                while True:
                    print(f.read(), end="", flush=True)
                    if not sys.stdout.isatty():
                        return
                    time.sleep(0.5)
            except KeyboardInterrupt:
                return

    def _quit(self, a):
        from toolboxv2.tb_manifest import get_manifest

        from ...tray import menu, processes
        if not a.yes:
            jobs = sum(p.kind == "job" and p.state == "running" for p in processes.find())
            profile = get_manifest().app.profile
            why = (T("{0} Aufträge laufen", jobs) if jobs else
                   T("Das ist ein Server, seine Webseite geht aus") if profile and profile.value == "server" else "")
            nobody = processes.ProcessError(T("{0}. Trotzdem beenden: tb tray quit --yes", why))
            if why and not sys.stdin.isatty():
                raise nobody
            try:
                if why and input(T("{0}. Zum Beenden „beenden“ eintippen: ", why)).strip() != T("beenden"):
                    return 1
            except EOFError:                        # Windows calls NUL a terminal
                raise nobody from None
        try:
            menu.quit_all()
        except processes.ProcessError as e:
            menu.tell(str(e))
            raise

    def _autostart(self, a):
        from ...tray import autostart
        autostart.switch(a.to == "on")

    def _menu(self, a):
        from ...tray import menu
        print(json.dumps(menu.data([x for x in a.was_running.split(",") if x])))

    def _do(self, a):
        from ...tray import menu
        menu.run(a.id)

    def page(self, path, query, limit):
        from ...tray import processes
        rows = [Row(p.id, (p.label, T(processes.KINDS[p.kind]), _state(p), str(p.pid or ""), _ago(p.since) if p.pid else ""),
                    {"running": "ok", "error": "error"}.get(p.state, "off"))
                for p in processes.overview() if query.lower() in f"{p.label} {p.kind}".lower()]
        return Page("Tray", (T("Name"), T("Art"), T("Zustand"), "PID", T("seit")), tuple(rows[:limit]), total=len(rows))

    def _act(self, do):
        def run(path, row_id):
            from ...tray import processes
            what = do or ("stop" if processes.get(row_id).state == "running" else "start")
            try:
                getattr(processes, what)(row_id)
            except processes.ProcessError as e:
                raise ToolError(str(e)) from e
            return {"stop": T("gestoppt"), "start": T("gestartet"), "restart": T("neu gestartet")}[what]
        return run

    def _end(self, path, row_id):
        from ...tray import menu, processes
        try:
            menu.quit_all()
        except processes.ProcessError as e:
            raise ToolError(str(e)) from e
        return T("beendet")

    def _show(self, path, row_id):
        kind, _, name = row_id.partition(":")
        if kind != "service":
            raise ToolError(T("Nur Dienste haben hier ein Log"))
        return Command(("tray", "proc", "log", name))

    def actions(self, path):
        return (Action("s", T("starten/stoppen"), self._act("")), Action("r", T("neu starten"), self._act("restart")),
                Action("l", T("Log"), self._show),
                Action("q", T("alles beenden"), self._end, admin=True, confirm=T("beenden"), needs_row=False))


TOOL = Tray()
