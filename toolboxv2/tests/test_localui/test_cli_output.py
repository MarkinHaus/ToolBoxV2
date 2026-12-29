"""Local CLI: unknown commands, log area, `clear`, colours, and faults of F2 in F4. Real `tb` in a real terminal."""
import re
import sys
import time
import unittest

from toolboxv2.tb_core.localCLI.output import Output
from toolboxv2.tb_core.localCLI.tests._terminal import DOWN, ENTER, ESC, F2, F4, NO_PTY, CLICase, Terminal, marked

F9, CTRL_L = "\x1b[20~", "\x0c"
COLOUR = re.compile(r"\x1b\[(?:[0-9;]*;)?(?:3[0-7]|4[0-7]|9[0-7]|10[0-7])(?:;[0-9;]*)?m")


@NO_PTY
class UnknownTest(CLICase):

    def test_a_similar_name_never_starts_unasked(self):
        """`quit` is close to `gui init`, which downloads and installs."""
        t = self.open()
        t.press("hallo_home")
        t.until("Ähnlich", 40)
        t.until(marked("hello_home"), 10)
        t.press(ENTER)
        t.until("Den Befehl „hallo_home“ gibt es nicht", 10)
        t.settle(1)
        self.assertEqual([], self.jobs())
        t.press(DOWN + "\x1b[A" + ENTER)                # chosen by hand: now it is meant
        self.assertEqual("ok", self.finished()["status"])

    def test_unknown_while_the_catalog_is_still_read(self):
        t = self.open()
        t.press("xqzzy" + ENTER)
        t.until("Den Befehl „xqzzy“ gibt es nicht", 40)
        t.press(ESC)
        t.gone("xqzzy")
        self.search(t, "tb probe.add", "Probe.add")     # with the `tb` one is used to
        self.assertFalse(t.ended())


@NO_PTY
class FaultTest(CLICase):

    def test_faults_of_a_page_do_not_end_the_menu(self):
        """Drawing, a key, and a foreground command that calls sys.exit()."""
        script = self.home.path / "broken_page.py"
        script.write_text('''
import asyncio, sys
from toolboxv2.tb_core.cliAdapter import Page, Row
from toolboxv2.tb_core.localCLI.pages import Foreground, Local, Screen
class P(Local):
    title, mode = "Seite", "ok"
    def page(self, path, query, limit): return Page("Seite", rows=(Row("a", ("Zeile",)),))
    def keys(self): return ["Enter"]
    def paint(self, row): raise ValueError("Farbe kaputt")
    def enter(self, path, row, whole=False, all=False): return Foreground(lambda: sys.exit(3))
    def below(self):
        if self.mode == "bad": raise ValueError("Zeichnen kaputt")
        return []
p = P()
def bad(screen): p.mode = "bad"
def key(screen): p.mode = "ok"; raise ValueError("Taste kaputt")
s = Screen(p, run=None, admin=lambda: False, tools={2: bad, 3: key})
sys.exit(asyncio.run(s.run()))
''', encoding="utf-8")
        t = Terminal(self, [sys.executable, str(script)], self.home.env(), self.home.root)
        t.until("Zeile")
        t.press(F2)
        t.until("Zeichnen kaputt", 10)
        t.press("\x1bOR")
        t.until("Taste kaputt", 10)
        t.until("Zeile", 10)
        t.press(ENTER)
        t.until("SystemExit: 3", 10)
        self.assertNotIn("Press ENTER to continue", t.raw)
        t.press(ESC)
        self.assertEqual(0, t.exit())


@NO_PTY
class LogTest(CLICase):
    PROFILE = "developer"

    def test_what_loads_beside_the_menu_stays_in_its_area(self):
        """`tb -l`: threads print and draw progress bars while the menu is open."""
        t = self.open("-l")
        t.until("── Log (", 60)
        t.settle(1.5, 20)
        rows = t.text().split("\n")
        strip = next(n for n, r in enumerate(rows) if r.startswith("── Log ("))
        for r in rows[:strip]:
            self.assertNotRegex(r, r"working on|Saving State|Building State|Scanning")
        self.assertRegex(rows[strip + 1], r"^\d\d:\d\d:\d\d ")
        self.assertTrue(any(r.startswith("Enter starten") for r in rows[strip + 2:strip + 5]))
        t.press("probe.add")                            # typing goes on undisturbed
        t.until(marked("Probe.add"), 20)
        t.press(F9)
        t.until("Log dieser Sitzung", 10)
        t.until("working on", 10)
        t.press(ESC)
        t.until("Probe.add", 10)
        t.press(CTRL_L)
        t.gone("── Log (", 10)
        self.assertFalse(t.ended())


class OutputTest(CLICase):
    """output.py without the screen: real file descriptors in a process of its own."""

    def test_entries(self):
        got = self.home.python("""
import logging, subprocess, sys, time
from toolboxv2 import tb_logger
from toolboxv2.tb_core.localCLI.output import Output
tb_logger.start()
old = sys.stdout.isatty()
with Output() as o:
    for n in range(3): print(f"\\r{n}/3", end="")
    print("\\r\\x1b[31mfertig\\x1b[0m")
    print("Fehlerkanal", file=sys.stderr)
    try: 1 / 0
    except ZeroDivisionError as e: tb_logger.get_logger().error("Kaputt", exc_info=e)
    print("danach")
    if sys.platform != "win32": subprocess.run(["sh", "-c", "echo Kind"])
    end = time.time() + 5
    while time.time() < end and len(o.entries) < 5: time.sleep(.05)
    with o.paused(): print("IM TERMINAL")
    time.sleep(.2)
    rows = [(e.level, e.style, e.text, len(e.more)) for e in o.entries]
out(rows)""")
        texts = [r[2] for r in got]
        self.assertEqual(["fertig", "Fehlerkanal", "Kaputt", "danach"], texts[:4])
        self.assertEqual(["ERROR", "error"], got[2][:2])
        self.assertGreater(got[2][3], 2)                # the traceback belongs to its message
        self.assertNotIn("IM TERMINAL", texts)
        if sys.platform != "win32":
            self.assertEqual("Kind", texts[4])

    def test_it_stays_small(self):
        o = Output()
        for n in range(2000):
            o.add(f"Zeile {n}\n")
        self.assertEqual((500, "Zeile 1999"), (len(o.entries), o.entries[-1].text))
        o.clear()
        self.assertEqual(0, len(o.entries))


@NO_PTY
class ClearTest(CLICase):

    def test_clear_empties_the_page_and_keeps_the_jobs(self):
        t = self.open()
        self.search(t, "hello_home", "hello_home")
        t.press(ENTER)
        self.finished()
        t.until("Aufträge\n", 10)
        t.press(ESC)
        t.settle()
        for word in ("clear", "cls"):
            self.search(t, word, "clear")               # not `CloudM.clear_db`, which `clear` finds as well
            self.assertIn("CLI", t.line("❯"))
            t.press(ENTER)
            t.gone(f"> {word}", 10)
            text = t.settle(1.5)                        # longer than the page takes to read itself again
            self.assertIn("Enter starten", text)
            self.assertNotIn("Aufträge\n", text)
        self.assertEqual(1, len(self.jobs()))
        t.press("\x1bOR")
        t.until("hello_home", 10)


@NO_PTY
class ColourTest(CLICase):

    def test_colours_and_no_color(self):
        for env, coloured in (({}, True), ({"NO_COLOR": "1"}, False)):
            with self.subTest(env):
                t = self.open(TERM="xterm-256color", **env)
                self.search(t, "probe.add", "Probe.add")
                self.assertEqual(coloured, bool(COLOUR.search(t.raw)))
                t.kill()
                for argv in (("help",), ("status",), ("gibtsnicht",)):
                    t = self.open(*argv, ready=None, TERM="xterm-256color", **env)
                    t.exit(40)
                    self.assertEqual(coloured, bool(COLOUR.search(t.raw)), argv)

    def test_plain_in_a_pipe(self):
        for argv in (("help",), ("status",), ("gibtsnicht",)):
            p = self.home.tb(*argv)
            self.assertTrue(p.stdout + p.stderr)
            self.assertNotIn("\x1b", p.stdout + p.stderr)


@NO_PTY
class ServiceFaultTest(CLICase):

    def service(self, name, body):
        self.home.flow(name, f'import asyncio\nNAME = "{name}"\n\n\nasync def run(app, args_sto=None, **kwargs):\n{body}')
        self.home.python(f"""
from toolboxv2.utils.clis.service_manager import ServiceManager
ServiceManager().configure_service("a{name}", args=["-m", "{name}"], custom=True, description="tb -m {name}")
out(1)""")

    def start(self, t, name):
        t.press(F2)
        t.until("Autostart", 15)
        t.press(f"/{name}")
        t.until(marked(name), 10)
        t.press(ENTER)
        t.settle()
        if "läuft" not in t.line(name):
            t.press(ENTER)
        t.until(lambda s: any(name in r and "läuft" in r for r in s.split("\n")), 20)

    def test_a_service_that_dies_is_in_f4_even_when_f2_is_closed(self):
        self.service("ofen", '    await asyncio.sleep(3)\n    print("Ofen fehlt", flush=True)\n    raise SystemExit(4)\n')
        t = self.open()
        self.start(t, "aofen")
        t.press(F4)
        t.until("Dienst aofen hat sich beendet: Ofen fehlt", 40)

    def test_a_wanted_end_is_no_fault(self):
        self.service("wache", "    await asyncio.sleep(300)\n")
        t = self.open()
        self.start(t, "awache")
        self.home.python("from toolboxv2.utils.clis.service_manager import ServiceManager\n"
                         "out(ServiceManager().stop_service('awache'))")      # by another process
        time.sleep(3)
        t.press(F4)
        t.until("Fehler", 10)
        t.settle(1)
        self.assertNotIn("awache", t.text())


if __name__ == "__main__":
    unittest.main()
