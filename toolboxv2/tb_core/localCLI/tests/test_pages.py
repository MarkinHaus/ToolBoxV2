"""F2, F5, F8 and the native pages in a real terminal (specs.md §2, §4, §8; cliAdapter D7, D10; A9, A13)."""
import time
import unittest

from toolboxv2.tb_core.localUI.tests._helpers import wait_for

from ._terminal import ENTER, ESC, F2, F5, F8, NO_PTY, CLICase, marked, package_copy


@NO_PTY
class ServicesTest(CLICase):

    def config(self):
        return self.home.python("""
from toolboxv2.utils.clis.service_manager import ServiceManager
m = ServiceManager()
out({"auto": m.get_auto_start_services(), "all": (m.load_config() or {}).get("services", {}),
     "running": [n for n, s in m.get_all_status().items() if s["running"]]})""")

    def services(self):
        t = self.open()
        t.press(F2)
        t.until("Autostart", 15)
        return t

    def test_autostart_of_the_manifest_is_offered_not_done(self):
        """B11, B12: named and taken over with `m`; `db` is no service, and nothing starts by itself."""
        t = self.services()
        t.until("Manifest", 10)
        self.assertEqual([], self.config()["auto"])
        t.press("m")
        t.gone("Manifest nennt", 10)
        got = self.config()
        self.assertEqual(["daemon", "workers"], sorted(got["auto"]))
        self.assertEqual([], got["running"])

    def test_no_offer_when_both_agree(self):
        self.home.python("""
from toolboxv2.utils.clis.service_manager import ServiceManager
for n in ("daemon", "workers"):
    ServiceManager().configure_service(n, auto_start=True)
out(1)""")
        t = self.services()
        t.settle()
        self.assertNotIn("Manifest nennt", t.text())

    def test_db_is_no_service(self):
        names = self.home.python("from toolboxv2.utils.clis.service_manager import ServiceManager\n"
                                 "out(list(ServiceManager().get_all_status()))")
        self.assertNotIn("db", names)
        self.assertIn("workers", names)
        from toolboxv2.tb_manifest.schema import PROFILE_DEFAULTS
        self.assertEqual(["daemon", "workers"], PROFILE_DEFAULTS["server"]["autostart.services"])

    def test_autostart_on_and_off(self):
        t = self.services()
        name = t.line("❯").split()[1]
        t.press("a")
        wait_for(lambda: self.config()["auto"] == [name], 15, "autostart on")
        t.press("a")
        wait_for(lambda: self.config()["auto"] == [], 15, "autostart off")

    def test_own_service_start_and_stop(self):
        """`n`: name, command, autostart; then Enter starts and stops it."""
        self.home.flow("wache", 'import asyncio\n"""Wacht."""\nNAME = "wache"\n\n\n'
                                "async def run(app, args_sto=None, **kwargs):\n    await asyncio.sleep(300)\n")
        t = self.services()
        t.press("n")
        t.until("Name", 10)
        t.press("nachtwache\t")
        t.settle()
        t.press("-m wache" + ENTER)
        t.until("nachtwache", 15)
        cfg = self.config()["all"]["nachtwache"]
        self.assertEqual((["-m", "wache"], True), (cfg["args"], cfg["custom"]))
        self.assertFalse(cfg.get("auto_start"))
        t.press("/nachtwache")
        t.until(marked("nachtwache"), 10)
        t.press(ENTER)
        t.settle()
        if "läuft" not in t.line("nachtwache"):
            t.press(ENTER)
        t.until(lambda s: any("nachtwache" in r and "läuft" in r for r in s.split("\n")), 20)
        t.press(ENTER)
        t.until(lambda s: any("nachtwache" in r and "steht" in r for r in s.split("\n")), 20)

    def test_failed_start_says_why(self):
        """A13, B8, B13: also when the program lives longer than half a second."""
        self.home.flow("stirbt", 'import asyncio\nNAME = "stirbt"\n\n\n'
                                 "async def run(app, args_sto=None, **kwargs):\n    await asyncio.sleep(1)\n"
                                 '    print("Ofen fehlt", flush=True)\n    raise SystemExit(4)\n')
        self.home.python("""
from toolboxv2.utils.clis.service_manager import ServiceManager
ServiceManager().configure_service("aofen", args=["-m", "stirbt"], custom=True, description="tb -m stirbt")
out(1)""")
        t = self.services()
        t.press("/aofen")
        t.until(marked("aofen"), 10)
        t.press(ENTER)
        t.settle()
        if "Ofen fehlt" not in t.text() and "läuft" not in t.line("aofen"):
            t.press(ENTER)
        t.until("Ofen fehlt", 30)


class StartResultTest(CLICase):

    def test_reason_and_no_debug_output(self):
        """B8, B9 without the screen."""
        p = self.home.python("""
import contextlib, io
from toolboxv2.utils.clis.service_manager import ServiceManager
m, text = ServiceManager(), io.StringIO()
m.configure_service("kaputt", args=["logs", "tail", "gibtsnicht"], custom=True)
with contextlib.redirect_stdout(text):
    r = m.start_service("kaputt", args=["logs", "tail", "gibtsnicht"])
    import time
    for _ in range(40):
        if r.error and "gibtsnicht" in r.error or not m.is_service_running("kaputt")[0]:
            break
        time.sleep(0.25)
    r = r if r.error else m.start_service("kaputt", args=["logs", "tail", "gibtsnicht"])
out({"printed": text.getvalue(), "error": r.error, "last": m.last_output("kaputt")})""")
        self.assertEqual("", p["printed"])
        self.assertIn("gibtsnicht", p["last"])


@NO_PTY
class DevicesPageTest(CLICase):

    def devices(self):
        return self.home.python("from toolboxv2.tb_core.localCLI import devices\nout(devices.all())")

    def test_new_change_delete(self):
        """§4: `n`, `e`, `d`."""
        t = self.open()
        t.press(F5)
        t.until("Geräte", 10)
        t.settle()
        t.press("n")
        t.until("Name", 10)
        t.press("web1\t")
        t.settle()
        t.press("tb@127.0.0.9" + ENTER)
        t.until(marked("web1"), 15)
        self.assertEqual([{"name": "web1", "target": "tb@127.0.0.9", "port": 22, "tb": "tb"}], self.devices())
        t.settle()
        t.press("e")
        t.until("Name", 10)
        t.settle()
        self.assertIn("tb@127.0.0.9", t.text())
        t.press("\x7f" * 4 + "shop" + ENTER)
        t.until(marked("shop"), 15)
        self.assertEqual(["shop"], [d["name"] for d in self.devices()])
        t.settle()
        t.press("d")
        t.settle()
        if self.devices():                              # a question before deleting is allowed
            t.press(ENTER)
        t.gone("shop", 10)
        self.assertEqual([], self.devices())

    def test_bad_entry_is_refused_with_a_reason(self):
        """A9 through the form."""
        t = self.open()
        t.press(F5)
        t.settle()
        t.press("n")
        t.until("Name", 10)
        t.press("web1\t")
        t.settle()
        t.press("-oProxyCommand=x" + ENTER)
        t.until("-", 5)
        t.settle()
        self.assertEqual([], self.devices())
        self.assertIn("-oProxyCommand=x", t.text())     # the input is still there to be corrected


@NO_PTY
class ToolPagesTest(CLICase):

    def test_list_of_tools_with_their_level(self):
        t = self.open()
        t.press(F8)
        t.until("nativ", 15)
        t.settle()                                      # the list may still be drawn
        for name in ("manifest", "data", "logs"):
            self.assertIn("nativ", t.line(name))

    def test_change_a_value_of_the_manifest(self):
        t = self.open("manifest", ready="app")
        t.press("/app")
        t.until(marked("app"), 10)
        t.press(ENTER)
        t.settle()
        if "debug" not in t.text():
            t.press(ENTER)
        t.until("debug", 10)
        t.press("/debug")
        t.until(marked("debug"), 10)
        t.press(ENTER)
        t.settle()
        t.press("e")
        t.until("debug", 10)
        t.settle()
        t.press("\x7f" * 8 + "true" + ENTER)
        wait_for(lambda: "debug: true" in (self.home.path / "tb-manifest.yaml").read_text(), 15, "value is written")
        t.press(ESC)
        t.settle()
        t.until("app", 5)

    def test_data_down_to_the_value(self):
        self.home.python("""
from toolboxv2.tb_data import open_store
from toolboxv2.tb_data.cli import default_app_id
open_store(default_app_id()).namespace("aaa").set_json("apfel", {"sorte": "Boskop"})
out(1)""")
        t = self.open("data", ready="aaa")
        t.until(marked("aaa"), 10)
        t.press(ENTER)
        t.until("apfel", 10)
        t.press(ENTER)
        t.until("Boskop", 10)
        t.press(ESC)
        t.gone("Boskop")
        t.until("apfel", 5)

    def test_log_of_another_process_appears_by_itself(self):
        """D7: within two seconds."""
        t = self.open("logs", ready="Meldung")
        import json

        from toolboxv2.tb_core.cliAdapter.tests.test_logs_tool import entry
        folder = self.home.path / "logs"
        folder.mkdir(exist_ok=True)
        import datetime as dt
        now = dt.datetime.now(dt.timezone.utc)
        e = {**entry("Ofen kalt", "ERROR", "error"), "_timestamp": int(now.timestamp() * 1e6)}
        with open(folder / f"error-{now:%Y-%m-%d}.jsonl", "a") as f:
            f.write(json.dumps(e) + "\n")
        start = time.monotonic()
        t.until("Ofen kalt", 10)
        self.assertLess(time.monotonic() - start, 2.5)

    def test_letters_are_keys_and_slash_searches(self):
        t = self.open("logs", ready="Meldung")
        t.press("3")
        t.settle()
        self.assertNotIn("> 3", t.text())
        t.press("/ofen")
        t.until("ofen", 5)

    def test_end_of_a_page_opened_by_name(self):
        """`tb data` opens the page; Esc goes to the start screen and ends there like always."""
        t = self.open("data", ready="Namespace")
        t.press(ESC)
        t.until("F8")
        t.settle()
        t.press(ESC)
        self.assertEqual(0, t.exit())


SLOW_TOOL = '''
import time
from toolboxv2.tb_core.cliAdapter import Page, Row, Tool


class T(Tool):
    title, group = "Schnecke", "Weitere"

    def page(self, path, query, limit):
        if path == ("kaputt",):
            raise RuntimeError("Haus verloren")
        if not path:
            return Page("Schnecke", ("Name",), (Row("kaputt", ("kaputt",), opens=True), Row("weit", ("weit",), opens=True)))
        time.sleep(5)
        return Page("Ziel", text="angekommen")


TOOL = T()
'''


@NO_PTY
class SlowPageTest(CLICase):

    def setUp(self):
        super().setUp()
        copy = package_copy(self)
        (copy / "toolboxv2/tb_core/cliAdapter/tools/schnecke.py").write_text(SLOW_TOOL, encoding="utf-8")
        self.home.extra["PYTHONPATH"] = str(copy)

    def test_slow_page_does_not_block(self):
        """D10: "lädt" is shown, Esc works at once, and the late answer does not come back over the new page."""
        t = self.open("schnecke", ready="weit")
        t.press("\x1b[B")
        t.until(marked("weit"), 5)
        t.press(ENTER)
        t.until("lädt", 2)
        start = time.monotonic()
        t.press(ESC)
        t.until(marked("weit"), 3)
        self.assertLess(time.monotonic() - start, 1)
        t.settle(6, 7)
        self.assertNotIn("angekommen", t.text())

    def test_crash_of_a_page_leaves_the_menu_open(self):
        t = self.open("schnecke", ready="kaputt")
        t.press(ENTER)
        t.until("Haus verloren", 10)
        t.press(ESC)
        t.until("weit", 5)
        errors = "from toolboxv2.tb_core.localUI import hub\nout([e['detail'] for e in hub.errors()])"
        wait_for(lambda: any("Haus verloren" in x for x in self.home.python(errors)), 15, "crash is in the log")


if __name__ == "__main__":
    unittest.main()
