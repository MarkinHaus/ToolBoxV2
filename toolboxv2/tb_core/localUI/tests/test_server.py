"""Der laufende Server, von aussen ueber HTTP bedient (specs §5, §6, §7, §12)."""
import json
import time
import unittest

from ._helpers import SUM_FLOW, UI, Home, UICase, alive, ref, v, wait_for


class RunTest(UICase):

    def test_function_with_form_text(self):
        """Formular schickt Text; int-Parameter kommt als Zahl an, Vorgabe greift."""
        r = self.ui.run("function", "Probe.add", a="40")
        self.assertEqual(("ok", {"type": "json", "value": 42}), (r["status"], r["output"]), r)
        self.assertEqual("button", r["trigger"])
        self.assertGreaterEqual(r["seconds"], 0)

    def test_flow_from_home(self):
        r = self.ui.run("flow", "hello_home", who="Test")
        self.assertEqual(("ok", "hallo Test"), (r["status"], r["output"]["value"]), r)

    def test_errors_are_shown(self):
        """Ausnahme und Result-Fehler: beide sind fuer den Nutzer ein Fehler mit Text."""
        for name, text in (("Probe.boom", "absichtlich kaputt"), ("Probe.refuse", "abgelehnt")):
            with self.subTest(name):
                r = self.ui.run("function", name)
                self.assertEqual("error", r["status"], r)
                self.assertIn(text, r["error"])

    def test_html_is_marked_as_html(self):
        r = self.ui.run("function", "Probe.page")
        self.assertEqual("html", r["output"]["type"], r)
        self.assertIn("<p id='n'>0</p>", r["output"]["value"])

    def test_what_cannot_run_is_refused(self):
        self.refused(404, "POST", "run", {"kind": "function", "name": "Probe.nix", "args": {}})
        self.assertEqual("x", self.ui.run("function", "Probe.needs_request")["output"]["value"])
        self.refused(400, "POST", "run", {"kind": "flow", "name": "asks_terminal", "args": {}})
        self.refused(400, "POST", "run", {"kind": "function", "name": "Probe.add", "args": {}})
        self.refused(400, "POST", "run", {"kind": "function", "name": "Probe.add", "args": {"a": 1, "zz": 1}})
        self.refused(404, "POST", "run", {"kind": "os", "name": "system", "args": {}})

    def test_secrets_never_reach_history_or_disk(self):
        r = self.ui.run("function", "Probe.login", user="u", password="geheim-4711")
        self.assertEqual("hallo u", r["output"]["value"], r)
        self.assertEqual("u", r["args"]["user"])
        self.assertNotIn("geheim-4711", json.dumps(self.ui.get("runs")))
        for p in self.home.root.rglob("*"):
            if p.is_file() and not p.is_symlink():
                self.assertNotIn(b"geheim-4711", p.read_bytes(), p)

    def test_events_stream_output_and_result(self):
        import http.client
        c = http.client.HTTPConnection("127.0.0.1", self.ui.port, timeout=60)
        self.addCleanup(c.close)
        c.request("GET", "/api/local/events", headers={"Host": f"127.0.0.1:{self.ui.port}"})
        res = c.getresponse()
        self.assertIn("text/event-stream", res.getheader("Content-Type"))
        rid = self.ui.post("run", kind="function", name="Probe.talk", args={})["run_id"]
        seen, end = [], time.monotonic() + 60
        while time.monotonic() < end and "result" not in [e["type"] for e in seen]:
            line = res.readline().decode()
            if line.startswith("data: {"):
                e = json.loads(line[6:])
                if e.get("run_id") == rid:
                    seen.append(e)
        self.assertIn("zwischenstand-4711", json.dumps([e for e in seen if e["type"] == "output"]))
        self.assertEqual("result", seen[-1]["type"])

    def test_stop_ends_a_hanging_run(self):
        """time.sleep laesst sich nicht abbrechen: Runner wird neu gestartet, danach geht alles weiter."""
        spur = self.home.root / "spur_stop"
        rid = self.ui.post("run", kind="function", name="Probe.slow", args={"path": str(spur), "seconds": 12})["run_id"]
        wait_for(lambda: self.ui.run_of(rid), 30, "Lauf sichtbar")
        t = time.monotonic()
        self.ui.post("stop", run_id=rid)
        self.assertEqual("stopped", self.ui.wait(rid, 15)["status"])
        self.assertLess(time.monotonic() - t, 10)
        self.assertEqual("ok", self.ui.run("function", "Probe.add", a=1)["status"])
        time.sleep(max(0, 13 - (time.monotonic() - t)))
        self.assertFalse(spur.exists(), "Funktion lief nach dem Stopp weiter")

    def test_time_limit(self):
        spur = self.home.root / "spur_limit"
        rid = self.ui.post("run", kind="function", name="Probe.slow", args={"path": str(spur)}, timeout=2)["run_id"]
        r = self.ui.wait(rid, 40)
        self.assertEqual("error", r["status"])
        self.assertIn("2 s", r["error"])

    def test_crash_does_not_take_the_ui_down(self):
        r = self.ui.run("function", "Probe.crash")
        self.assertEqual("error", r["status"], r)
        self.assertTrue(r["error"])
        self.assertIsNone(self.ui.proc.poll())
        self.assertEqual("ok", self.ui.run("function", "Probe.add", a=1)["status"])


class CollectTest(UICase):

    def test_catalog_shows_package_and_home(self):
        self.assertEqual("package", self.ui.item("mod", "CloudM")["source"])
        self.assertEqual("home", self.ui.item("function", "Probe.add")["source"])
        self.assertIn("Zeile", self.ui.item("mod", "Broken")["reason"])
        self.assertTrue(any("Broken.py" in e["path"] for e in self.ui.get("catalog")["errors"]))

    def test_new_file_appears_without_restart(self):
        self.home.flow("spaeter", 'NAME = "spaeter"\nasync def run(app, args, **k): return 1\n')
        wait_for(lambda: self.ui.item("flow", "spaeter"), 10, "neuer Flow im Katalog")

    def test_state_is_merged_and_checked(self):
        s = self.ui.get("state")
        self.assertEqual("simple", s["view"])
        self.ui.post("state", collection=[{"kind": "function", "name": "Probe.add"}])
        self.ui.post("state", view="pro")
        s = self.ui.get("state")
        self.assertEqual(("pro", [{"kind": "function", "name": "Probe.add"}]), (s["view"], s["collection"]))
        self.refused(400, "POST", "state", {"view": "admin"})
        self.refused(400, "POST", "state", {"collection": "x"})
        self.refused(400, "POST", "state", {"unbekannt": 1})
        self.assertEqual("pro", self.ui.get("state")["view"])

    def test_dismissed_tip_stays_away(self):
        self.ui.post("state", collection=[])
        tip = self.ui.get("state")["tip"]
        self.ui.post("state", dismiss_tip=tip["id"])
        self.assertNotEqual(tip["id"], (self.ui.get("state")["tip"] or {}).get("id"))


class CreateTest(UICase):

    def test_mod_from_template_is_usable_at_once(self):
        """E7: anlegen, sehen, starten."""
        path = self.ui.post("mod", name="mein_mod", template="basic", description="Meins")["path"]
        self.assertTrue(path.startswith(str(self.home.path / "mods")), path)
        r = self.ui.run("function", "mein_mod.example_function", param="x")
        self.assertEqual("ok", r["status"], r)
        self.assertEqual("x", r["output"]["value"]["processed"])

    def test_bad_names_and_no_overwrite(self):
        for name in ("../boese", "a/b", "a.b", "1a", "class", "", "x" * 65, "ä b", "a\n", None):
            with self.subTest(name=name):
                self.refused(400, "POST", "mod", {"name": name, "template": "basic"})
                self.refused(400, "POST", "flow", {"name": name, "code": True})
                self.refused(400, "POST", "flow/save", {"name": name, "blocks": []})
        self.refused(400, "POST", "mod", {"name": "gut", "template": "gibt_es_nicht"})
        before = (self.home.path / "mods" / "Probe.py").read_text()
        self.refused(409, "POST", "mod", {"name": "Probe", "template": "basic"})
        self.refused(409, "POST", "mod", {"name": "CloudM", "template": "basic"})
        self.refused(409, "POST", "flow", {"name": "hello_home", "code": True})
        self.assertEqual(before, (self.home.path / "mods" / "Probe.py").read_text())

    def test_blocks_save_run_change_undo_delete(self):
        """E8, E9: der gespeicherte Ablauf laeuft in der UI und mit `tb -m`."""
        self.ui.post("flow/save", name="summe", title="Summe bilden", blocks=SUM_FLOW)
        self.assertEqual({"name": "summe", "title": "Summe bilden", "blocks": SUM_FLOW, "by_isaa": False},
                         self.ui.get("flow?name=summe"))
        self.assertEqual({"type": "text", "value": "Summe: 15"}, self.ui.run("flow", "summe", zahl="5")["output"])
        with self.subTest("tb -m"):
            self.home.flow("ruft", 'NAME = "ruft"\nasync def run(app, args, **k):\n'
                                   '    print("ERGEBNIS", await app.run_flows("summe", zahl=5))\n')
            p = self.home.tb("-m", "ruft")
            self.assertIn("Summe: 15", p.stdout, p.stderr[-1500:])
        with self.subTest("aendern und zurueck"):
            neu = [{"id": "o", "type": "output", "format": "text", "content": v("neu")}]
            self.ui.post("flow/save", name="summe", title="Summe bilden", blocks=neu)
            self.assertEqual("neu", self.ui.run("flow", "summe")["output"]["value"])
            self.ui.post("flow/undo", name="summe")
            self.assertEqual("Summe: 15", self.ui.run("flow", "summe", zahl=5)["output"]["value"])
        with self.subTest("loeschen"):
            self.ui.post("flow/delete", name="summe")
            self.assertIsNone(self.ui.item("flow", "summe"))
            self.assertFalse((self.home.path / "flows" / "summe.py").exists())
            self.refused(404, "POST", "flow/delete", {"name": "summe"})

    def test_failing_block_is_named(self):
        self.ui.post("flow/save", name="kaputt", title="", blocks=[
            {"id": "b7", "type": "function", "target": "Probe.boom", "args": {}}])
        r = self.ui.run("flow", "kaputt")
        self.assertEqual(("error", "b7"), (r["status"], r["block"]), r)

    def test_invalid_blocks_are_not_saved(self):
        self.refused(400, "POST", "flow/save", {"name": "falsch", "title": "", "blocks": [
            {"id": "f", "type": "function", "target": "Probe.nix", "args": {}}]})
        self.assertFalse((self.home.path / "flows" / "falsch.py").exists())

    def test_foreign_flows_are_never_touched(self):
        """Handgeschriebene Flows: weder ueberschreiben noch loeschen."""
        f = self.home.path / "flows" / "hello_home.py"
        before = f.read_bytes()
        blocks = [{"id": "o", "type": "output", "format": "text", "content": v("x")}]
        self.refused(403, "POST", "flow/save", {"name": "hello_home", "title": "", "blocks": blocks})
        self.refused(403, "POST", "flow/delete", {"name": "hello_home"})
        self.assertEqual(before, f.read_bytes())

    def test_edit_source(self):
        """E18: eigener Code in Mod oder Flow; Syntaxfehler wird gemeldet und nicht gespeichert."""
        self.ui.post("flow", name="mein_code", code=True)
        text = 'NAME = "mein_code"\n\n\nasync def run(app, args=None, **kwargs):\n    return "eigener code"\n'
        self.ui.post("source", kind="flow", name="mein_code", text=text)
        self.assertEqual("eigener code", self.ui.run("flow", "mein_code")["output"]["value"])
        err = self.refused(400, "POST", "source", {"kind": "flow", "name": "mein_code", "text": "def x(:\n"})
        self.assertIn("Zeile 1", err)
        self.assertEqual(text, self.ui.get("source?kind=flow&name=mein_code")["text"])

    def test_changed_mod_code_is_used_next_time(self):
        self.ui.post("mod", name="wechselt", template="basic")
        code = ('from toolboxv2 import get_app\nName = "wechselt"\nversion = "1"\n'
                'export = get_app("w.Export").tb\n\n\n@export(mod_name=Name, version=version)\n'
                'def wert() -> int:\n    """Wert."""\n    return %d\n')
        for n in (1, 2):
            self.ui.post("source", kind="mod", name="wechselt", text=code % n)
            self.assertEqual(n, self.ui.run("function", "wechselt.wert")["output"]["value"])

    def test_package_source_is_read_only(self):
        self.assertIn("Name", self.ui.get("source?kind=mod&name=CloudM")["text"])
        self.refused(403, "POST", "source", {"kind": "mod", "name": "CloudM", "text": "x = 1\n"})
        self.refused(404, "GET", "source?kind=mod&name=..%2F..%2F..%2Fetc%2Fpasswd")


class TriggerTest(UICase):

    def runs(self, name, trigger):
        return [r for r in self.ui.get("runs")["runs"] if (r["name"], r["trigger"]) == (name, trigger)]

    def test_after_other_flow(self):
        blocks = [{"id": "o", "type": "output", "format": "text", "content": v("danach")}]
        for n in ("danach_ok", "danach_fehler"):
            self.ui.post("flow/save", name=n, title="", blocks=blocks)
        self.ui.post("flow/save", name="wirft", title="", blocks=[
            {"id": "k", "type": "function", "target": "Probe.boom", "args": {}}])
        self.ui.post("trigger", action="set", flow="danach_ok", type="after", after="hello_home", on="ok")
        self.ui.post("trigger", action="set", flow="danach_fehler", type="after", after="wirft", on="error")
        self.ui.run("flow", "hello_home")
        wait_for(lambda: self.runs("danach_ok", "after"), 30, "Folgelauf nach Erfolg")
        self.assertEqual([], self.runs("danach_fehler", "after"))
        self.ui.run("flow", "wirft")
        wait_for(lambda: self.runs("danach_fehler", "after"), 30, "Folgelauf nach Fehler")

    def test_pause_resume_delete_and_bad(self):
        self.refused(400, "POST", "trigger", {"action": "set", "flow": "hello_home", "type": "daily", "time": "99:00"})
        self.refused(404, "POST", "trigger", {"action": "set", "flow": "nix", "type": "every", "minutes": 5})
        tid = self.ui.post("trigger", action="set", flow="hello_home", type="daily", time="03:00", days=[])["id"]

        def mine():
            return next((t for t in self.ui.get("triggers")["triggers"] if t["id"] == tid), None)
        self.assertTrue(mine()["next"].endswith("03:00:00"), mine())
        self.ui.post("trigger", action="pause", id=tid)
        self.assertIsNone(mine()["next"])
        self.ui.post("trigger", action="resume", id=tid)
        self.assertTrue(mine()["next"])
        self.ui.post("trigger", action="delete", id=tid)
        self.assertIsNone(mine())
        self.refused(404, "POST", "trigger", {"action": "delete", "id": tid})


class ScheduleTest(UICase):

    def test_schedule_really_fires(self):
        """Echte Uhr: jede Minute, nach hoechstens 75 s gelaufen."""
        self.ui.post("trigger", action="set", flow="hello_home", type="every", minutes=1)
        r = wait_for(lambda: [r for r in self.ui.get("runs")["runs"] if r["trigger"] == "schedule"
                              and r["status"] == "ok"], 75, "Zeitplan loest aus")
        self.assertEqual("hello_home", r[0]["name"])


class SecurityTest(UICase):

    def test_foreign_host_and_origin(self):
        """§6: DNS-Rebinding (fremder Host) und fremde Webseite (Origin) kommen nicht durch."""
        for path in ("catalog", "state", "runs", "events"):
            with self.subTest(path):
                self.assertIn(self.ui.raw("GET", "/api/local/" + path, headers={"Host": "evil.example"})[0], (401, 403))
        self.assertIn(self.ui.raw("GET", "/", headers={"Host": "evil.example"})[0], (401, 403))
        run = {"kind": "function", "name": "Other.hit", "args": {}}
        for h in ({"Origin": "http://evil.example"}, {"Origin": "null"}, {"Sec-Fetch-Site": "cross-site"},
                  {"Host": "evil.example"}):
            with self.subTest(h=h):
                self.assertIn(self.ui.raw("POST", "/api/local/run", run, h)[0], (401, 403))
        time.sleep(1)
        self.assertFalse((self.home.path / "hit").exists())

    def test_form_post_without_json_is_refused(self):
        self.assertIn(self.ui.raw("POST", "/api/local/run", {"kind": "function", "name": "Other.hit", "args": {}},
                                  {"Content-Type": "text/plain"})[0], (400, 403, 415))

    def test_writing_needs_post(self):
        for path in ("run?kind=function&name=Other.hit", "mod?name=x", "flow/delete?name=x"):
            with self.subTest(path):
                self.assertIn(self.ui.raw("GET", "/api/local/" + path)[0], (404, 405))
        self.assertFalse((self.home.path / "hit").exists())

    def test_static_stays_in_its_folder(self):
        for path in ("/static/../app.py", "/static/%2e%2e/app.py", "/static/..%2f..%2f..%2f__init__.py"):
            with self.subTest(path):
                status, _, body = self.ui.raw("GET", path)
                self.assertFalse(status == 200 and b"import" in body, body[:200])


class RestartTest(unittest.TestCase):

    def test_everything_survives_restart_and_nothing_keeps_running(self):
        home = Home()
        self.addCleanup(home.close)
        ui = UI(home)
        self.addCleanup(ui.stop)
        ui.ready()
        coll = [{"kind": "flow", "name": "hello_home"}]
        ui.post("state", collection=coll, view="pro", settings={"isaa": False})
        ui.post("trigger", action="set", flow="hello_home", type="daily", time="03:00")
        ui.run("flow", "hello_home")
        kids = ui.children()
        self.assertTrue(kids, "Runner ist ein eigener Prozess (E16)")
        ui.stop()
        wait_for(lambda: not any(alive(p) for p in kids), 10, "Runner beendet")
        again = UI(home)
        self.addCleanup(again.stop)
        again.ready()
        s = again.get("state")
        self.assertEqual((coll, "pro", False), (s["collection"], s["view"], s["settings"]["isaa"]))
        self.assertEqual(1, len(again.get("triggers")["triggers"]))
        self.assertEqual("hello_home", again.get("runs")["runs"][0]["name"])

    def test_runner_dies_with_a_killed_server(self):
        home = Home()
        self.addCleanup(home.close)
        ui = UI(home)
        self.addCleanup(ui.stop)
        ui.ready()
        ui.run("function", "Probe.add", a=1)
        kids = ui.children()
        ui.proc.kill()
        ui.proc.wait(5)
        wait_for(lambda: not any(alive(p) for p in kids), 15, "Runner beendet sich ohne Server")


if __name__ == "__main__":
    unittest.main()
