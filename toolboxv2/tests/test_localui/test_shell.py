"""Control shell: argument lists, vault, focus card, HTTP guards and the pages in a real browser."""
import http.cookiejar
import json
import os
import shutil
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

from toolboxv2.tb_core.localUI import commands as c
from toolboxv2.tb_core.localUI import vault
from toolboxv2.tb_core.localUI.problem import Problem
from toolboxv2.tb_core.localUI.tests._helpers import UICase, alive, wait_for
from toolboxv2.tests.test_localui.test_ui_more import Browser

NOTES = {"10_Roadmap/Roadmap.md": "# North Star\n- [ ] Zweites\n- [ ] Erstes P1\n- [x] Fertig P1\n",
         "30 Projekte/Haus.md": "- [ ] Ablage #quick\n- [ ] Blocker: Heizung\n"}


def fill(root):
    for name, text in NOTES.items():
        p = Path(root) / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")


class ArgumentTest(unittest.TestCase):
    """Real definitions of the installed CLI; nothing is started."""

    @classmethod
    def setUpClass(cls):
        cls.entries = c.entries()
        cls.by = {e["id"]: e for e in cls.entries}
        cls.names = {e["name"] for e in cls.entries} - {""}

    def build(self, name, values=None, extra=""):
        return c.build(self.by[name], values, extra, self.names)

    def test_every_command_of_the_cli_is_there(self):
        import toolboxv2.__main__ as cli
        self.assertEqual(set(cli.runner_setup()) - {"!"}, self.names - {"data"})
        self.assertIn("data", self.names)
        self.assertEqual("isaa", self.by["mcp"]["feature"])
        self.assertEqual("web", self.by["workers"]["feature"])
        self.assertIn(self.by["manifest enable"]["group"], c.GROUPS)

    def test_help_and_types_come_from_argparse(self):
        port = next(f for f in self.by["local-ui"]["fields"] if "--port" in f["flags"])
        self.assertEqual(("int", False), (port["kind"], port["required"]))
        worker = next(f for f in self.by["workers"]["fields"] if f["dest"] == "command")
        self.assertIn("status", worker["choices"])

    def test_a_value_stays_one_argument(self):
        nasty = "web; rm -rf / $(id) `id` && x | y > z"
        self.assertEqual(["manifest", "enable", nasty], self.build("manifest enable", {"1.feature": nasty})[0])
        argv = self.build("local-ui", {"0.port": "80"})[0]
        self.assertEqual(["local-ui", "--port=80"], argv)

    def test_a_value_cannot_become_a_switch_or_a_command(self):
        for name, values in (("manifest enable", {"1.feature": "--force"}), ("tb", {"0.command": ["user", "list"]}),
                             ("tb", {"0.command": ["--delete-data-all"]}), ("local-ui", {"0.port": "8o"}),
                             ("workers", {"0.command": "explode"}), ("manifest enable", {"1.feature": "a\0b"}),
                             ("manifest enable", {"1.unknown": "x"}), ("manifest enable", {"1.feature": {"a": 1}})):
            with self.subTest(name=name, values=values), self.assertRaises(Problem) as e:
                self.build(name, values)
            self.assertEqual(400, e.exception.status)

    def test_free_text_is_split_without_a_shell(self):
        self.assertEqual(["version", "show", "a b", ";", "ls"], self.build("version", extra="show 'a b' ; ls")[0])
        with self.assertRaises(Problem):
            self.build("version", extra="'offen")
        with self.assertRaises(Problem):
            self.build("manifest list", extra="--x")

    def test_dangerous_ones_are_known(self):
        for name in ("--delete-config", "--delete-data", "--delete-config-all", "--delete-data-all"):
            self.assertEqual((True, True, c.DANGER_ZONE), tuple(self.by[name][k] for k in ("danger", "admin", "group")))
            self.assertEqual([name], self.build(name)[0])
        self.assertTrue(self.build("user delete", {f["key"]: "x" for f in self.by["user delete"]["fields"] if f["required"]})[2])
        self.assertTrue(self.build("tb", {"0.remove": "Mod"})[2])
        self.assertTrue(self.build("access", extra="uninstall")[2])
        self.assertFalse(self.build("manifest list")[2])

    def test_secrets_are_not_shown(self):
        argv, shown, _ = self.build("workers", {"0.command": "status", "0.secret": "geheim"})
        self.assertIn("--secret=geheim", argv)
        self.assertNotIn("geheim", " ".join(shown))

    def test_function_call(self):
        item = {"name": "A.B.fn", "params": [{"name": "x", "required": True, "secret": False},
                                             {"name": "token", "required": False, "secret": True}]}
        argv, shown = c.function_argv(item, {"x": "a=b c", "token": "geheim"})
        self.assertEqual(["-c", "A.B", "fn", "--kwargs", "x=a=b c", "token=geheim"], argv)
        self.assertEqual("token=" + c.MASK, shown[-1])
        for bad in ({}, {"x": "1", "y": "2"}):
            with self.assertRaises(Problem):
                c.function_argv(item, bad)


class VaultTest(unittest.TestCase):

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        home = os.environ.get("TB_HOME")
        os.environ["TB_HOME"] = str(Path(tmp.name) / "home")
        self.addCleanup(lambda: os.environ.update(TB_HOME=home) if home else os.environ.pop("TB_HOME"))
        self.root = Path(tmp.name) / "vault"
        self.root.mkdir()
        fill(self.root)
        vault.choose(str(self.root))

    def test_choice_is_stored_in_the_manifest(self):
        from toolboxv2.tb_manifest import get_manifest
        self.assertEqual(str(self.root.resolve()), get_manifest(reload=True).paths.vault_dir)
        for bad in ("relativ", str(self.root / "gibtsnicht")):
            with self.assertRaises(Problem):
                vault.choose(bad)
        vault.choose("")
        self.assertIsNone(vault.current())
        with self.assertRaises(Problem) as e:
            vault.dump("x")
        self.assertEqual(409, e.exception.status)

    def test_dump_to_journal_and_scratch(self):
        at = datetime(2026, 1, 2, 3, 4, 5)
        self.assertEqual("80_Journal/2026-01-02.md", vault.dump("Eins\nzwei", at=at))
        vault.dump("Drei", at=at)
        self.assertEqual("# 2026-01-02\n\n- 03:04 💡 Eins zwei\n- 03:04 💡 Drei\n",
                         (self.root / "80_Journal/2026-01-02.md").read_text(encoding="utf-8"))
        a, b = (vault.dump("Größe: a/b?", "90_Agents/scratch", at) for _ in "ab")
        self.assertNotEqual(a, b)
        self.assertEqual("90_Agents/scratch/2026-01-02_030405_größe-a-b.md", a)
        self.assertIn("created: 2026-01-02T03:04:05", (self.root / a).read_text(encoding="utf-8"))

    def test_existing_names_win(self):
        (self.root / "Journal").mkdir()
        self.assertEqual({"path": "Journal", "exists": True}, vault.places(self.root)[0])

    def test_nothing_is_written_outside(self):
        for bad in ("..", "../x", "/etc", "10_Roadmap/../../x"):
            with self.subTest(bad), self.assertRaises(Problem):
                vault.dump("x", bad)

    def test_link_out_of_the_vault_is_refused(self):
        (self.root.parent / "fremd").mkdir()
        try:
            (self.root / "link").symlink_to(self.root.parent / "fremd", target_is_directory=True)
        except OSError:
            self.skipTest("no symlinks here")
        with self.assertRaises(Problem):
            vault.dump("x", "link")
        self.assertEqual([], list((self.root.parent / "fremd").iterdir()))

    def test_tick_only_the_same_line(self):
        task = next(t for t in vault.tasks([(self.root, "")]) if t["text"] == "Erstes P1")
        self.assertEqual((True, True, 3), (task["star"], task["p1"], task["line"]))
        self.assertTrue(vault.tick(task))
        self.assertFalse(vault.tick(task))
        self.assertEqual(NOTES["10_Roadmap/Roadmap.md"].replace("[ ] Erstes", "[x] Erstes"),
                         (self.root / "10_Roadmap/Roadmap.md").read_text(encoding="utf-8"))


class ServerTest(UICase):

    @classmethod
    def prepare(cls):
        cls.vault = cls.home.root / "vault"
        fill(cls.vault)

    def setUp(self):
        self.ui.post("vault", folder=str(self.vault))

    def finish(self, **request):
        return self.ui.wait(self.ui.post("cli/run", **request)["run_id"])

    def test_real_run_with_exit_code(self):
        r = self.finish(id="manifest list")
        self.assertEqual(("ok", 0, "tb manifest list"), (r["status"], r["code"], r["name"]))
        self.assertIn("isaa", r["output"]["value"])
        r = self.finish(id="logs show", values={"1.since": "unsinn"})
        self.assertEqual("error", r["status"])
        self.assertNotEqual(0, r["code"])
        self.assertIn("--since", r["output"]["value"])

    def test_sign_in_is_offered_only_when_its_page_is_there(self):
        page = self.home.path / "dist" / "web" / "assets" / "login.html"
        page.parent.mkdir(parents=True)
        self.addCleanup(shutil.rmtree, self.home.path / "dist")
        self.assertIs(False, self.ui.get("state")["login"], "an empty build is no sign-in page")
        page.write_text("<p>login")
        self.assertIs(True, self.ui.get("state")["login"])

    def test_sign_up_sign_in_and_out_again(self):
        """Through HTTP with real keys: after signing out the browser holds no session any more."""
        from toolboxv2.tests.test_mini.test_cloudm.test_passkey import SoftKey
        base, jar = f"http://localhost:{self.ui.port}", http.cookiejar.CookieJar()
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), urllib.request.HTTPCookieProcessor(jar))

        def call(path, data=None, token=None):
            head = {"Content-Type": "application/json", **({"Authorization": "Bearer " + token} if token else {})}
            try:
                with opener.open(urllib.request.Request(base + path, data and json.dumps(data).encode(), head), timeout=30) as r:
                    return r.status, r.read()
            except urllib.error.HTTPError as e:
                return e.code, e.read()

        def passkey(step, **data):
            return json.loads(call("/api/CloudM.Auth/passkey_" + step, data)[1])["result"]["data"]
        key = SoftKey()
        passkey("register_finish", credential=key.create(passkey("register_start", username="marie"), base))
        token = passkey("login_finish", credential=key.get(passkey("login_start", username="marie"), base))["access_token"]
        self.assertEqual(200, call("/validateSession", {"session_token": token}, token)[0])
        self.assertEqual(200, call("/IsValidSession")[0])
        call("/web/logoutS", {})
        self.assertEqual([], [c.name for c in jar])
        self.assertEqual(401, call("/IsValidSession")[0])

    def test_function_of_a_mod(self):
        r = self.finish(function="Probe.add", values={"a": "4711", "b": "10000"})
        self.assertEqual(["tb", "-c", "Probe", "add", "--kwargs", "a=4711", "b=10000"], r["name"].split())
        self.assertEqual(("ok", 0), (r["status"], r["code"]))
        self.assertIn("14711", r["output"]["value"])
        for name in ("boom", "refuse"):
            r = self.finish(function="Probe." + name)
            self.assertEqual(("error", 1), (r["status"], r["code"]), "a failed function is not a success")

    def test_command_line_gives_each_function_its_own_arguments(self):
        p = self.home.tb("-c", "Probe", "add", "--kwargs", "a=4711", "b=1", "-c", "Probe", "add", "--kwargs", "a=2", "b=5000")
        self.assertEqual(0, p.returncode, p.stderr)
        self.assertIn("4712", p.stdout)
        self.assertIn("5002", p.stdout)
        p = self.home.tb("-c", "Probe", "add", "--kwargs", "a=vier")
        self.assertEqual(1, p.returncode)
        self.assertIn("a: 'vier' ist kein int", p.stdout)
        self.assertNotIn("Traceback", p.stdout + p.stderr)

    def test_guards(self):
        run = lambda **d: self.ui.http("POST", "/api/local/cli/run", d)
        for name in ("user list", "--delete-data-all"):
            with self.subTest(name):
                self.assertEqual(403, run(id=name)[0])
        status, body = run(id="logs cleanup")
        self.assertEqual(428, status, body)
        self.assertEqual(428, run(id="logs cleanup", confirm="tb logs")[0])
        self.assertEqual("ok", self.finish(id="logs cleanup", confirm="tb logs cleanup")["status"])
        self.assertEqual(404, run(id="gibtsnicht")[0])
        self.assertEqual(403, self.ui.raw("POST", "/api/local/cli/run", {"id": "manifest list"}, {"Host": "evil.example"})[0])
        self.assertEqual(403, self.ui.raw("POST", "/api/local/cli/run", {"id": "manifest list"},
                                          {"Origin": "https://evil.example", "Sec-Fetch-Site": "cross-site"})[0])
        self.assertEqual(415, self.ui.raw("POST", "/api/local/cli/run", {"id": "manifest list"}, {"Content-Type": "text/plain"})[0])

    def test_stop_ends_everything_the_command_started(self):
        before = set(self.ui.children())
        run_id = self.ui.post("cli/run", id="broker")["run_id"]
        started = wait_for(lambda: set(self.ui.children()) - before, 10, "runs")
        time.sleep(3)
        self.assertEqual("running", self.ui.run_of(run_id)["status"], self.ui.run_of(run_id))
        self.ui.post("stop", run_id=run_id)
        self.assertEqual("stopped", self.ui.wait(run_id)["status"])
        wait_for(lambda: not any(alive(p) for p in started), 10, "ended")

    def test_one_card_at_a_time(self):
        get = lambda mode="star", skip="": self.ui.get(f"compass?mode={mode}&skip={skip}")
        first = get()
        self.assertEqual("Erstes P1", first["card"]["text"], "P1 comes before the order of the file")
        second = get(skip=first["card"]["id"])
        self.assertEqual("Zweites", second["card"]["text"])
        self.assertTrue(get(skip=f"{first['card']['id']},{second['card']['id']}")["round_over"])
        self.assertEqual("Ablage #quick", get("quick")["card"]["text"])
        self.assertEqual("Blocker: Heizung", get("system")["card"]["text"])
        self.ui.post("compass/do", action="start", id=second["card"]["id"])
        self.assertEqual(("Zweites", True), (get()["card"]["text"], get()["card"]["started"]))
        done = self.ui.post("compass/do", action="done", id=second["card"]["id"])
        self.assertTrue(done["ticked"])
        self.assertIn("✅ Zweites (10_Roadmap/Roadmap.md)", (self.vault / done["note"]).read_text(encoding="utf-8"))
        self.ui.post("compass/do", action="drop", id=first["card"]["id"])
        self.assertIsNone(get()["card"])

    def test_hub_shows_what_is_mounted(self):
        apps = {a["name"]: a for a in self.ui.get("hub")["apps"]}
        self.assertFalse(apps["obs"]["running"])
        url = self.ui.post("run", kind="app", name="obs")["url"]
        self.assertEqual(apps["obs"]["path"], url)
        self.assertEqual(200, self.ui.raw("GET", url)[0])
        self.assertTrue({a["name"]: a for a in self.ui.get("hub")["apps"]}["obs"]["running"])
        self.ui.post("unmount", source=apps["obs"]["source"])
        self.assertEqual(404, self.ui.raw("GET", url)[0])
        self.refused(404, "POST", "unmount", {"source": apps["obs"]["source"]})
        self.assertIn("user_facing", self.ui.get("feature?name=isaa")["text"])
        self.refused(404, "GET", "feature?name=../../x")

    def test_profile_and_look(self):
        self.addCleanup(self.ui.post, "profile", profile="local")
        self.assertFalse(self.ui.get("settings")["advanced"])
        self.ui.post("profile", profile="developer")
        self.assertTrue(self.ui.get("settings")["advanced"])
        self.assertEqual("developer", self.ui.get("heartbeat")["profile"])
        self.refused(400, "POST", "profile", {"profile": "gott"})
        self.refused(400, "POST", "state", {"settings": {"style": "bunt"}})
        self.assertEqual(self.ui.port, self.ui.get("heartbeat")["port"])


class AdminTest(UICase):
    """A device linked to an account may do what `tb user` does; without one it may not (ServerTest)."""

    @classmethod
    def prepare(cls):
        data = cls.home.python("from toolboxv2 import get_app\nout(str(get_app('localUI').data_dir))")
        Path(data).mkdir(parents=True, exist_ok=True)
        (Path(data) / "device_owner.json").write_text(json.dumps({"user_id": "u1", "username": "eva"}), encoding="utf-8")

    def test_linked_device_is_admin(self):
        person = self.ui.get("settings")["person"]
        self.assertEqual((True, "eva", True), (person["admin"], person["name"], person["account"]["linked"]))
        r = self.ui.wait(self.ui.post("cli/run", id="user list")["run_id"])
        self.assertEqual("tb user list", r["name"])
        self.assertIn(r["status"], ("ok", "error"))
        self.assertEqual(428, self.ui.http("POST", "/api/local/cli/run", {"id": "--delete-data"})[0])


class ShellPageTest(Browser):

    @classmethod
    def prepare(cls):
        cls.vault = cls.home.root / "vault"
        fill(cls.vault)

    def open(self, tab="home", **settings):
        self.ui.post("state", settings={"advanced": "auto", "style": "glass", "theme": "system", **settings})
        page = self.browser.new_page(viewport={"width": 1280, "height": 860})
        self.addCleanup(page.close)
        page.set_default_timeout(15000)
        js = []
        page.on("pageerror", lambda e: js.append(str(e)))
        self.addCleanup(lambda: self.assertEqual([], js))
        page.goto(f"http://127.0.0.1:{self.ui.port}/#{tab}")
        page.locator("footer .pill").first.wait_for()
        return page

    def test_the_font_comes_with_the_shell(self):
        page = self.page()
        fonts = "document.fonts.ready.then(() => [...document.fonts].filter(f => f.status === 'loaded').map(f => f.family.replace(/\"/g, '')))"
        self.assertIn("IBM Plex Sans", page.evaluate(fonts))

    def test_first_contact_is_calm_then_unlocks(self):
        page = self.open()
        self.assertEqual(["Übersicht", "Einstellungen"], page.locator("#tabs button").all_inner_texts())
        self.assertEqual(0, page.locator("[data-service]").count())
        page.get_by_role("tab", name="Einstellungen").click()
        page.locator("[data-pick=developer]").click()
        page.locator("#home [data-app]").first.wait_for()
        self.assertEqual("home", page.locator("html").get_attribute("data-view"))
        self.assertEqual(4, page.locator("#tabs button").count())
        self.ui.post("profile", profile="local")

    def test_choose_folder_dump_and_focus(self):
        self.ui.post("vault", folder="")
        page = self.open()
        page.get_by_role("button", name="Ordner wählen").click()
        page.locator("#settings").get_by_role("button", name="Ordner wählen").click()
        page.locator(".options .item").first.wait_for()
        page.get_by_label("Pfad").fill(str(self.vault))
        page.keyboard.press("Tab")
        page.locator(".options").get_by_text("10_Roadmap").wait_for()
        page.get_by_role("button", name="Diesen Ordner nehmen").click()
        page.locator("#vault", has_text=str(self.vault)).wait_for()
        page.keyboard.press("Alt+n")
        page.locator("#home [data-card]").wait_for()
        page.get_by_label("Ziel im Vault").select_option("90_Agents/scratch")
        page.get_by_role("textbox", name="Impuls").fill("Aus dem Browser")
        page.keyboard.press("Enter")
        page.get_by_text("Abgelegt in").wait_for()
        note = next((self.vault / "90_Agents/scratch").glob("*.md"))
        self.assertIn("Aus dem Browser", note.read_text(encoding="utf-8"))
        self.assertEqual(1, page.locator("[data-card]").count())
        self.assertIn("Erstes P1", page.locator("[data-card]").inner_text())
        page.get_by_role("button", name="Anderer Vorschlag").click()
        page.locator("[data-card]", has_text="Zweites").wait_for()

    def test_a_late_folder_list_keeps_what_was_typed(self):
        page = self.open("settings")
        held = []
        page.route("**/api/local/folders*", lambda r: held.append(r) if not held else r.continue_())
        page.locator("#settings").get_by_role("button", name="Ordner wählen").click()
        page.get_by_label("Pfad").fill(str(self.vault))
        page.keyboard.press("Tab")
        page.locator(".options").get_by_text("10_Roadmap").wait_for()
        held[0].continue_()
        page.wait_for_timeout(500)
        self.assertEqual(str(self.vault), page.get_by_label("Pfad").input_value())

    def test_run_a_command_from_the_palette(self):
        page = self.open(advanced="on")
        page.keyboard.press("Control+k")
        page.get_by_role("combobox", name="Überall suchen").fill("manifest list")
        page.locator(".options .item").first.wait_for()
        page.keyboard.press("Enter")
        page.locator(".preview .line", has_text="tb manifest list").wait_for()
        page.get_by_role("button", name="Ausführen").click()
        page.locator("[data-status=ok]").wait_for(timeout=40000)
        self.assertIn("Exit 0", page.locator("[data-status]").inner_text())
        self.assertTrue(page.locator(".pretty table td", has_text="isaa").count())
        page.get_by_label("Ausgabe filtern").fill("desktop")
        self.assertNotIn("isaa", page.locator("[data-run]").inner_text().split("Startmeldung")[-1].lower())

    def test_danger_needs_the_typed_command(self):
        page = self.open("cli", advanced="on")
        page.get_by_role("searchbox", name="Befehle durchsuchen").fill("logs cleanup")
        page.locator("[data-cmd='logs cleanup']").click()
        go, typed = page.get_by_role("button", name="Ausführen"), page.get_by_label("Befehl zur Bestätigung")
        typed.fill("tb logs")
        self.assertTrue(go.is_disabled())
        typed.fill("tb logs cleanup")
        self.assertFalse(go.is_disabled())
        page.get_by_role("searchbox", name="Befehle durchsuchen").fill("--delete-data-all")
        page.locator("[data-cmd='--delete-data-all']").click()
        page.get_by_text("Nur mit Admin-Rechten").wait_for()
        page.get_by_label("Befehl zur Bestätigung").fill("tb --delete-data-all")
        self.assertTrue(go.is_disabled())

    def test_readable_in_every_style(self):
        from toolboxv2.tb_core.localUI.tests.test_browser import CONTRAST
        self.ui.post("vault", folder=str(self.vault))
        for style in ("paper", "terminal"):
            for theme in ("dark", "light"):
                page = self.open(style=style, theme=theme, advanced="on")
                self.assertEqual((style, theme), tuple(page.locator("html").get_attribute("data-" + k) for k in ("style", "theme")))
                for tab in ("Übersicht", "CLI-Studio", "Werkstatt", "Einstellungen"):
                    page.get_by_role("tab", name=tab, exact=True).click()
                    page.wait_for_timeout(300)
                    with self.subTest(style=style, theme=theme, tab=tab):
                        self.assertEqual([], page.evaluate(CONTRAST))


if __name__ == "__main__":
    unittest.main()
