"""What the user sees and clicks (specs S38, S39, T32-T40). Needs a real browser, tier online.

Browser: `python -m playwright install chromium` or PW_CHROMIUM=<path to the program>."""
import os
import subprocess
import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from loop_env import call, git, sh, submit, value                       # noqa: E402
from test_generator import files, say, self_test                        # noqa: E402
from test_parallel import Team                                          # noqa: E402
from test_web import PNG, WebCase                                       # noqa: E402


class Browser(WebCase):
    def setUp(self):
        super().setUp()
        from playwright.sync_api import expect, sync_playwright
        pw = sync_playwright().start()
        self.addCleanup(pw.stop)
        b = pw.chromium.launch(executable_path=os.getenv("PW_CHROMIUM") or None)
        self.addCleanup(b.close)
        self.page, self.expect = b.new_page(viewport={"width": 1280, "height": 900}), expect
        self.page.set_default_timeout(20000)
        errors = []
        self.page.on("pageerror", lambda e: errors.append(str(e)))
        self.addCleanup(lambda: self.assertEqual([], errors))
        self.dialogs = []
        self.page.on("dialog", lambda d: (self.dialogs.append(d.message), d.accept()))
        self.page.goto(f"http://127.0.0.1:{self.port}/")

    def click(self, name):
        self.page.get_by_role("button", name=name, exact=True).click()

    def sees(self, where, text, timeout=60000):
        self.expect(self.page.locator(where)).to_contain_text(text, timeout=timeout)

    def begin(self, package):
        self.page.fill("#package", str(package))
        self.expect(self.page.locator("#model")).to_have_value("openai/loop")
        self.click("Starten")

    def test_from_the_talk_to_the_branch(self):
        project = self.e.project()
        self.e.model([say("FRAGE-1 <b>fett</b>"), *files(stop={"rounds": 2}), self_test(), say("Bereit.")])
        self.page.fill("#nname", "mein-paket")
        self.page.fill("#nsource", str(project))
        self.expect(self.page.locator("#nmodel")).to_have_value("openai/loop")
        self.click("Gespräch beginnen")
        self.page.locator("#text").fill("Mach es groesser")
        self.click("Senden")
        self.sees("#talkbox", "FRAGE-1 <b>fett</b>")                    # text of a model stays text
        self.page.locator("#text").fill("Zeile A")
        self.page.keyboard.press("Shift+Enter")
        self.page.keyboard.type("Zeile B")
        self.page.keyboard.press("Enter")
        self.sees("#talkbox", "Zeile A\nZeile B")
        self.click("Freigeben")
        self.sees("#saybuttons", "Freigegeben")
        self.assertFalse(self.page.locator("#saylabel").is_visible())

        self.e.model([sh(f"echo {PNG} | base64 -d > bild.png; echo MARKE-LOG"), call("look", path="bild.png", question="?"),
                      value(3), submit("IDEE-1 <i>x</i>")], [value(2), submit("IDEE-2")])
        self.assertTrue(self.page.input_value("#package").endswith("mein-paket"))
        self.click("Starten")
        self.sees("#head", "fertig")
        self.sees("#tiles", "Bester Score")
        self.sees("#tiles", "aus Runde 1")
        self.sees("#rows", "IDEE-1 <i>x</i>")
        self.page.locator("[data-row='1-1'] button").click()
        self.sees("#diff .add", "3")
        self.sees("#log", "MARKE-LOG")
        self.page.wait_for_function("document.querySelector('#log img')?.naturalWidth === 1")
        self.page.locator("[data-row='2-1'] button").click()
        self.sees("#diff .del", "3")
        self.click("Unterschied zum Anfang")
        self.sees("#diff .del", "1")
        self.click("Besten Stand übernehmen")
        self.sees("#runsay", "loop/")
        self.assertIn("loop/", git(project, "branch", "--list"))
        self.assertEqual([], self.dialogs)

    def test_live_pause_go_on_and_end(self):
        go = []
        self.e.model([value(3), sh("echo MARKE-LIVE"), lambda b: submit() if go else None], [lambda b: None])
        self.begin(self.e.package(self.e.project(), stop={"rounds": 5}))
        self.sees("#dhead", "Laufende Runde 1")
        self.sees("#log", "MARKE-LIVE")                                 # while the round is running
        self.sees("#head", "läuft")
        self.click("Pause nach der Runde")
        go.append(1)
        self.sees("#head", "pausiert")
        self.click("Weiter")
        self.sees("#dhead", "Laufende Runde 2")
        self.click("Beenden")
        self.sees("#head", "beendet")
        self.assertEqual(1, len(self.dialogs))
        self.sees("#tiles", "aus Runde 1")

    def test_what_the_agent_does_now(self):
        """The card shows the step that runs, opened all of them; it stays open for the next one."""
        go = []
        self.e.model([lambda b: None if not go else sh("cat gibt-es-nicht; echo '<b>AUS</b>'; exit 3"), sh("sleep 4; echo MARKE-JETZT"),
                      submit()])
        self.begin(self.e.package(self.e.project()))
        card = self.page.locator("#now .now")
        self.sees("#now .now.works .doing", "sleep 0.3")
        self.assertFalse(card.locator(".steps").is_visible())
        card.locator("summary").first.click()
        go.append(1)
        self.sees("#now .doing", "echo MARKE-JETZT")
        self.sees("#now .doing", "führt einen Befehl aus")
        self.expect(card.locator(".text > .muted").last).to_have_text("test")        # the reason that the agent gives
        bad = card.locator(".step.bad")
        self.sees("#now .step.bad summary", "Fehler")
        bad.locator("summary").click()
        self.expect(bad.locator("pre").last).to_be_visible()
        self.sees("#now .step.bad pre >> nth=1", "<b>AUS</b>")
        self.sees("#head", "fertig")
        self.expect(card).to_have_count(0)
        self.page.reload()
        self.assertEqual("1", self.page.evaluate("localStorage.getItem('loop-now')"))
        self.assertEqual(0, self.page.locator("#log .step.runs").count())

    def test_a_run_that_is_killed_leaves_no_step_running(self):
        self.e.model([sh("sleep 60; echo MARKE-TOT")])
        self.begin(self.e.package(self.e.project()))
        self.sees("#now .doing", "MARKE-TOT")
        self.expect(self.page.locator("#log .step.runs")).to_have_count(1)
        self.assertEqual(0, subprocess.run(["pkill", "-KILL", "-f", f"IsaaLoop start {self.e.root}"]).returncode)
        self.expect(self.page.locator("#log .step.runs")).to_have_count(0, timeout=20000)
        self.sees("#log .step", "MARKE-TOT")
        self.expect(self.page.locator("#now .now")).to_have_count(0)

    def test_what_the_generator_does_now(self):
        self.e.model([call("read", path="src/value.txt"), lambda b: time.sleep(1.5) or files()[0], *files()[1:], self_test(), say("Bereit.")])
        self.page.fill("#nname", "mein-paket")
        self.page.fill("#nsource", str(self.e.project()))
        self.page.fill("#nmodel", "openai/loop")
        self.click("Gespräch beginnen")
        self.expect(self.page.locator("#text")).to_be_visible()
        self.assertFalse(self.page.locator("#talknow .now").is_visible())
        self.page.fill("#text", "ziel")
        self.page.keyboard.press("Enter")
        self.sees("#talknow .works .doing", "testet das Paket")
        self.sees("#talknow .doing", "wartet auf deine Antwort")
        self.expect(self.page.locator("#talknow .works")).to_have_count(0)
        self.page.locator("#talknow summary").first.click()
        self.sees("#talknow .step >> nth=0", "liestsrc/value.txt")
        self.page.locator("#talknow .step >> nth=0").locator("summary").click()
        self.expect(self.page.locator("#talknow .step >> nth=0").locator("pre").last).to_have_text("1\n")
        self.assertEqual(5, self.page.locator("#talknow .step", has=self.page.locator("pre")).count())
        self.assertRegex(self.page.locator("#talknow .step", has_text="überlegt").first.inner_text(), r"überlegt\s*[1-9]\d* s")
        self.assertNotRegex(self.page.inner_text("#talknow"), r"\b0 s")

    def test_open_changes_and_a_start_that_fails(self):
        project = self.e.project()
        (project / "src/value.txt").write_text("4\n")
        self.begin(self.e.package(project))
        self.sees("#starterr", "nicht committet")
        self.assertEqual([], self.http("/api/runs")["runs"])
        self.e.model([submit("nichts")])
        self.click("Mit diesen Änderungen starten")
        self.sees("#head", "fertig")
        self.sees("#tiles", "4")
        self.begin(self.e.package(project, evaluation="raise SystemExit('KAPUTT')"))
        self.click("Nur mit dem letzten Commit starten")
        self.sees("#starts", "startet nicht")
        self.click("Weg damit")
        self.expect(self.page.locator("#starts")).to_be_empty()

    def test_files_are_overwritten_only_after_a_question(self):
        project = self.e.project(with_git=False)
        self.e.model([value(3), submit()])
        self.begin(self.e.package(project))
        self.sees("#head", "fertig")
        self.click("Besten Stand übernehmen")
        self.sees("#runsay", "Kopiert")
        self.assertEqual((1, "3\n"), (len(self.dialogs), (project / "src/value.txt").read_text()))

    def test_several_agents(self):
        self.e.llm.models["loop"] = Team({1: [[value(5), submit("AAA")], [submit("nichts")]],
                                          2: [[value(2), submit("BBB")], [value(3), submit("CCC")]],
                                          3: [[submit("nichts")], [submit("nichts")]]})
        self.begin(self.e.package(self.e.project(), mode={"agents": 3, "share": "all"}, stop={"rounds": 2},
                                  limits={"cpus": 1, "memory": "100m"}))
        self.sees("#head", "fertig", 90000)
        self.assertEqual(3, self.page.locator("#legend .key").count())
        self.assertEqual({"2-1-2", "2-1-3"}, {x.get_attribute("data-give") for x in self.page.locator("[data-give]").all()})
        self.sees("#tiles", "Agent 1, Runde 1")
        self.sees("#dhead", "Letzte Runde 2")
        self.page.locator("#tree g[role=button]").nth(1).click()
        self.sees("#dhead", "Runde 1, Agent 2")
        self.sees("#diff", "+2")
        self.assertNotRegex(self.page.inner_text("#run") + self.page.inner_text("#diff"), r"\b(false|undefined|null|NaN)\b")
        self.sees("#log", "echo 2")
        self.page.locator("#logpick").get_by_role("button", name="Agent 1").click()
        self.sees("#log", "echo 5")
        self.page.locator("#chart rect").nth(1).hover()
        self.sees(".tip", "Agent 2")

    def test_more_rounds(self):
        self.e.model([value(2), submit("EINS")], [value(3), submit("ZWEI")], [value(4), submit("DREI")])
        self.page.fill("#rounds", "2")
        self.page.fill("#minutes", "5")
        self.begin(self.e.package(self.e.project(), stop={"rounds": 1}))
        self.sees("#head", "fertig")
        self.sees("#tiles", "2/2")
        self.page.fill("#more", "3")
        self.e.llm.models["zwei"] = self.e.llm.models["loop"]
        self.page.get_by_text("Modelle ändern").click()
        self.page.fill("#rcomplex", "nix/da")
        self.click("Mehr Runden laufen lassen")
        self.sees("#runerr", "nix/da")
        self.page.wait_for_timeout(2500)
        self.assertEqual(["3", "nix/da"], [self.page.input_value(x) for x in ("#more", "#rcomplex")])
        self.page.fill("#rcomplex", "openai/zwei")
        self.click("Mehr Runden laufen lassen")
        self.sees("#tiles", "3/3")
        self.sees("#head", "fertig")
        self.sees("#rows", "DREI")
        self.sees("#tiles", "Fast: openai/loop · Complex: openai/zwei")

    def test_from_one_run_to_the_other(self):
        ids, package = [], self.e.package(None)
        self.e.files(package / "start")
        for n in (1, 2):
            self.e.model([sh(f"echo MARKE-{n}"), value(n + 1), submit()])
            self.e.start(package)
            ids.append(self.e.status()["id"])
        for id_, mark in ((ids[0], "MARKE-1"), (ids[1], "MARKE-2"), (ids[0], "MARKE-1")):
            self.page.locator("#runs").get_by_role("button", name=id_).click()
            self.sees("#log", mark)
            self.assertEqual(1, self.page.locator("#log .step", has_text="MARKE").count())
        (self.e.root / "voll").mkdir()
        (self.e.root / "voll/x").write_text("x")
        self.page.fill("#to", str(self.e.root / "voll"))
        self.click("Besten Stand übernehmen")
        self.sees("#runerr", "voll")
        self.expect(self.page.locator("#to")).to_have_value(str(self.e.root / "voll"))

    def test_two_talks_and_a_lost_connection(self):
        self.e.model([say("FRAGE-1")], [say("FRAGE-2")])
        for name in ("eins", "zwei"):
            self.page.fill("#nname", name)
            self.click("Gespräch beginnen")
            self.sees("#talkname", name)
            self.expect(self.page.locator("#text")).to_be_visible()
            self.page.locator("#text").fill(f"ZIEL-{name}")
            self.click("Senden")
            self.sees("#talkbox", "FRAGE-" + ("1" if name == "eins" else "2"))
        self.page.locator("#talks").get_by_role("button", name="eins").click()
        self.sees("#talkbox", "ZIEL-eins")
        self.assertNotIn("ZIEL-zwei", self.page.inner_text("#talkbox"))
        cut = [1, 1]
        self.page.route("**/api/talks/*after=*", lambda r: r.abort() if cut and cut.pop() else r.continue_())
        self.page.wait_for_timeout(4000)
        self.assertEqual([], cut)
        self.assertEqual(1, self.page.locator("#talkbox .say", has_text="FRAGE-1").count())

    def test_on_a_phone_one_part_at_a_time(self):
        self.page.set_viewport_size({"width": 375, "height": 740})
        tab = lambda name: self.page.locator("#tabs").get_by_role("button", name=name, exact=True)      # noqa: E731

        def seen():
            self.assertLessEqual(self.page.evaluate("document.documentElement.scrollWidth"), 375)
            return [x for x in ("#new", "#start", "#runs", "#tiles", "#chart", "#rows", "#diff", "#log") if self.page.locator(x).is_visible()]
        self.assertEqual(["#start", "#runs"], seen())
        self.expect(tab("Runden")).to_be_disabled()
        tab("Neu").click()
        self.assertEqual(["#new"], seen())
        self.e.model([say("FRAGE")])
        self.page.fill("#nname", "ein-langer-name-" * 3)
        self.click("Gespräch beginnen")
        self.expect(self.page.locator("#text")).to_be_visible()
        self.assertEqual(["#new"], seen())
        self.click("Unterbrechen, Entwurf bleibt")
        self.sees("#saybuttons", "Gespräch beendet")
        tab("Läufe").click()
        self.e.model([sh("echo MARKE-1"), value(3), submit("IDEE-1 " + "langesWort" * 12)], [value(2), submit("IDEE-2")])
        self.begin(self.e.package(self.e.project(), stop={"rounds": 2}))
        self.sees("#runs", "fertig")
        self.page.locator("#runs button").click()
        self.expect(self.page.locator("#tiles")).to_be_visible()
        self.expect(tab("Lauf")).to_have_attribute("aria-current", "page")
        self.assertEqual(["#tiles", "#chart"], seen())
        tab("Runden").click()
        self.assertEqual(["#rows"], seen())
        self.assertFalse(self.page.locator("#models").is_visible())
        self.page.locator("[data-row='1-1'] button").click()
        self.sees("#diff .add", "3")
        self.assertEqual(["#diff"], seen())
        self.click("Protokoll")
        self.sees("#log", "MARKE-1")
        self.assertEqual(["#log"], seen())
        self.page.reload()
        self.expect(self.page.locator("#tiles")).to_be_visible()        # the run is in the address
        self.page.set_viewport_size({"width": 1280, "height": 900})
        self.assertFalse(self.page.locator("#tabs").is_visible())
        self.assertTrue({"#new", "#start", "#runs", "#tiles", "#rows"} <= {*seen_all(self.page)})


def seen_all(page):
    return [x for x in ("#new", "#start", "#runs", "#tiles", "#rows") if page.locator(x).is_visible()]


if __name__ == "__main__":
    unittest.main()
