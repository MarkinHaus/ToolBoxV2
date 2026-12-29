"""specs.md §12: das Manifest ist die einzige Quelle; falsche Werte sind laut."""
import os

from ._helpers import WebCase, http


class SettingsTest(WebCase):

    def load(self, name, expr, env=None, **top):
        return self.spawn(home=self.make_home(name, **top), env=env)(f"(lambda s: {expr})(tb_web.settings.load())")

    def test_defaults(self):
        self.assertEqual(self.load("d", "[s.toolbox.admin_modules, s.toolbox.level_requirements, "
                                        "s.background.min, s.background.max, s.background.keep_days]"),
                         [["ToolBox"], {}, 1, 4, 7])

    def test_values_from_the_manifest(self):
        got = self.load("w", "[s.toolbox.admin_modules, s.toolbox.level_requirements, s.background.max, "
                             "s.http_worker.port, s.session.cookie_name, s.session.cookie_secret]",
                        mods={"admin_modules": ["A"], "level_requirements": {"B.c": 2}},
                        workers={"background": {"max": 9}, "http": [{"port": 8123}]},
                        auth={"session": {"cookie_name": "eigen", "cookie_secret": "g" * 40}})
        self.assertEqual(got, [["A"], {"B.c": 2}, 9, 8123, "eigen", "g" * 40])

    def test_cookie_settings_reach_the_browser(self):
        p = self.spawn(home=self.make_home("c", auth={"session": {
            "cookie_name": "eigen", "cookie_secure": True, "cookie_samesite": "Strict"}})).serve()
        c = http(p.port, "/wer", token=p("login('x')")).headers["Set-Cookie"]
        self.assertTrue(c.startswith("eigen="), c)
        for part in ("Secure", "HttpOnly", "SameSite=Strict"):
            self.assertIn(part, c)

    def test_wrong_values_are_loud(self):
        for name, top in (("f1", {"workers": {"background": {"min": 5, "max": 2}}}),
                          ("f2", {"workers": {"background": {"min": -1}}}),
                          ("f3", {"mods": {"level_requirements": {"A": "hoch"}}})):
            with self.subTest(name):
                p = self.spawn(home=self.make_home(name, **top))
                e = self.fails("ManifestValidationError", p, "app.serve(port=0, blocking=False)")
                self.assertIn({"f1": "background", "f2": "min", "f3": "level_requirements"}[name], e.text)

    def test_old_ws_keys_are_named_and_ignored(self):
        p = self.spawn(home=self.make_home("alt", workers={"websocket": [{"port": 8468}]},
                                           nginx={"enabled": False, "max_ws_workers": 7})).serve()
        self.assertEqual(http(p.port, "/frei").status, 200)
        for key in ("workers.websocket", "nginx.max_ws_workers"):
            self.assertIn(key, p.stderr())

    def test_config_yaml_is_not_read(self):
        """Eine vorhandene alte Datei aendert nichts."""
        home = self.make_home("yaml")
        for f in (home / "config.yaml", home / ".config" / "config.yaml"):
            f.parent.mkdir(exist_ok=True)
            f.write_text("session:\n  cookie_name: aus_yaml\ntoolbox:\n  open_modules: [Probe]\n")
        got = self.spawn(home=home, env={"TB_CONFIG": os.fspath(home / "config.yaml")})(
            "[tb_web.settings.load().session.cookie_name, tb_web.settings.load().toolbox.open_modules]")
        self.assertEqual(got[0], "tb_session")
        self.assertNotIn("Probe", got[1])
