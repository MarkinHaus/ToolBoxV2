"""The start page and the Applications page: what they request and the tokens they are styled with."""
import json
import os
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import toolboxv2
from toolboxv2.flows import collect_files
from toolboxv2.mods.CloudM.auth.config import get_passkey_config
from toolboxv2.mods.CloudM.extras import add_ui, openui
from toolboxv2.mods.Minu import list_flows

ROOT = Path(toolboxv2.__file__).parent


class Store(dict):
    def get_file_handler(self, key, default=None):
        return self.get(key, default)

    def add_to_save_file_handler(self, key, value):
        self[key] = value


class AppsTest(unittest.TestCase):

    def test_the_list_says_what_a_guest_cannot_open(self):
        app = SimpleNamespace(config_fh=Store())
        for name, path in (("a", "/api/Shop/ui"), ("b", "/api/Shop/open_app?x=1"), ("c", "/web/page.html"), ("d", "/")):
            add_ui(app, name, name, path, "")
        self.assertEqual({ui["title"]: ui["login"] for ui in openui(app).get()}, {"a": True, "b": False, "c": False})
        self.assertNotIn("login", json.loads(app.config_fh["CloudM::UI"])["a"])     # computed, not stored


FLOW = '''
from toolboxv2.mods.Minu import flow_ui_meta
NAME, AUTH = "{name}", {auth}
async def run(app, args): "Does things"
{deco}
def ui(view): return None
'''


class FlowsTest(unittest.IsolatedAsyncioTestCase):

    async def test_flows_with_a_page_are_listed(self):
        with tempfile.TemporaryDirectory() as folder:
            for name, auth, deco in (("plain_one", False, ""),
                                     ("with_meta", True, "@flow_ui_meta(title='My App', icon='rocket')")):
                Path(folder, name + ".py").write_text(FLOW.format(name=name, auth=auth, deco=deco), encoding="utf-8")

            def flows(ui=False, **_):
                return collect_files({}, [("", p.name) for p in Path(folder).glob("*.py")], False, "", folder, ui)

            app = SimpleNamespace(flows=None, logger=SimpleNamespace(warning=print, error=print))
            with patch("toolboxv2.flows.flows_dict", flows):
                result = await list_flows(app, None)
        listed = {f["name"]: f for f in result.get()}
        self.assertEqual(sorted(listed), ["plain_one", "with_meta"])
        self.assertEqual([listed["with_meta"][k] for k in ("title", "icon", "auth")], ["My App", "rocket", True])
        self.assertEqual([listed["plain_one"][k] for k in ("title", "auth", "bg_img_url")], ["Plain One", False, None])
        json.dumps(result.get())        # goes out as JSON


class TokensTest(unittest.TestCase):

    def test_every_css_variable_of_the_pages_exists(self):
        for css in ("tb_web/tbjs/src/styles/tbjs-main.css", "tb_web/tbjs/dist/tbjs.css"):
            defined = set(re.findall(r"(--[\w-]+)\s*:", (ROOT / css).read_text(encoding="utf-8")))
            for page in ("index.html", "web/mainContent.html"):
                html = (ROOT / page).read_text(encoding="utf-8")
                own = set(re.findall(r"(--[\w-]+)\s*:", html))
                used = set(re.findall(r"var\((--[\w-]+)\s*\)", html))
                with self.subTest(css=css, page=page):
                    self.assertTrue(used)
                    self.assertEqual(used - defined - own, set())


class PasskeyDefaultsTest(unittest.TestCase):

    def test_the_shipped_defaults_do_not_pin_the_port(self):
        template = (ROOT.parent / "env-template").read_text(encoding="utf-8")
        env = dict(re.findall(r'^(PASSKEY_\w+)="([^"]*)"', template, re.M))
        self.assertEqual(env["PASSKEY_ORIGIN"], "http://localhost:8467")
        with patch.dict(os.environ, {**env, "TB_ENV": "development"}):
            self.assertEqual(get_passkey_config("localhost:8470")["origin"], "http://localhost:8470")
            self.assertEqual(get_passkey_config("evil.example")["origin"], "http://localhost:8467")
        with patch.dict(os.environ, {**env, "TB_ENV": "production"}):
            self.assertEqual(get_passkey_config("localhost:8470")["origin"], "http://localhost:8467")


if __name__ == "__main__":
    unittest.main()
