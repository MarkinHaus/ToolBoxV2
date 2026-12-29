"""Signing in after the move out of utils/clis (specs.md §7; S1, S2, A11, A18). Double: the browser program."""
import re
import sys
import unittest

from toolboxv2.tb_core.localUI.tests._helpers import free_port

from ._terminal import DOWN, ENTER, NO_PTY, CLICase

TOKEN = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ0ZXN0LTQ3MTEifQ.c2lnbmF0dXJlLTQ3MTE"
BROWSER = '''#!{python}
import os, sys, urllib.request
url = "http://127.0.0.1:%s/?token={token}&refresh_token=refresh-4711&user_id=u1&username=ada"
urllib.request.build_opener(urllib.request.ProxyHandler({{}})).open(url % os.environ["TB_OAUTH_CALLBACK_PORT"]).read()
'''


@NO_PTY
class LoginTest(CLICase):

    def remote(self):
        """The menu of the remote mode. Nobody answers at the address: only the way up to there is checked."""
        return {"TOOLBOXV2_REMOTE_BASE": f"http://127.0.0.1:{free_port()}", "TB_OAUTH_CALLBACK_PORT": str(free_port())}

    def choose(self, t, text):
        """With the arrow keys (B17: they ended the menu)."""
        for _ in range(12):
            t.settle(0.2)
            row = next((r for r in t.text().split("\n") if re.search(r"[❯>▶➤]", r) and text in r), None)
            if row:
                return t.press(ENTER)
            t.press(DOWN)
        self.fail(f"{text!r} cannot be chosen:\n{t.text()}")

    def test_local(self):
        p = self.home.tb("login")
        self.assertEqual(0, p.returncode, p.stderr[-800:])
        self.assertNotIn("eyJ", p.stdout + p.stderr)
        got = self.home.python("""
from toolboxv2.mods.CloudM.LogInSystem import _find_cli_session
s = _find_cli_session()
out([s["username"], s["session_data"]["level"], bool(s["session_data"]["access_token"])])""")
        self.assertEqual(-1, got[1])
        self.assertTrue(got[2])

    def test_guest_is_called_what_it_is(self):
        """S2: this choice signs in as the local admin."""
        t = self.open("login", ready="Lokaler Admin", **self.remote())
        self.assertNotRegex(t.text(), "(?i)guest|gast")
        self.choose(t, "Lokaler Admin")
        t.settle(3, 20)
        self.assertNotIn("eyJ", t.raw)

    def test_browser_login_prints_no_token(self):
        """S1."""
        browser = self.home.root / "browser"
        browser.write_text(BROWSER.format(python=sys.executable, token=TOKEN))
        t = self.open("login", ready="Discord", **self.remote())
        self.choose(t, "Discord")
        t.settle(4, 25)
        for part in (TOKEN, "refresh-4711", "c2lnbmF0dXJl"):
            self.assertNotIn(part, t.raw)

    def test_function_of_the_mod_still_leads_here(self):
        """CloudM.cli_login used the old file."""
        p = self.home.tb("-c", "CloudM", "cli_login")
        self.assertNotIn("ModuleNotFoundError", p.stdout + p.stderr)
        self.assertNotIn("eyJ", p.stdout + p.stderr)


if __name__ == "__main__":
    unittest.main()
