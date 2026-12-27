"""Functions that read a web request run without the web. Who asks comes from the session, never from a flow."""
import json
import unittest
from pathlib import Path

from toolboxv2.tb_core.localUI import blocks as B
from toolboxv2.tb_core.localUI import webrequest as W
from toolboxv2.tb_core.localUI.tests._helpers import UICase, ref, v
from toolboxv2.tests.test_localui.test_ui_more import Browser

ASKS = '''"""Liest Anfragen."""
from toolboxv2 import get_app
from toolboxv2.utils.system.types import RequestData

Name = "Fragt"
version = "0.0.1"
export = get_app("Fragt.Export").tb


@export(mod_name=Name, api=True, request_as_kwarg=True)
async def echo(app, request: RequestData, extra: str = "-"):
    """Zeigt, was ankommt."""
    return {"method": request.method, "path": request.path, "query": request.query_params, "form": request.form_data,
            "body": request.body, "data": request.data, "agent": request.headers.user_agent, "extra": extra}


@export(mod_name=Name, request_as_kwarg=True)
def whoami(request: RequestData = None):
    s = request.session
    return [s.user_name, int(s.level), s.anonymous, s.valid, s.is_authenticated]


@export(mod_name=Name, request_as_kwarg=True)
def maybe(request: RequestData = None):
    return "ohne" if request is None else request.query_params["n"]


@export(mod_name=Name, level=1, request_as_kwarg=True)
def members(request: RequestData):
    return request.session.user_name


@export(mod_name=Name, level=-1, request_as_kwarg=True)
def everybody(request: RequestData):
    return "ja"
'''
GUEST = ["anonymous", 0, True, False, False]


class PureTest(unittest.TestCase):

    def test_only_what_is_sent_can_be_described(self):
        self.assertEqual({"query": {"a": 1}}, W.check({"query": {"a": 1}, "path": "", "body": None}))
        for bad in ([], {"session": {"level": -1}}, {"user_name": "eva"}, {"query": "a=1"}, {"method": 1}):
            with self.subTest(bad), self.assertRaises(ValueError):
                W.check(bad)

    def test_a_guest_never_has_the_level_of_an_admin(self):
        s = W.build(None, None, "/api/M/f").session
        self.assertEqual((0, True, False), (s.level, s.anonymous, s.valid))
        self.assertIsNone(W.person(s))

    def test_level_is_the_rule_of_the_server(self):
        for level, who, ok in ((0, None, True), (1, None, False), (1, {"level": 0}, False), (1, {"level": 1}, True),
                               (2, {"level": 1}, False), (2, {"level": -1}, True)):
            with self.subTest(level=level, who=who):
                self.assertIs(ok, W.allowed(level, who))

    def test_block_is_checked(self):
        self.assertEqual([], B.validate([{"id": "r", "type": "request", "args": {"query": v({"a": 1})}}]))
        self.assertEqual("r", B.validate([{"id": "r", "type": "request", "args": {"session": v({})}}])[0]["block"])


class RunTest(UICase):

    @classmethod
    def prepare(cls):
        cls.home.mod("Fragt", ASKS)

    def value(self, name, **args):
        r = self.ui.run("function", "Fragt." + name, **args)
        self.assertEqual("ok", r["status"], r["error"])
        return r["output"]["value"]

    def test_runs_without_any_request(self):
        got = self.value("echo", extra="x")
        self.assertEqual(("GET", "/api/Fragt/echo", {}, None, "x"), tuple(got[k] for k in ("method", "path", "query", "body", "extra")))
        self.assertEqual("ohne", self.value("maybe"), "its own fallback stays in charge")
        self.assertEqual("ja", self.value("everybody"))

    def test_described_request_arrives(self):
        got = self.value("echo", request='{"query": {"n": 1}, "body": {"a": 2}, "headers": {"user-agent": "ich"}}')
        self.assertEqual(("POST", {"n": 1}, {"a": 2}, {"a": 2}, "ich"), tuple(got[k] for k in ("method", "query", "body", "data", "agent")))
        self.assertEqual({"feld": "w"}, self.value("echo", request={"form": {"feld": "w"}})["data"])

    def test_nobody_can_pretend_to_be_somebody(self):
        self.assertEqual(GUEST, self.value("whoami"))
        r = self.ui.run("function", "Fragt.whoami", request={"session": {"level": -1, "user_name": "root"}})
        self.assertEqual("error", r["status"])
        status, body = self.ui.http("POST", "/api/local/run", {"kind": "function", "name": "Fragt.whoami", "args": {},
                                                               "who": {"user_id": "u", "user_name": "root", "level": -1}})
        self.assertEqual(200, status, body)
        self.assertEqual(GUEST, self.ui.wait(body["run_id"])["output"]["value"])

    def test_explicit_level_needs_a_sign_in(self):
        self.assertEqual({"needed": True, "level": 1}, self.ui.item("function", "Fragt.members")["request"])
        r = self.ui.run("function", "Fragt.members")
        self.assertEqual("error", r["status"])
        self.assertIn("Anmeldung", r["error"])

    def test_flow_with_a_request_step_also_in_the_terminal(self):
        self.ui.post("flow/save", name="anfrage", title="Anfrage", blocks=[
            {"id": "n", "type": "value", "value": {"n": "sieben"}},
            {"id": "r", "type": "request", "args": {"query": ref("n")}},
            {"id": "a", "type": "function", "target": "Fragt.echo", "args": {}},
            {"id": "f", "type": "function", "target": "Fragt.maybe", "args": {"request": ref("r")}},
            {"id": "o", "type": "output", "format": "text", "content": ref("f")}])
        self.assertEqual("sieben", self.ui.run("flow", "anfrage")["output"]["value"])
        p = self.home.tb("-m", "anfrage")
        self.assertIn("sieben", p.stdout, p.stderr)

    def test_icon(self):
        page = self.ui.raw("GET", "/")[2].decode()
        self.assertIn('rel="icon" href="/localui/favicon.ico"', page)
        for path in ("/localui/favicon.ico", "/favicon.ico"):
            status, _, body = self.ui.raw("GET", path)
            self.assertEqual((200, bytes((0, 0, 1, 0))), (status, body[:4]), path)


class SignedInTest(UICase):

    @classmethod
    def prepare(cls):
        cls.home.mod("Fragt", ASKS)
        data = cls.home.python("from toolboxv2 import get_app\nout(str(get_app('localUI').data_dir))")
        Path(data).mkdir(parents=True, exist_ok=True)
        (Path(data) / "device_owner.json").write_text(json.dumps({"user_id": "u1", "username": "eva"}), encoding="utf-8")

    def test_the_real_person_is_in_the_request(self):
        self.assertEqual("eva", self.ui.run("function", "Fragt.members")["output"]["value"])
        self.assertEqual(["eva", -1, False, True, True], self.ui.run("function", "Fragt.whoami")["output"]["value"])
        self.ui.post("flow/save", name="wer", title="", blocks=[{"id": "a", "type": "function", "target": "Fragt.members", "args": {}}])
        self.assertEqual("eva", self.ui.run("flow", "wer")["output"]["value"])


class PageTest(Browser):

    @classmethod
    def prepare(cls):
        cls.home.mod("Fragt", ASKS)

    def test_build_a_request_and_connect_it(self):
        self.ui.post("flow/save", name="bau", title="Bau", blocks=[{"id": "a", "type": "value", "value": 1}])
        page = self.page("flows")
        page.locator("#flows aside.left input[type=search]").fill("bau")
        page.locator("#flows [data-kind=flow][data-name=bau]").click()

        def add(text):
            page.locator("#flows .gap.end .add").last.click()
            box = page.get_by_role("combobox", name="Block suchen")
            box.fill(text)
            box.press("Enter")
        add("Web-Anfrage")
        side = page.locator("aside.right")
        side.locator("[data-param=query]").fill('{"n": "acht"}')
        add("fragt.maybe")
        side.get_by_label("Quelle für request").select_option(label="Web-Anfrage · Ergebnis")
        page.get_by_role("button", name="Ausführen").click()
        side.get_by_text("acht").first.wait_for()
        self.assertEqual({"n": "acht"}, self.ui.get("flow?name=bau")["blocks"][1]["args"]["query"]["value"])


if __name__ == "__main__":
    unittest.main()
