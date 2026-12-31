"""Every function the ToolBox registers can be found, whatever way it was registered, and really runs."""
import json
import unittest

from toolboxv2.tb_core.localUI import catalog as C
from toolboxv2.tests.test_localui.test_ui_more import Browser

WAYS = '''"""Alle Wege, eine Funktion anzumelden."""
from toolboxv2 import MainTool, get_app
from toolboxv2.utils.system.types import RequestData

Name = "Wege"
version = "0.0.1"
export = get_app("Wege.Export").tb
ready = export(mod_name=Name, version=version, test=False)


@ready
def prepared(text: str = "a"):
    """Vorbereiteter Decorator."""
    return text * 2


@export("positional", mod_name=Name)
def _named():
    return "p"


@export(name="ownerless", test=False)
def _ownerless():
    return "o"


@export(mod_name=Name, test_only=True)
def only_in_tests():
    return 1


@export(mod_name=Name, api=True, request_as_kwarg=True)
def maybe(request: RequestData | None = None, n: int = 1):
    return request.data if request else n


@export(mod_name=Name, api=True, request_as_kwarg=True)
def careless(request: RequestData | None = None):
    return request.data


@export(mod_name=Name, websocket_handler="w")
def socket():
    return {}


@export(mod_name=Name, exit_f=True)
def leave():
    return None


class Tools(MainTool):
    def __init__(self, app=None):
        self.name = Name
        self.version = version
        self.count = 5
        self.tools = {"all": [["counted", "zaehlt"]], "name": Name, "counted": self.counted}
        MainTool.__init__(self, load=lambda: None, v=version, tool=self.tools, name=Name)

    def counted(self, plus: int = 0):
        """Alte Schreibweise."""
        return self.count + plus
'''
# get_app registers these for every mod, nobody calls them
INNER = {"on_exit", "on_close", "on_start", "on_startup"}


class EveryWayTest(Browser):

    @classmethod
    def prepare(cls):
        cls.home.mod("Wege", WAYS)

    def test_every_way_runs(self):
        for name, args, value in (("prepared", {"text": "ab"}, "abab"), ("positional", {}, "p"), ("ownerless", {}, "o"),
                                  ("maybe", {"n": 3}, 3), ("counted", {"plus": 2}, 7)):
            with self.subTest(name):
                self.assertTrue(self.ui.item("function", f"Wege.{name}")["callable"])
                run = self.ui.run("function", f"Wege.{name}", **args)
                self.assertEqual(("ok", value), (run["status"], run["output"]["value"]))

    def test_what_nobody_can_start_says_why(self):
        for name, word in (("socket", "WebSocket"), ("leave", "Beenden")):
            with self.subTest(name):
                item = self.ui.item("function", f"Wege.{name}")
                self.assertFalse(item["callable"])
                self.assertIn(word, item["reason"])
        self.assertNotIn("Wege.only_in_tests", [i["name"] for i in self.ui.get("catalog")["items"]])

    def test_add_step_lists_all_of_them(self):
        self.ui.post("flow/save", name="liste", title="Liste", blocks=[{"id": "a", "type": "value", "value": 1}])
        page = self.page("flows")
        page.locator("#flows aside.left input[type=search]").fill("liste")
        page.locator("#flows [data-kind=flow][data-name=liste]").click()
        page.locator("#flows .gap.end .add").last.click()
        options, box = page.locator("#blockliste"), page.get_by_role("combobox", name="Block suchen")
        names = set(options.locator("[role=option] > span:first-child").all_inner_texts())
        free = {i["name"] for i in self.ui.get("catalog")["items"] if i["kind"] == "function" and i["callable"]}
        self.assertGreater(len(free), 100)
        self.assertEqual(set(), free - names)
        box.fill("wege.socket")
        options.locator(".item:disabled", has_text="WebSocket").wait_for()
        box.fill("wege.counted")
        box.press("Enter")
        page.locator("#flows .block", has_text="Wege.counted").wait_for()


class PackageTest(Browser):
    """The mods of the package, compared with what the ToolBox itself holds after loading them."""
    MODS = ("CodeVerification", "MinimalHtml", "ProcessManager", "SocketManager", "DB", "FileWidget", "welcome", "cli_functions", "IsaaLoop")

    def test_nothing_that_is_registered_is_missing(self):
        got = self.home.python(f'''
from toolboxv2 import get_app
app = get_app(name="probe")
for m in {self.MODS!r}:
    app.get_mod(m)
out({{m: [n for n, d in app.functions[m].items() if isinstance(d, dict) and d.get("func")] for m in {self.MODS!r}}})''')
        self.assertEqual(set(self.MODS), set(got), got)
        known = {i["name"] for i in self.ui.get("catalog")["items"] if i["kind"] == "function"}
        for mod, names in got.items():
            self.assertTrue(names, mod)
            self.assertEqual(set(), {f"{mod}.{n}" for n in names if n not in INNER} - known)

    def test_package_functions_run(self):
        run = self.ui.run("function", "MinimalHtml.add_group", command="gruppe")
        self.assertEqual("ok", run["status"], json.dumps(run)[:600])
        # registered by a file that only the call itself loads
        run = self.ui.run("function", "CloudM.DashboardAPI.render_user_dashboard")
        self.assertEqual("ok", run["status"], json.dumps(run)[:600])
        run = self.ui.run("function", "MinimalHtml.Version")
        self.assertEqual("ok", run["status"], json.dumps(run)[:600])


class PureTest(unittest.TestCase):

    def test_the_package_is_read_without_errors(self):
        self.assertEqual([], C.load()["errors"])


if __name__ == "__main__":
    unittest.main()
