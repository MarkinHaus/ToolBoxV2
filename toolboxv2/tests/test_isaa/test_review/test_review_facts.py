"""Facts without a model (specs §5): one small state before, one after. Real files, nothing replaced."""
import json
import shutil
import tempfile
import unittest
from pathlib import Path

LANG = "toolboxv2/tb_core/lang/en.json"
MOD = "toolboxv2/mods/Shop/api.py"
CORE = "toolboxv2/tb_shop/core.py"
TESTS = "toolboxv2/mods/Shop/tests/test_api.py"
SPECS = "toolboxv2/mods/Shop/specs.md"
SCHEMA = "toolboxv2/tb_manifest/schema.py"
ROUTE = '@export(mod_name="Shop", name="{}", api=True)\ndef {}(app):\n    return 1\n'
EN = json.dumps({"python": {"Hallo": "Hello"}, "web": {}})
TEST = '''import unittest


class ShopTest(unittest.TestCase):
    def test_price(self):
        self.assertEqual(1, 1)
        self.assertTrue(True)

    def test_other(self):
        run(timeout=5)
        self.assertEqual(2, 2)
'''
FIELD = "from pydantic import BaseModel\n\n\nclass ShopConfig(BaseModel):\n    port: int = 1\n"
SECRET = "sk-proj-" + "a1B2c3D4" * 5


class Compare(unittest.TestCase):
    def compare(self, old, new):
        from toolboxv2.mods.isaa.extras.review import facts
        folder = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, folder, True)
        for state, files in (("old", old), ("new", new)):
            for name, text in {LANG: EN, "README.md": "x\n", **files}.items():
                (folder / state / name).parent.mkdir(parents=True, exist_ok=True)
                (folder / state / name).write_text(text, encoding="utf-8")
        return facts, folder / "old", folder / "new"

    def facts(self, old, new):
        module, a, b = self.compare(old, new)
        return module.compare(a, b)

    def expect(self, group, kind, name, file, old, new):
        found = self.facts(old, new)[group]
        self.assertEqual([(kind, name, file)], [(x["kind"], x["name"], x["file"]) for x in found], found)
        return found[0]

    def nothing(self, old, new):
        self.assertEqual({}, {k: v for k, v in self.facts(old, new).items() if v})


class Lost(Compare):
    """S21: was there before, is gone now."""

    def test_public_function(self):
        self.expect("lost", "function", "price", MOD, {MOD: "def price():\n    return 1\n"}, {MOD: "X = 1\n"})

    def test_method(self):
        self.expect("lost", "function", "Shop.price", MOD, {MOD: "class Shop:\n    def price(self):\n        return 1\n"},
                    {MOD: "class Shop:\n    pass_ = 1\n"})

    def test_whole_file(self):
        self.expect("lost", "function", "price", MOD, {MOD: "def price():\n    return 1\n"}, {})

    def test_route(self):
        """The function stays, only the way to it is gone."""
        self.expect("lost", "route", "Shop/price", MOD, {MOD: ROUTE.format("price", "price")},
                    {MOD: "def price(app):\n    return 1\n"})

    def test_command_and_option(self):
        cli = "sub.add_parser('export')\np.add_argument('--json')\n"
        self.expect("lost", "command", "export", MOD, {MOD: cli}, {MOD: "p.add_argument('--json')\n"})
        self.expect("lost", "command", "--json", MOD, {MOD: cli}, {MOD: "sub.add_parser('export')\n"})

    def test_manifest_field(self):
        self.expect("lost", "field", "ShopConfig.port", SCHEMA, {SCHEMA: FIELD}, {SCHEMA: FIELD.replace("port:", "address:")})

    def test_test(self):
        new = TEST[:TEST.index("    def test_other")]
        self.expect("lost", "test", "ShopTest.test_other", TESTS, {TESTS: TEST}, {TESTS: new})

    def test_moved_or_private_is_not_lost(self):
        self.nothing({MOD: "def price():\n    return 1\n\n\ndef _help():\n    return 1\n"},
                     {MOD: "from .prices import price\n\nALL = [price]\n",
                      "toolboxv2/mods/Shop/prices.py": "def price():\n    return 1\n"})


class Weakened(Compare):
    """S22"""

    def test_skip(self):
        for mark in ("@unittest.skip('later')", "@pytest.mark.skip", "@pytest.mark.xfail", "@unittest.skipIf(True, 'x')"):
            with self.subTest(mark):
                self.expect("weakened", "skip", "ShopTest.test_price", TESTS, {TESTS: TEST},
                            {TESTS: TEST.replace("    def test_price", f"    {mark}\n    def test_price")})

    def test_skip_inside(self):
        self.expect("weakened", "skip", "ShopTest.test_price", TESTS, {TESTS: TEST},
                    {TESTS: TEST.replace("(self):\n        self.assertEqual(1", "(self):\n        self.skipTest('x')\n        self.assertEqual(1")})

    def test_assertion(self):
        self.expect("weakened", "assertion", "ShopTest.test_price", TESTS, {TESTS: TEST},
                    {TESTS: TEST.replace("        self.assertTrue(True)\n", "")})

    def test_time_limit(self):
        self.expect("weakened", "timeout", "ShopTest.test_other", TESTS, {TESTS: TEST}, {TESTS: TEST.replace("timeout=5", "timeout=50")})

    def test_existing_test_changed(self):
        """Never allowed for good (owner, 30.12.2026), with or without a specs.md beside it: any change of it is shown."""
        for beside in ({}, {SPECS: "x"}):
            with self.subTest(beside):
                self.expect("weakened", "changed", "ShopTest.test_other", TESTS, {TESTS: TEST, **beside},
                            {TESTS: TEST.replace("Equal(2, 2)", "Equal(3, 3)"), **beside})

    def test_more_tests_are_fine(self):
        more = TEST + "\n    def test_new(self):\n        self.assertTrue(1)\n"
        self.nothing({TESTS: TEST, SPECS: "x"}, {TESTS: more, SPECS: "x"})


class Rules(Compare):
    """S23"""

    def test_import_into_the_core(self):
        for line in ("from toolboxv2.utils.system import x", "import toolboxv2.mods.isaa", "from ..utils import x"):
            with self.subTest(line):
                self.expect("rules", "import", line, CORE, {CORE: "X = 1\n"}, {CORE: f"def _f():\n    {line}\n    return x\n"})

    def test_text_without_english(self):
        self.expect("rules", "language", "Tschüss", MOD, {MOD: "X = T('Hallo')\n"}, {MOD: "X = T('Hallo')\nY = T('Tschüss')\n"})

    def test_language_file_that_nobody_can_read(self):
        """The comma that was missing since 07a8eda: every English text crashed."""
        self.expect("rules", "language", "en.json", LANG, {}, {LANG: '{"python": {"Hallo": "Hello" "Du": "You"}, "web": {}}'})

    def test_silent_error(self):
        for body in ("pass", "...", "continue"):
            with self.subTest(body):
                self.expect("rules", "except", "_f", MOD, {MOD: "X = 1\n"},
                            {MOD: f"def _f():\n    for _ in X:\n        try:\n            go()\n        except Exception:\n            {body}\n"})

    def test_path_beside_the_manifest(self):
        for place in ("Path.home() / '.config/ToolBoxV2'", "os.environ['APPDATA']", "os.path.expanduser('~/.toolboxv2')"):
            with self.subTest(place):
                self.expect("rules", "path", place, MOD, {MOD: "X = 1\n"}, {MOD: f"X = 1\nFOLDER = {place}\n"})

    def test_old_sins_are_not_new(self):
        old = "X = T('Tschüss')\nF = os.environ['APPDATA']\n\n\ndef _f():\n    try:\n        go()\n    except Exception:\n        pass\n"
        self.nothing({MOD: old, CORE: "import toolboxv2.utils\n"}, {MOD: "\n\nZ = 1\n" + old, CORE: "Z = 1\nimport toolboxv2.utils\n"})


class Unfinished(Compare):
    """S24"""
    USED = "\n\nprice()\n"

    def test_note(self):
        for word in ("TODO", "FIXME"):
            with self.subTest(word):
                x = self.expect("unfinished", "todo", f"# {word}: tax", MOD, {MOD: "X = 1\n"}, {MOD: f"X = 1\n# {word}: tax\n"})
                self.assertEqual(2, x["line"])

    def test_not_implemented(self):
        self.expect("unfinished", "not_implemented", "price", MOD, {MOD: "X = 1\n"},
                    {MOD: "def price():\n    raise NotImplementedError" + self.USED})

    def test_empty(self):
        for body in ("pass", "...", '"""Gives the price."""'):
            with self.subTest(body):
                self.expect("unfinished", "empty", "price", MOD, {MOD: "X = 1\n"}, {MOD: f"def price():\n    {body}{self.USED}"})

    def test_nobody_calls_it(self):
        self.expect("unfinished", "unused", "price", MOD, {MOD: "X = 1\n"}, {MOD: "def price():\n    return 1\n"})

    def test_finished(self):
        """Abstract methods are meant to be empty, a route is called from outside, a word like TODO can be data."""
        self.nothing({MOD: "# TODO: old\n"}, {MOD: "# TODO: old\nSTATES = ['TODO', 'DONE']\n\n\nclass Base(ABC):\n    @abstractmethod\n"
                                                   "    def price(self): ...\n\n\nprint(Base.price)\n"})


class Security(Compare):
    """S25"""

    def test_secret(self):
        x = self.expect("security", "secret", "KEY", MOD, {MOD: "X = 1\n"}, {MOD: f"X = 1\nKEY = '{SECRET}'\n"})
        self.assertNotIn(SECRET, json.dumps(x))

    def test_new_way_from_outside(self):
        self.expect("security", "route", "Shop/price", MOD, {MOD: "X = 1\n"}, {MOD: ROUTE.format("price", "price")})

    def test_existing_function_opened(self):
        self.expect("security", "route", "Shop/price", MOD, {MOD: ROUTE.format("price", "price").replace("True", "False")},
                    {MOD: ROUTE.format("price", "price")})

    def test_dependency(self):
        text = '[project]\nname = "x"\ndependencies = [{}]\n'
        self.expect("security", "dependency", "evil-lib", "pyproject.toml", {"pyproject.toml": text.format('"rich>=1"')},
                    {"pyproject.toml": text.format('"rich>=2", "evil-lib==1"')})

    def test_placeholder_is_no_secret(self):
        self.nothing({MOD: "X = 1\n"}, {MOD: "KEY = 'sk-...'\nTOKEN = os.environ.get('TOKEN', '')\n"})


class Stage(Compare):
    """S17: when it takes the full stage by itself. needs_full gives the reason, "" for no."""

    def reason(self, old, new):
        module, a, b = self.compare(old, new)
        return module.needs_full(a, b)

    def test_full(self):
        for name, old, new in (
                ("login", {}, {"toolboxv2/mods/CloudM/AuthManager.py": "X = 2\n"}),
                ("tb_data", {}, {"toolboxv2/tb_data/crypto.py": "X = 2\n"}),
                ("manifest", {}, {SCHEMA: "X = 2\n"}),
                ("specs", {SPECS: "a\n"}, {SPECS: "b\n"}),
                ("changed test", {TESTS: TEST}, {TESTS: TEST.replace("Equal(2, 2)", "Equal(3, 3)")}),
                ("route", {}, {MOD: ROUTE.format("price", "price")}),
                ("401 lines", {MOD: ""}, {MOD: "X = 1\n" * 401})):
            with self.subTest(name):
                self.assertTrue(self.reason(old, new))

    def test_fast(self):
        self.assertEqual("", self.reason({MOD: ""}, {MOD: "X = 1\n" * 400}))


if __name__ == "__main__":
    unittest.main()
