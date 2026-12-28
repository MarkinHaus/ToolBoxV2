"""Language of web interface and CLI (manifest: app.language): every text has an English one, both sides switch."""
import ast
import functools
import json
import os
import re
import string
import tempfile
import unittest
from html.parser import HTMLParser
from pathlib import Path
from unittest.mock import patch

from toolboxv2 import tb_manifest
from toolboxv2.tb_core import lang
from toolboxv2.utils.system.profile import PROFILES

CORE = Path(lang.__file__).parents[1]
STATIC = CORE / "localUI" / "static"
GERMAN = re.compile(r"[äöüßÄÖÜ„]|\b(und|oder|der|die|das|den|ein|eine|kein|keine|ist|sind|nicht|nichts|wird|mit|für|von|zum|"
                    r"zur|nach|noch|alle|neu|gibt|fehlt|läuft|Fehler|Ablauf|Schritt|Befehl|Dienste?|Datei|Wert|Zustand|"
                    r"Funktion(en)?|Daten|Geräte?|Gruppen?|Dieser?|Name:? nur|\w+ungen?)\b")


SETUP = CORE.parent / "web" / "installer" / "index.html"        # also in the desktop app, so it holds its own texts
USES_IT = re.compile(r"(?m)^\s*from (toolboxv2\.tb_core|\.+)(\.?lang)? import .*\b(T|N_|lang)\b")


@functools.cache
def sources():
    """All of tb_core and every other file that takes its texts from tb_core.lang: new ones join on their own."""
    out = []
    for p in sorted(CORE.parent.rglob("*.py")):
        if not {"tests", "node_modules", "simple-core"} & set(p.relative_to(CORE.parent).parts) and p.parent != CORE / "lang":
            if CORE in p.parents or "tb_core" in (code := p.read_text(encoding="utf-8", errors="replace")) and USES_IT.search(code):
                out.append(p)
    return out


def python_texts():
    """{text: place} of every T("…") and N_("…")."""
    out = {}
    for p in sources():
        for n in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ("T", "N_") \
                    and isinstance(n.args[0], ast.Constant):
                out[n.args[0].value] = f"{p.name}:{n.lineno}"
    for p in STATIC.glob("*.html"):
        out.update(dict.fromkeys(re.findall(r"\{\{(.+?)\}\}", p.read_text(encoding="utf-8")), p.name))
    return {**out, **{d: "profile.py" for _, d in PROFILES.values()}}


def template(code, at):
    """(key, end) of the template literal whose text starts at `at`; ${…} may hold further ones."""
    key, n = "", 0
    while code[at] != "`":
        if code[at] == "\\":
            key, at = key + {"n": "\n"}.get(code[at + 1], code[at + 1]), at + 2
        elif code.startswith("${", at):
            key, n, at, depth = key + f"{{{n}}}", n + 1, at + 2, 1
            while depth:
                if code[at] == "`":
                    at = template(code, at + 1)[1]
                depth += {"{": 1, "}": -1}.get(code[at], 0)
                at += 1
        else:
            key, at = key + code[at], at + 1
    return key, at


def web_texts(files=None):
    out = {}
    for p in files or sorted(STATIC.glob("*.js")):
        code = p.read_text(encoding="utf-8")
        for m in re.finditer(r"(?<![\w`$])T`", code):
            if p.name != "text.js":
                out[template(code, m.end())[0]] = f"{p.name}:{code.count(chr(10), 0, m.start()) + 1}"
    return out


class Texts(HTMLParser):
    """Texts of a page: `marked` with data-t, `plain` without; `english` is the catalog inside the setup page."""

    def __init__(self, path):
        super().__init__()
        self.marked, self.plain, self.english, self.inside = set(), [], "", ({}, "")
        self.feed(path.read_text(encoding="utf-8"))

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        self.inside = attrs, tag
        shown = [attrs[a] for a in ("title", "placeholder", "aria-label") if attrs.get(a)]
        self.marked.update(shown) if "data-t" in attrs else self.plain.extend(shown)

    def handle_endtag(self, tag):
        self.inside = {}, ""

    def handle_data(self, data):
        attrs, tag = self.inside
        if attrs.get("id") == "en":
            self.english += data
        elif data.strip() and tag not in ("script", "style"):
            self.marked.add(data) if "data-t" in attrs else self.plain.append(data.strip())


def places(text):
    return sorted(x[1] for x in string.Formatter().parse(text) if x[1]) if re.search(r"\{\d", text) else []


class English(unittest.TestCase):
    en = json.loads((CORE / "lang" / "en.json").read_text(encoding="utf-8"))

    def test_every_text_is_translated_and_nothing_is_left_over(self):
        for part, used in (("python", python_texts()), ("web", web_texts())):
            with self.subTest(part):
                self.assertGreater(len(used), 400)
                self.assertEqual({k: v for k, v in used.items() if k not in self.en[part]}, {})
                self.assertEqual(set(self.en[part]) - set(used), set())

    def test_same_values_in_both_languages(self):
        for part in self.en.values():
            for de, en in part.items():
                self.assertEqual(sorted(places(de)), sorted(places(en)), de)

    def test_the_english_text_is_english(self):
        self.assertEqual([en for part in self.en.values() for en in part.values() if GERMAN.search(en)], [])

    def test_pages_outside_of_tb_core_are_checked_too(self):
        self.assertIn("account_page.py", [p.name for p in sources()])
        self.assertIn("help.py", [p.name for p in sources()])

    def test_setup_page_holds_all_its_english_texts(self):
        page = Texts(SETUP)
        en = json.loads(page.english)
        self.assertEqual(set(en), page.marked | set(web_texts([SETUP])))
        self.assertGreater(len(en), 30)
        self.assertEqual([v for v in en.values() if GERMAN.search(v)], [])
        for de, text in en.items():
            self.assertEqual(sorted(places(de)), sorted(places(text)), de)
        same = {k: v for k, v in {**self.en["web"], **self.en["python"]}.items() if k in en}
        for _, d in PROFILES.values():
            self.assertEqual(en[d], same[d], "one text for the profile in the browser and in the terminal")

    def test_no_german_text_in_a_page_without_translation(self):
        for p in (SETUP, *STATIC.glob("*.html")):
            left = [re.sub(r"\{\{.+?\}\}", "", t) for t in Texts(p).plain]
            self.assertEqual([t for t in left if GERMAN.search(t)], [], p.name)

    def test_no_german_text_outside_of_the_catalog(self):
        """A new text without T() is found here."""
        left = []
        for p in sources():
            tree = ast.parse(p.read_text(encoding="utf-8"))
            docs = {id(n.body[0].value) for n in ast.walk(tree) if isinstance(
                n, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and n.body and isinstance(n.body[0], ast.Expr)}
            known = {id(c) for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                     and n.func.id in ("T", "N_") for c in ast.walk(n.args[0])}
            left += [f"{p.name}:{n.lineno} {n.value[:60]!r}" for n in ast.walk(tree)
                     if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs | known
                     and GERMAN.search(n.value) and not re.search(r"\(\?|\|\w+\||\[\^|^\^", n.value)]     # patterns
        for p in (*STATIC.glob("*.js"), SETUP):
            code = re.sub(r"(?m)^\s*(//|/?\*).*$|\s// .*$", "", p.read_text(encoding="utf-8"))
            left += [f"{p.name} {m}" for m in re.findall(r"'((?:[^'\\\n]|\\.)*)'", code) if GERMAN.search(m) and len(m) < 200]
            at = 0
            while (at := code.find("`", at)) >= 0:
                text, end = template(code, at + 1)
                if code[at - 1] != "T" and GERMAN.search(re.sub(r"\{\d+\}", "", text)):
                    left.append(f"{p.name} {text[:60]}")
                at = end + 1
        self.assertEqual([x for x in left if not x.startswith(ALLOWED)], [])


# id of a step; the way back to German on the English first start
ALLOWED = ("focus.py:26 'alle'", "focus.py:41 'alle'", "setup.py:54 'Deutsch?")


class Switch(unittest.TestCase):
    def setUp(self):
        self.home = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.home.cleanup)
        p = patch.dict(os.environ, {"TB_HOME": self.home.name})
        p.start()
        self.addCleanup(p.stop)
        self.addCleanup(lang.use, None)
        self.file = tb_manifest.manifest_file()
        self.assertTrue(str(self.file).startswith(self.home.name))
        tb_manifest.save_manifest(tb_manifest.schema.TBManifest(), self.file)

    def test_german_without_the_key(self):
        self.assertEqual(lang.language(), "de")
        self.assertEqual(lang.T("{0} fehlt", "x"), "x fehlt")

    def test_a_change_works_at_once(self):
        tb_manifest.set_values({"app.language": "en"})
        self.assertEqual(lang.T("{0} fehlt", "x"), "x is missing")
        tb_manifest.set_values({"app.language": "de"})
        self.assertEqual(lang.T("{0} fehlt", "x"), "x fehlt")

    def test_only_known_languages(self):
        with self.assertRaises(tb_manifest.ManifestError):
            tb_manifest.set_values({"app.language": "fr"})
        self.assertEqual(lang.language(), "de")

    def test_a_broken_manifest_does_not_stop_the_texts(self):
        self.file.write_text("app: [", encoding="utf-8")
        self.assertEqual(lang.T("{0} fehlt", "x"), "x fehlt")

    def test_values_are_never_read_as_a_pattern(self):
        self.assertEqual(lang.T("{0} fehlt", "{0.__class__}"), "{0.__class__} fehlt")

    def test_cached_reasons_follow_the_language(self):
        from toolboxv2.tb_core.localUI import catalog
        flow = Path(self.home.name) / "terminal_flow.py"
        flow.write_text('NAME = "x"\nasync def run(app, args_sto, **kw):\n    input("?")\n', encoding="utf-8")
        text = lambda: catalog._cached(flow, "t", lambda _: lang.T("Braucht ein Terminal"))
        self.assertEqual(text(), "Braucht ein Terminal")
        tb_manifest.set_values({"app.language": "en"})
        self.assertEqual(text(), "Needs a terminal")

    def test_first_start_in_english(self):
        from toolboxv2.tb_core.localCLI import setup
        self.file.unlink()
        said, answers = [], iter(["en", "2", "", "n"])
        with patch("builtins.input", lambda prompt="": said.append(prompt) or next(answers)), \
                patch.object(setup, "c_print", lambda *a, **k: said.append(str(a[0]))), \
                patch.object(setup, "print_status", lambda text, *a: said.append(text)):
            out = setup.ask()
        self.assertEqual((out["profile"], lang.language()), ("server", "en"))
        self.assertIn("English? Type en", said)
        self.assertIn("What do you use the ToolBox for?", "\n".join(said))
        self.assertNotRegex("\n".join(said[said.index("Deutsch? Gib de ein") + 1:]), GERMAN)


if __name__ == "__main__":
    unittest.main()
