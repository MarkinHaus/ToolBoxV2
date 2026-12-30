"""The page of the loop in German and English (spec S40). Python texts: test_localui/test_language.py."""
import json
import re
import sys
import unittest
from pathlib import Path

PKG = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PKG / "tests/test_localui"))
from test_language import GERMAN, places, template                       # noqa: E402

from toolboxv2.mods.IsaaLoop.web import PAGE, render                     # noqa: E402

CODE = (PAGE / "index.html").read_text(encoding="utf-8")
STATES = {"läuft"}                                      # keys that the program sends


class Language(unittest.TestCase):
    en = json.loads((PAGE / "en.json").read_text(encoding="utf-8"))

    def test_every_text_is_translated_and_nothing_is_left_over(self):
        used = {t for t in re.findall(r"\{\{(.+?)\}\}", CODE) if not t.isupper()}
        used |= {template(CODE, m.end())[0] for m in re.finditer(r"(?<![\w`$])T`", CODE)}
        self.assertGreater(len(used), 60)
        self.assertEqual((set(), set()), (used - set(self.en), set(self.en) - used))

    def test_the_english_is_english_with_the_same_values(self):
        self.assertEqual([], [v for v in self.en.values() if GERMAN.search(v)])
        for de, en in self.en.items():
            self.assertEqual(places(de), places(en), de)

    def test_no_german_outside(self):
        code = re.sub(r"(?m)^\s*//.*$|\s// .*$|\{\{.+?\}\}", "", CODE)
        script = "\n".join(re.findall(r"(?s)<script>(.*?)</script>", code))
        rest = re.findall(r'"((?:[^"\\\n]|\\.)*)"', script)
        rest += re.findall(r">([^<>{}]+)<", re.sub(r"(?s)<(script|style)>.*?</\1>|<title>.*?</title>", "", code))
        self.assertEqual([], [t for t in rest if GERMAN.search(t) and t not in STATES])

    def test_the_page_comes_in_the_chosen_language(self):
        from toolboxv2.tb_core import lang
        self.addCleanup(lang.use, None)
        for name, word in (("de", "Läufe"), ("en", "Runs")):
            lang.use(name)
            page = render()
            self.assertIn(f"<h2>{word}</h2>", page)
            self.assertIn(f'lang="{name}"', page)
            self.assertNotRegex(page, r"\{\{\w")


if __name__ == "__main__":
    unittest.main()
