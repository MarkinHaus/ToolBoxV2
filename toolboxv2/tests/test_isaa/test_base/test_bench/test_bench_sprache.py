"""Die Seiten des Bench auf Deutsch und Englisch (Spec G26). Python-Texte prueft test_localui/test_language.py."""
import json
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[3] / "test_localui"))
from test_language import GERMAN, places, template  # noqa: E402

from toolboxv2.mods.isaa.base.bench.dashboard import WEB, render  # noqa: E402

SEITEN = ("index.html", "dashboard.html", "common.js")


def texte() -> set[str]:
    out = set()
    for name in SEITEN:
        code = (WEB / name).read_text(encoding="utf-8")
        out |= {t for t in re.findall(r"\{\{(.+?)\}\}", code) if not t.isupper()}
        out |= {template(code, m.end())[0] for m in re.finditer(r"(?<![\w`$])T`", code)}
    return out


class SpracheTest(unittest.TestCase):
    en = json.loads((WEB / "en.json").read_text(encoding="utf-8"))

    def test_jeder_text_ist_uebersetzt_und_keiner_uebrig(self):
        self.assertGreater(len(texte()), 40)
        self.assertEqual(texte(), set(self.en))

    def test_jedes_verhalten_hat_seinen_text_auf_der_seite(self):
        from toolboxv2.mods.isaa.base.bench.core import BEHAVIORS
        karte = re.search(r"(?s)const BEHAVIOR = \{(.*?)\};", (WEB / "common.js").read_text(encoding="utf-8"))[1]
        self.assertEqual({k: str(v) for k, v in BEHAVIORS.items()}, dict(re.findall(r'(\w+): \["\w+", "\S+", T`(.+?)`\]', karte)))

    def test_englisch_ist_englisch_mit_denselben_werten(self):
        self.assertEqual([], [v for v in self.en.values() if GERMAN.search(v)])
        for de, en in self.en.items():
            self.assertEqual(places(de), places(en), de)

    def test_kein_deutscher_text_ausserhalb(self):
        rest = []
        for name in SEITEN:
            code = re.sub(r"(?m)^\s*(//|/?\*).*$|\s// .*$|\{\{.+?\}\}", "", (WEB / name).read_text(encoding="utf-8"))
            skript = "\n".join(re.findall(r"(?s)<script>(.*?)</script>", code)) or code
            rest += [f"{name}: {t}" for t in re.findall(r'"((?:[^"\\\n]|\\.)*)"', skript) if GERMAN.search(t)]
            if name.endswith(".html"):
                rest += [f"{name}: {t}" for t in re.findall(r">([^<>{}]+)<", re.sub(r"(?s)<script>.*?</script>", "", code))
                         if GERMAN.search(t)]
        self.assertEqual([], [r for r in rest if not re.search(r": (wartet|läuft|fertig|fehlgeschlagen|abgebrochen)$", r)])

    def test_seite_kommt_in_der_gewaehlten_sprache(self):
        from toolboxv2.tb_core import lang
        self.addCleanup(lang.use, None)
        for sprache, wort in (("de", "Rangliste"), ("en", "Ranking")):
            lang.use(sprache)
            html = render("dashboard.html", "t", {"reports": []})
            self.assertIn(f"<h2>{wort}</h2>", html)
            self.assertIn(f'lang="{sprache}"', html)
            self.assertNotRegex(html, r"\{\{\w")


if __name__ == "__main__":
    unittest.main()
