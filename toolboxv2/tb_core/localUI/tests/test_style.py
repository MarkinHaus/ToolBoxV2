"""Stil: dieselben Tokens wie tbjs, nichts aus dem Internet (specs E5, E17, §2a)."""
import re
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
SOURCE = HERE.parents[1] / "tb_web" / "tbjs" / "src" / "styles" / "tbjs-main.css"
STATIC = HERE / "static"
TOKENS = ("bg-base", "text-main", "success", "warning", "error", "radius-md", "radius-lg", "border-width",
          "glass-bg", "glass-border", "glass-blur", "highlight-inset", "shadow-micro", "border-subtle",
          "input-bg", "input-border", "font-sans", "font-mono", "ease-default", "duration-fast")


def tokens(css, theme):
    """Wirksame Werte: :root, ueberschrieben durch [data-theme=…] (Browser-Reihenfolge)."""
    css = re.sub(r"/\*.*?\*/", "", css, flags=re.S)
    out = {}
    for want in (":root", f'[data-theme="{theme}"]'):
        for sel, body in re.findall(r"([^{}]+)\{([^{}]*)\}", css):
            if want in [s.strip() for s in sel.split(",")]:
                out.update((k, re.sub(r"\s+", " ", val.strip())) for k, val in
                           re.findall(r"--([\w-]+)\s*:\s*([^;]+);", body))
    return out


class StyleTest(unittest.TestCase):

    def test_tokens_match_tbjs(self):
        ours, theirs = ((p).read_text(encoding="utf-8") for p in (STATIC / "app.css", SOURCE))
        for theme in ("dark", "light"):
            a, b = tokens(ours, theme), tokens(theirs, theme)
            for name in TOKENS:
                with self.subTest(theme=theme, token=name):
                    self.assertIn(name, b, "Token fehlt in der Quelle")
                    self.assertEqual(b[name], a.get(name))

    def test_static_files_load_nothing_from_outside(self):
        files = [p for p in STATIC.rglob("*") if p.suffix in (".html", ".css", ".js")]
        self.assertGreaterEqual(len(files), 5)
        for p in files:
            with self.subTest(p.name):
                hits = re.findall(r"""(?:src|href)=["']?(?:https?:)?//|url\(["']?(?:https?:)?//|@import|"""
                                  r"""(?:fetch|import|EventSource)\(["'`](?:https?:)?//""",
                                  p.read_text(encoding="utf-8"))
                self.assertEqual([], hits)


if __name__ == "__main__":
    unittest.main()
