"""Widgets look like the local UI: the same values, nothing too small, and served by the ISAA UI itself."""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
CSS = ROOT / "mods" / "isaa" / "ui" / "static" / "widget.css"
APP = ROOT / "tb_core" / "localUI" / "static" / "app.css"


def tokens(path, light):
    """Values of one theme, joined over the blocks as the browser does."""
    css = re.sub(r"/\*.*?\*/", "", path.read_text(encoding="utf-8"), flags=re.S)
    out = {}
    for selector, body in re.findall(r"([^{}]+)\{([^{}]*)\}", css):
        first = selector.split(",")[0].strip()
        if first in (":root", ".widget-card") or light and first in ('[data-theme="light"]', '[data-theme="light"] .widget-card'):
            out.update(re.findall(r"--([\w-]+)\s*:\s*([^;]+?)\s*(?:;|$)", body))
    return out


class WidgetStyle(unittest.TestCase):

    def test_values_are_those_of_the_local_ui(self):
        for light in (False, True):
            ours, theirs = tokens(CSS, light), tokens(APP, light)
            self.assertGreater(len(ours), 20)
            for name in ours.keys() - {"series"}:       # chart colours: the local UI has no charts
                with self.subTest(light=light, token=name):
                    self.assertEqual(theirs.get(name), ours[name])

    def test_only_known_values_and_no_tiny_text(self):
        css = CSS.read_text(encoding="utf-8")
        self.assertEqual(set(), set(re.findall(r"var\(--([\w-]+)", css)) - tokens(CSS, False).keys())
        sizes = [float(s) for s in re.findall(r"font(?:-size)?:[^;}]*?([\d.]+)px", css)]
        self.assertGreaterEqual(min(sizes), 13)

    def test_no_fixed_look_in_the_script(self):
        js = (CSS.parent / "widgets.js").read_text(encoding="utf-8")
        self.assertEqual([], re.findall(r'style="[^"]*(?:color|font)[^"]*"', js))

    def test_every_file_the_look_needs_is_there(self):
        fonts = re.findall(r"url\(/plex/([^)]+)\)", CSS.read_text(encoding="utf-8"))
        self.assertEqual(2, len(fonts))
        for name in fonts:
            self.assertTrue((APP.parent / name).is_file(), name)
        self.assertIn("/static/widget.css", (CSS.parent / "index.html").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
