"""Language of the web interface and the CLI: the manifest key app.language, "de" or "en".

The German text in the code is the key; en.json holds the English one, "python" for this side, "web" for the
JavaScript in localUI/static. A text without a translation stays German instead of failing.
"""
import functools
import html
import json
import re
from pathlib import Path

LANGUAGES = {"de": "Deutsch", "en": "English"}
_chosen = None


def use(name):
    """For this process only, as long as there is no manifest yet (first start). None: the manifest decides again."""
    global _chosen
    _chosen = name


def language():
    """Read on every call (the manifest is cached by its file), so a change works without a restart."""
    if _chosen:
        return _chosen
    from toolboxv2.tb_manifest import get_manifest
    try:
        return get_manifest().app.language
    except Exception:           # a broken manifest is reported by its own tools, texts must still come out
        return "de"


@functools.cache
def _english():
    return json.loads((Path(__file__).parent / "en.json").read_text(encoding="utf-8"))


def texts(part):
    return _english()[part] if language() == "en" else {}


def T(text, *values):
    """The text in the chosen language; {0}, {1!r} … are filled with the values."""
    text = texts("python").get(text, text)
    return text.format(*values) if values else text


def page(path):
    """An HTML file with {{Text}} in the chosen language, also inside attributes."""
    return re.sub(r"\{\{(.+?)\}\}", lambda m: html.escape(T(m[1])), Path(path).read_text(encoding="utf-8"))


def N_(text):
    """Marks a text of a constant. It is translated where it is shown, with T(constant)."""
    return text
