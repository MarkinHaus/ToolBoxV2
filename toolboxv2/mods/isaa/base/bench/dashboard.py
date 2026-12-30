"""Dashboard: eine HTML-Datei ohne Server. Vorlagen in webapp/, Daten als JSON eingebettet."""
from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Any

from toolboxv2.tb_core.lang import T, language

WEB = Path(__file__).parent / "webapp"


def _js(data: Any) -> str:
    # < und > maskiert: Modellantworten koennen das <script> weder schliessen noch oeffnen
    js = json.dumps(data, default=str, ensure_ascii=False)
    for a, b in (("<", "\\u003c"), (">", "\\u003e"), ("&", "\\u0026"), ("\u2028", "\\u2028"), ("\u2029", "\\u2029")):
        js = js.replace(a, b)
    return js


def render(template: str, title: str = "isaa bench", data: Any = None) -> str:
    """{{GROSS}} = Baustein, jedes andere {{…}} = Text. Die Texte der Seiten stehen in webapp/en.json."""
    def read(name):
        return (WEB / name).read_text(encoding="utf-8")
    texts = json.loads(read("en.json")) if language() == "en" else {}
    parts = {"CSS": read("ui.css"), "COMMON": read("common.js"), "TITLE": html.escape(title), "DATA": _js(data),
             "TEXTS": _js(texts), "LANG": language()}

    def fill(text, depth=0):                # Eingesetztes wird nie noch einmal durchsucht, ausser common.js
        def one(m):
            key = m[1]
            if key == "COMMON":
                return fill(parts[key], depth + 1)
            return parts[key] if key in parts else html.escape(texts.get(key, key))
        return re.sub(r"\{\{(.+?)\}\}", one, text)
    return fill(read(template))


class Dashboard:
    @staticmethod
    def generate(reports: list[Any], title: str = "") -> str:
        from toolboxv2.mods.isaa.base.bench.core import Report, check_comparable
        reports = [r if isinstance(r, Report) else Report.from_dict(r) for r in reports]
        check_comparable(reports)
        return render("dashboard.html", title or T("Benchmark-Vergleich"), {"reports": [r.to_dict() for r in reports]})

    @staticmethod
    def save(reports: list[Any], path: str | Path, title: str = ""):
        Path(path).write_text(Dashboard.generate(reports, title), encoding="utf-8")
