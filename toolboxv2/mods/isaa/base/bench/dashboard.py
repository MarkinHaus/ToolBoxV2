"""Dashboard: eine HTML-Datei ohne Server. Vorlagen in webapp/, Daten als JSON eingebettet."""
from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

WEB = Path(__file__).parent / "webapp"


def render(template: str, title: str = "isaa bench", data: Any = None) -> str:
    def read(name):
        return (WEB / name).read_text(encoding="utf-8")
    # < und > maskiert: Modellantworten koennen das <script> weder schliessen noch oeffnen
    js = json.dumps(data, default=str, ensure_ascii=False)
    for a, b in (("<", "\\u003c"), (">", "\\u003e"), ("&", "\\u0026"), ("\u2028", "\\u2028"), ("\u2029", "\\u2029")):
        js = js.replace(a, b)
    out = read(template)
    # Daten zuletzt: ein Platzhalter-Name in einer Modellantwort wird so nie ersetzt
    for key, value in (("{{CSS}}", read("ui.css")), ("{{COMMON}}", read("common.js")),
                       ("{{TITLE}}", html.escape(title)), ("{{DATA}}", js)):
        out = out.replace(key, value)
    return out


class Dashboard:
    @staticmethod
    def generate(reports: list[Any], title: str = "Benchmark-Vergleich") -> str:
        from toolboxv2.mods.isaa.base.bench.core import Report
        from toolboxv2.mods.isaa.base.bench.review import positions, review_items
        reports = [r if isinstance(r, Report) else Report.from_dict(r) for r in reports]
        return render("dashboard.html", title, {
            "reports": [r.to_dict() for r in reports],
            "review": review_items(reports, alle=True),
            "positions": positions(reports),
        })

    @staticmethod
    def save(reports: list[Any], path: str | Path, title: str = "Benchmark-Vergleich"):
        Path(path).write_text(Dashboard.generate(reports, title), encoding="utf-8")
