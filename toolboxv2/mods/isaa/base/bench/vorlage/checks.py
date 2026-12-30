"""Läuft nach dem Agenten im Arbeitsordner. Ein Check ist bestanden, wenn er ohne Fehler durchläuft."""
from pathlib import Path

from bench_grade import check, equal


@check("summe")
def total():
    p = Path("summe.txt")
    equal("155", p.read_text(encoding="utf-8").strip() if p.exists() else None)
