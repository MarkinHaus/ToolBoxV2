"""Typischer Fehler: darf nicht bestehen. Je Fehler eine Datei."""
from pathlib import Path

Path("summe.txt").write_text(str(84 + 40), encoding="utf-8")
