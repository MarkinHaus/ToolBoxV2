"""Musterlösung: tut im Arbeitsordner, was der Agent tun soll. Muss 100 Punkte ergeben."""
from pathlib import Path

Path("summe.txt").write_text(str(84 + 40 + 31), encoding="utf-8")
