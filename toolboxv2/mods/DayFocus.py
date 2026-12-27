"""Bausteine für die Aufgabe des Tages: offene Aufgaben holen, filtern und in eine Reihenfolge bringen.

Der Ablauf „Aufgabe des Tages“ (tagesauswahl) benutzt sie für die Karte auf der Übersicht.
"""
from toolboxv2 import get_app
from toolboxv2.tb_core.localUI import focus

Name = "DayFocus"
version = "0.1.0"
export = get_app(f"{Name}.Export").tb


@export(mod_name=Name, version=version)
def open_tasks() -> list:
    """Alle offenen Aufgaben („- [ ] …“) aus deinen Notizen, die neuesten Notizen zuerst.

    Merkmale: star = steht in Roadmap oder North Star, p1 = wichtig, quick = schnell erledigt, block = Blocker.
    """
    return focus.reader().steps()[f"{Name}.open_tasks"]()


@export(mod_name=Name, version=version)
def incidents() -> list:
    """Störungen der ToolBox: Fehler aus dem Protokoll, stehende Dienste, fehlgeschlagene Abläufe."""
    return focus.reader().steps()[f"{Name}.incidents"]()


@export(mod_name=Name, version=version)
def only(tasks: list, marks: str = "", without: str = "", contains: str = "", max_length: int = 0) -> list:
    """Behält nur passende Aufgaben, die Reihenfolge bleibt.

    marks: diese Merkmale müssen alle da sein, z. B. star,p1 · without: keines davon · contains: Text oder Notiz
    enthält das · max_length: höchstens so viele Zeichen, 0 = egal.
    """
    return focus.only(tasks, marks, without, contains, max_length)


@export(mod_name=Name, version=version)
def join(first: list, second: list = None, third: list = None, fourth: list = None) -> list:
    """Hängt Listen aneinander, jede Aufgabe nur einmal. Was zuerst kommt, wird zuerst vorgeschlagen."""
    return focus.join(first, second, third, fourth)
