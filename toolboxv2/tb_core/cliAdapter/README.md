# Ein Werkzeug anbinden

Eine Datei in `tools/`, der Dateiname ist der Befehl (`mein_ding.py` → `tb mein-ding`). Mehr ist nicht nötig: `tb help`, die
Suche der CLI, F8 und das CLI-Studio von localUI finden sie selbst. Regeln und Gründe stehen in [`specs.md`](specs.md).

```python
"""tb notizen: kurze Notizen."""
import argparse

from .. import Action, Page, Row, Tool, ToolError

NOTIZEN = {"einkauf": "Mehl, Hefe"}


class Notizen(Tool):
    title, group = "Notizen", "Konfiguration & Daten"

    # Stufe "angebunden": Text-Befehl mit Unterbefehlen
    def parser(self):
        p = argparse.ArgumentParser(prog="tb notizen", description="Kurze Notizen")
        p.add_subparsers(dest="cmd", required=True).add_parser("liste", help="alle zeigen")
        return p

    def main(self, argv):
        self.parser().parse_args(argv)
        print("\n".join(NOTIZEN))
        return 0

    # Stufe "nativ": eine Seite in der CLI
    def page(self, path, query, limit):
        if path:
            return Page(path[0], text=NOTIZEN[path[0]])
        rows = [Row(n, (n, t), opens=True) for n, t in NOTIZEN.items() if query.lower() in n]
        return Page("Notizen", ("Name", "Text"), tuple(rows[:limit]), total=len(rows))

    def _neu(self, path, row_id, name, text):
        if name in NOTIZEN:
            raise ToolError(f"{name!r} gibt es schon")
        NOTIZEN[name] = text
        return f"{name} gespeichert"

    def actions(self, path):
        return (Action("n", "neu", self._neu, ({"dest": "name", "required": True}, {"dest": "text", "required": True}),
                       needs_row=False),
                Action("d", "löschen", lambda p, r: NOTIZEN.pop(r) and "gelöscht", confirm="{id}"))


TOOL = Notizen()
```

| Regel | Warum |
|---|---|
| Seiten halten keinen Zustand, sie lesen jedes Mal neu | mehrere CLIs und Server laufen gleichzeitig |
| Erwartete Fehler als `ToolError` mit einem Satz | er steht auf der Seite; alles andere gilt als Absturz und kommt ins Log |
| Eine Aktion, die lange dauert, gibt `Command(("befehl", …))` zurück | sie läuft dann als Auftrag weiter, auch ohne CLI |
| Löschen und Ändern an fremden Daten mit `admin=True` und `confirm=` | geprüft wird an einer Stelle: `guard.run` |
| Unterbefehle, die ein Geheimnis ausgeben, in `secret_output` | sie laufen nie im Hintergrund |
| Kein `prompt_toolkit` im Werkzeug | dieselbe Seite lässt sich als Text ausgeben (`as_text`) |
