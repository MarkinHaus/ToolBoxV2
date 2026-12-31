# Code-Review (`tb -m review`)

> Prüft eine Änderung gegen den Stand davor, mit eigenen Agents, die jeden Fund beweisen müssen.
> Er committet nichts, pusht nichts und ändert nichts in deinem Projekt. Regeln: [specs.md](../devdocs/tb_way/code_review/specs.md)

## Starten

```bash
tb -m review
```

Geprüft werden deine offenen Änderungen gegen den letzten Commit. In localUI: **Werkstatt → Code-Review → Starten**.

| Ich will … | Aufruf |
|---|---|
| Commits prüfen | `tb -m review --kwargs range=main..HEAD` |
| gegen einen Auftrag prüfen | `tb -m review --kwargs task=auftrag.md` |
| gründlich prüfen, mit versteckten Fehlern | `tb -m review --kwargs full=true` |
| ein anderes Projekt prüfen | `tb -m review --kwargs project=/pfad` |
| Modelle einmal festlegen | `tb -m review --kwargs settings=true` |
| Fund F1 aus Lauf 3 beheben | `tb -m review --kwargs run=3 fix=F1` |
| Fund F1 nie wieder sehen | `tb -m review --kwargs run=3 reject=F1` |

Beheben liefert immer eine Patch-Datei. Sie geht automatisch noch einmal durch den Review: **in Ordnung**, **unsicher** oder **defekt**.
In localUI sind Beheben und Ablehnen Knöpfe an jedem Fund.

## Voraussetzungen

| Was | Wozu |
|---|---|
| Zwei Modelle | aus `settings=true`, sonst `isaa.models.fast` und `.complex` im Manifest |
| Docker | Jeder Agent arbeitet in einem eigenen Container. Das Image wird beim ersten Lauf einmal gebaut |

Ohne Docker liest er nur, Tests und Beweise fehlen dann. `local=true` führt ohne Sandbox aus: Der geprüfte Code läuft mit deinen Rechten.

## Den Bericht lesen

| Zeichen | Bedeutung |
|---|---|
| 🔴 | bewiesen, das Programm hat den Beweis selbst nachgeprüft |
| 🟡 | begründet, aber nicht ausführbar |
| PRÜFUNG VERLÄSSLICH | alle vorher versteckten Fehler wurden gefunden (nur `full`) |
| Nicht geprüft | steht immer mit Grund da, nie als „0 Funde“ |

Die Berichte liegen unter `review/<Lauf>/` im Datenordner der ToolBox, als `bericht.md` und `bericht.json`.
