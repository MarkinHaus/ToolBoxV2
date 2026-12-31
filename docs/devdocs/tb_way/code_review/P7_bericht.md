# Phase 7 und 8: geprüft und umgestellt

> Stand: 2026-12-31. Lesezeit: 3 Minuten. Grundlage: [`specs.md`](specs.md). Anleitung: [`flows/code_review.md`](../../../flows/code_review.md).
> **Ohne echte Modelle.** Trefferquote, Tokens und der Nutzen der versteckten Fehler sind nicht gemessen.

## 1. Was jetzt geht

| Wo | Was |
|---|---|
| Terminal | `tb -m review`, dann `run=3 fix=F1` oder `run=3 reject=F1` |
| localUI | Werkstatt → Code-Review. Der Bericht hat je Fund die Knöpfe „Beheben“ und „Kein Fehler“ |

## 2. Geprüft

| Prüfung | Ergebnis |
|---|---|
| Echtes Docker, gespielte Modelle, Ersatz-Image | schnell, voll (3 von 3 versteckten Fehlern gefunden) und Beheben („in Ordnung“). Kein Container blieb übrig |
| Beide Knöpfe im echten Browser | gehen, das Projekt blieb unverändert |
| Tests des Reviews | 99 bestanden, Dauer 11 min auf 4 Kernen |
| `isaa`, `isaa_loop`, `isaa_ui`, `core`, `mini`, `localui` gegen reines `master` | **neu rot durch die Änderung: 0**. Je Lauf schwanken einzelne Tests, sie wurden einzeln auf beiden Ständen wiederholt |

## 3. Fester Testsatz mit stummem Modell

19 Fälle: 12 fehlerhafte und 7 saubere Änderungen. Gemessen ist nur, was das Programm **ohne** Modell findet.

| | Ergebnis |
|---|---|
| Fehlalarme bei sauberen Änderungen | 0 von 7. Vor den Korrekturen aus §4 waren es 2 |
| Fehlerhafte Änderungen mit richtigem Fund | 2 von 12: der `en.json`-Fehler und ein Text ohne Übersetzung |
| Dauer, schnell | meist 75 bis 115 s. Mit `localui` oder ganz `isaa` rund 170 bis 220 s |

Die übrigen 10 sind Denkfehler ohne passenden Test. Genau dafür sind die Agents da, also zählt am Ende das Modell.

## 4. Vom Testsatz gefundene Fehler im Review, behoben

| Fehler | Jetzt |
|---|---|
| Ein Test, der nur in bestimmter Reihenfolge rot ist, galt als „bewiesen“ | Er läuft allein in beiden Ständen. Nur mit anderen zusammen rot: „nicht geprüft“ |
| Ein neuer roter Test hieß „war grün“ | 🟡 „Neuer Test ist rot“, es kann auch an der Sandbox liegen |
| Tests einer Datei, die vorher nicht ladbar war, galten als „war grün“ | zählen als schon vorher rot |
| Alter und neuer Stand liefen beide ganz, die Zeit reichte nicht | alt läuft nur, was neu rot ist. Bei Zeitende zählt, was da ist |
| localUI: „Braucht ein Terminal“, Ende nach 300 s | startet, eigene Zeitgrenze |

## 5. Nicht geprüft

| Was | Warum |
|---|---|
| Echte Modelle | auf deinen Wunsch vorerst ohne |
| Das echte isaa-Image | lässt sich in meiner Umgebung nicht laden. Ersatz: Ubuntu mit Python und Git |
| Windows | Phase 9, bei dir |

## 6. Grenzen

| Grenze | Folge |
|---|---|
| `localui` wird in der Stufe schnell nicht fertig (140 s, 4 Kerne) | steht als „nicht geprüft“ im Bericht. `full=true` gibt mehr Zeit |
| Ältere Stände ohne Testbereiche in `conftest.py` | keine Tests, steht ebenfalls im Bericht |

## 7. Offen für dich

| Punkt | Warum |
|---|---|
| F4–F8 in `auto_git_commit` | nur gemeldet, nicht geändert |
| `en.json` hat auf `master` einen doppelten Schlüssel („Complex-Modell, leer = dasselbe“) | gleicher Text, schadet nicht |
| `mods/IsaaLoop` fehlte in der Paketliste von `isaa` | ergänzt, sonst fehlt es nach der Installation |
| `test_cors_policy.py::test_local_origin_and_cli_pass` ist mal rot, mal grün, auch auf `master` | Der Datenspeicher zeigt noch auf einen gelöschten Test-Ordner. Nicht geändert |
| Phase 9: 10 echte Commits | mindestens 80 % der Funde sollen stimmen |
