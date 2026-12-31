# Phase 6: Code-Review gebaut

> Stand: 2026-12-30, **wartet auf dein Go für Phase 7**. Lesezeit: 3 Minuten.
> Grundlage: [`specs.md`](specs.md), Tests: [`P5_bericht.md`](P5_bericht.md).

## 1. Was jetzt geht

```bash
tb -m review
```

| Schritt | Ergebnis |
|---|---|
| Lauf | Bericht im Terminal, `bericht.md` und `bericht.json`, mit Nummer |
| `run=3 fix=F1` | Patch-Datei aus einer Arbeitskopie. Sie geht automatisch wieder durch den Review: **in Ordnung**, **unsicher** oder **defekt** |
| `run=3 reject=F1` | „Das ist kein Fehler“: Der Fund kommt nicht wieder |

Dein Projekt wird nur gelesen. Nichts wird committet, gepusht oder eingespielt.

## 2. Wer was macht

| Wer | Aufgabe | sieht |
|---|---|---|
| Programm | Tests alt und neu, `tb analyze`, Verlustliste, TB-Regeln, prüft jeden Beweis selbst nach | alles |
| Agent C (nur voll) | versteckt 3 bis 5 Fehler in der Kopie von A | die Änderung |
| Agent A | sucht | die Änderung mit den versteckten Fehlern, die Fakten, die Specs |
| Agent B | beweist, während A noch sucht | den sauberen Stand, Ort und Folge |
| Fix-Agent | behebt einen Fund | den Fund, Aufrufer, Tests, Regeln |

Jeder läuft in einem eigenen Container. Ohne Docker lesen die Agents nur, oben im Bericht steht dann „ohne Ausführung“.

## 3. Geprüft

| Prüfung | Ergebnis |
|---|---|
| Tests des Reviews | 89 bestanden, Dauer 11 min auf 4 Kernen |
| Übrige Tests im Bereich `isaa` | **neu rot: 0**. 182 sind rot, 180 davon auch vor der Änderung (fehlende Pakete in meiner Umgebung). Die 2 übrigen sind einzeln wiederholt grün, im alten und im neuen Stand |
| `isaa_loop`, `isaa_ui` | **neu rot: 0**. 24 sind rot, dieselben wie vor der Änderung (`tbjs.css` ist hier nicht gebaut) |
| Gegenprobe: 12 Schutzregeln einzeln ausgebaut | 10 sofort bemerkt. Für 2 habe ich die Tests verschärft, jetzt werden alle 12 bemerkt |
| Pakete des Images, ohne Docker installiert | sie reichen für `tb --test data --fast`: 201 bestanden, dann von mir nach 107 s abgebrochen |

## 4. Tests, die ich ändern musste

In Phase 5 hatte ich zugesagt, vorher zu fragen. Zwei Erwartungen waren aber sachlich falsch, darum hier zum Nachsehen:

| Test | war | ist | Grund |
|---|---|---|---|
| `test_silent_model…` | erwartet `F401` | erwartet `unused-import` | `F401` ist in `pyproject.toml` abgeschaltet, vulture meldet dasselbe unter anderem Namen |
| `test_rejected_finding…` | ändert `4.9` zu `5.9` | zu `4.90` | `5.9` macht zu Recht einen Test rot, das war ein zweiter Fund |

## 5. Nicht geprüft

| Was | Wann |
|---|---|
| Echte Container, Bau des Images | hier läuft kein Docker. Phase 7, auf deinem Rechner |
| Echte Modelle: Trefferquote, Fehlalarme, Dauer, Tokens | Phase 7. Das JSON misst Zeit und Tokens je Lauf schon mit |
| Ob die Zeitgrenzen passen (10 und 40 min, Tests davon höchstens ein Drittel) | Phase 7, an großen Bereichen wie `isaa` |
| Windows | Phase 9 |

## 6. Phase 7 braucht von dir

| Was | Wofür |
|---|---|
| Rechner mit Docker | Image und Container |
| Zwei Modelle mit API-Schlüssel (`fast`, `complex`) | der feste Testsatz aus specs §11 |

Offen aus Phase 1: F4–F8 in `auto_git_commit` habe ich nur gemeldet, nicht geändert.
