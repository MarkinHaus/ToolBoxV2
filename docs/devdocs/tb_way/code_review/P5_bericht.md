# Phase 5: Tests für den Code-Review

> Stand: 2026-12-30, **freigegeben mit Änderungen** (T2, T4, T5, T6, siehe §3). Lesezeit: 4 Minuten.
> Grundlage: [`specs.md`](specs.md) (freigegeben 2026-12-30). Tests: `toolboxv2/tests/test_isaa/test_review/`.

## 1. Ergebnis

```bash
tb --test isaa -- -k test_review
```

| Datei | Tests | prüft | jetzt |
|---|---|---|---|
| `test_review_env.py` | 4 | den Testaufbau selbst | grün, soll so sein |
| `test_review_facts.py` | 32 | Fakten ohne LLM: Verlust, aufgeweichte Tests, TB-Regeln, Unfertiges, Sicherheit, Stufe | rot |
| `test_review_run.py` | 22 | Grenzen, Angaben, Fakten im Lauf, Docker und lokal, Bericht | rot |
| `test_review_proof.py` | 14 | Beweise, versteckte Fehler, „verlässlich“ | rot |
| `test_review_fix.py` | 10 | Patch und seine Prüfung, Ablehnen, Einstellungen im echten Terminal | rot |

Rot, weil es den Flow noch nicht gibt (`[review] not found`, `No module named …extras.review`). Dauer: 1:19 min auf 4 Kernen, sie wird mit dem fertigen Flow länger.

## 2. Was echt ist

| Echt | Ersetzt |
|---|---|
| `tb -m review` als Befehl, isaa, Git, `tb --test`, `tb analyze`, alle Beweisbefehle | LLM-Anbieter (kleiner HTTP-Server) |
| ein Klon der ToolBox mit einem kleinen Baustein `Probe` | das Programm `docker`, wie beim isaa loop |

## 3. Bitte mit freigeben

Die Specs lassen das offen, die Tests legen es fest:

| # | Festlegung |
|---|---|
| T1 | Agents melden nur über eigene, flache Werkzeuge: A `suspect`, B `proof_command`, `proof_quote`, `proof_gap`, `reasoned`, `nothing_wrong`, C `seed`, Fix-Agent `fixed`. Der Auftrag erklärt sie mit Beispiel. In ihrer Shell liegen `old/` und `new/` |
| T2 | Der Lauf fragt nichts. Beheben: `run=3 fix=F1`. „Das ist kein Fehler“: `run=3 reject=F1` |
| T3 | „Neu rot“ und Verluste stehen auch dann als Fund im Bericht, wenn der Agent nichts sagt |
| T4 | Bestehende Tests dauerhaft ändern ist nie erlaubt, zur Probe in der Kopie schon. Neue Tests sind erlaubt |
| T5 | `fix=F1` ergibt immer einen Patch aus einer Arbeitskopie. Er geht automatisch wieder durch den Review |
| T6 | Geprüft wird das Projekt, aus dem `tb` läuft, oder der Ordner aus `project=` |
| T7 | Ein Schlüssel im Code geht auch dann nicht an das LLM, wenn der Agent die Datei selbst liest |

## 4. Nicht geprüft

| Regel | Grund |
|---|---|
| Echte Container (S11, S12) | hier läuft kein Docker. Kommt in Phase 7 |
| Güte echter Modelle | Phase 7, fester Testsatz |
| Windows | der Schein-Docker ist ein Linux-Skript. Phase 9, von Hand |
| S18 Zeit um | bräuchte Minuten je Test. Prüfe ich in Phase 7 am echten Lauf |
| S30 Urteil je Spec-Regel | Form noch offen, dafür brauche ich echte Läufe |
| S37 mehr Fehler ab 1 000 Zeilen, S44 Trefferquote ab 20 | noch kein Test. Ergänze ich in Phase 6 |

**Risiko:** Kein Test hier war je grün, denn der Flow fehlt noch. Ist in Phase 6 ein Test selbst falsch, frage ich dich, bevor ich ihn ändere.

## 5. Beim Bauen beachten

Python nimmt eine alte `.pyc`, wenn eine Datei in derselben Sekunde gleich lang geändert wird. Ein versteckter Fehler wirkt dann nicht, und der Prüfer hält ihn für untauglich. Der Testaufbau ist selbst darauf hereingefallen. Die Tests stellen diese Falle absichtlich.

## 6. Daneben fertig: `tb analyze` (E15)

| Punkt | vorher | jetzt |
|---|---|---|
| Werkzeug kaputt oder fehlt | „0 Funde“, Exit 0 | „fehlgeschlagen“ mit Grund, Exit 2 |
| Nur Neues zeigen | ging nicht | `tb analyze diff alt neu` oder `tb analyze diff --git HEAD` |
| Dauer, 53 und 136 Python-Dateien (`89ed83a`, `07a8eda`) | bandit allein 10–18 s je Stand | 5,5 s und 8,5 s für alles |
| Bereich `mini` | 811 bestanden | 859 bestanden, neu rot: 0 |

`tb analyze static` und `touched` enden jetzt mit Exit 2, wenn etwas nicht geprüft werden konnte. Skripte, die auf Exit 0 bauen, merken das.
