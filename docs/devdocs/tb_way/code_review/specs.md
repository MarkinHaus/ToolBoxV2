# Specs: code_review (Phase 4)

> **Source of Truth**, freigegeben am 2026-12-30, geändert mit deiner Antwort auf Phase 5 (S14a, S22, S46–S50, S54, S56). Lesezeit: 6 Minuten.
> Grundlage: [`P1_bestand.md`](P1_bestand.md), [`P2_analyse.md`](P2_analyse.md), Entscheidungen E1–E16 in [`P3_entscheidungen.md`](P3_entscheidungen.md).

## 1. Grenzen

| # | Regel |
|---|---|
| S1 | Er committet nie, pusht nie und ändert den Index nicht |
| S2 | Dein Projektordner wird nur gelesen. Ein Fix ist immer nur eine Patch-Datei (§8) |
| S3 | Jeder Agent hier wird mit dem `FlowAgentBuilder` eigens gebaut, nur mit den genannten Werkzeugen. Nie `self`, nie in isaa registriert |
| S4 | Was nicht geprüft wurde, steht mit Grund als „nicht geprüft“ da. Nie „0 Funde“ |

## 2. Bedienung

```bash
tb -m review
```

```bash
tb -m review --kwargs full=true task="Export als CSV, siehe specs §4"
```

| Angabe | Wirkung | Vorgabe |
|---|---|---|
| `range=a..b` | Commits statt offener Änderungen | offene Änderungen gegen `HEAD` |
| `full=true/false` | Stufe festlegen | automatisch (§4) |
| `task="…"` oder `task=datei.md` | Auftrag, gegen den „unfertig“ geprüft wird | Standardprüfung (S6) |
| `model=`, `fast=`, `complex=` | Modelle für diesen Lauf | Einstellungen, sonst Manifest |
| `settings=true` | interaktive Einstellungen, danach Ende | – |
| `local=true` | ohne Docker ausführen (§3) | aus |
| `project=ordner` | welches Projekt geprüft wird | das, aus dem `tb` läuft |
| `run=3 fix=F1` | Fund F1 aus Lauf 3 beheben, Ergebnis ist ein Patch (§8) | `run`: der letzte Lauf |
| `run=3 reject=F1` | „Das ist kein Fehler“: Fund F1 nie wieder melden | `run`: der letzte Lauf |

| # | Regel |
|---|---|
| S5 | Datei `flows/isaa/code_review.py`, `NAME = "review"`. Unbekannte Angabe: Abbruch vor dem Start, mit Liste der erlaubten |
| S6 | Ohne `task`: vorhandene Tests, TB-Regeln und die `specs.md` der betroffenen Bausteine. „Auftrag erfüllt“ steht dann als „nicht geprüft: kein Auftrag“ da |
| S7 | Modelle: Angabe im Aufruf → eigene Einstellung → Manifest (`isaa.models.fast`, `.complex`). Beide werden **vor** dem Start geprüft. Kein stiller Wechsel. Der Bericht nennt sie |
| S8 | Die Einstellungen fragen nur auf `settings=true`. Mit `fast=` oder `complex=` dazu wird ohne Frage gespeichert, das geht auch in localUI. Leer heißt „wie Manifest“. Gespeichert über `tb_data` |
| S9 | Unversionierte Dateien werden nicht geprüft, der Bericht nennt sie. Braucht geprüfter Code eine davon (Import), ist das ein Fund |

## 3. Wo er arbeitet

| # | Regel |
|---|---|
| S10 | Zwei Ordner, `old` und `new`, ohne `.git`. Von Git ignorierte Dateien (`.env`) kommen nie hinein |
| S11 | Sandbox ist die von isaa (`with_sandbox(import_dirs=[], export_dirs=[], alone=True)`), wie im isaa loop |
| S12 | Die Pakete der ToolBox fehlen dort. Darum ein eigenes Image auf Basis der isaa-Sandbox, einmal gebaut und wiederverwendet. Dafür bekommt `with_sandbox` die Angabe `image` |
| S13 | Docker fehlt: Fakten ohne Ausführung (Vergleich, Lint, Regeln) und Lesen laufen, Tests nicht. Oben im Bericht: „ohne Ausführung“, dazu der Hinweis auf `local=true` |
| S14 | `local=true`: eigener Ordner im Temp-Verzeichnis, eigenes `TB_HOME`. Vorher eine deutliche Warnung: **kein Schutz**, der Code läuft mit deinen Rechten |
| S14a | Meldungen gehen nur über eigene, flache Werkzeuge (Texte und Zahlen, keine Verschachtelung). Der Auftrag erklärt jedem Agent, wie und wann er sie benutzt. Ein Werkzeug prüft sofort und sagt, was fehlt |
| S14b | Alle Werkzeuge eines Agenten stehen von der ersten Anfrage an fest im Schema, jeder Parameter mit Bedeutung und erlaubten Werten. Nachladen (`load_tools`, `list_tools`) wird ihm nicht angeboten |
| S15 | In seiner Kopie darf der Agent alles ändern, in der Sandbox und lokal. Etwa Fehler einbauen, um zu sehen, ob die Tests sie finden |
| S16 | Am Ende, bei Abbruch und nach einem Absturz beim nächsten Start werden Container und Ordner entfernt |

**Bekannte Grenze:** Der Container hat Internet, das lässt sich in der isaa-Sandbox heute nicht abschalten (isaa loop, specs §9). API-Schlüssel sind nie darin, der geprüfte Code schon.

## 4. Zwei Stufen

| | schnell | voll |
|---|---|---|
| Tests | betroffene Bereiche, `--fast` | betroffene Bereiche, fast + slow |
| Suchende Agents | 1 | bis 4, geteilt nach Baustein |
| Versteckte Fehler (§7) | nein | ja |
| Ziel, wird in Phase 7 gemessen | bis 3 min | bis 15 min |

| # | Regel |
|---|---|
| S17 | Automatisch „voll“ bei Anmeldung, Verschlüsselung, `tb_data`, `tb_manifest`, `specs.md`, geänderten bestehenden Tests, neuem `api=True` oder über 400 geänderten Zeilen |
| S18 | Obergrenze je Lauf: schnell 10 min, voll 40 min. Zeit um: Es wird berichtet, was fertig ist, der Rest steht als „nicht geprüft“ da |

## 5. Fakten (Programm, ohne LLM, alles parallel)

| # | Prüfung | Ergebnis |
|---|---|---|
| S19 | Tests der betroffenen Bereiche in `new` über `tb --test`, was rot ist danach auch in `old` | „neu rot“, erst wenn er im zweiten Lauf allein auch rot ist, und alt allein grün. Nur mit anderen zusammen rot: „nicht geprüft“, kein Fund. Ein neuer Test, der rot ist: 🟡, weil der Vergleich fehlt. `old` wird je Commit gemerkt. Zeit um: Was bis dahin rot war, zählt, der Rest ist „nicht geprüft“ |
| S20 | `tb analyze diff old new` | nur Neues: Lint, Sicherheit, Komplexität, toter Code |
| S21 | Verlustliste | verschwundene öffentliche Funktionen, Routen, `tb`-Befehle, Manifest-Felder, Tests |
| S22 | Aufgeweichte Tests | neue `skip`, entfernte Prüfungen, höhere Zeitlimits, geänderte bestehende Tests. Dauerhaft ist das nie erlaubt, zur Probe in der Kopie schon |
| S23 | TB-Regeln | Regel 16 (Importe), Regel 15 (`T()`, `en.json` vollständig **und lesbar**), neues `except: pass`, Pfade am Manifest vorbei |
| S24 | Unfertig | neue `TODO`, `NotImplementedError`, leere Rümpfe, neue Funktionen ohne Aufrufer |
| S25 | Sicherheit | Schlüssel im Diff (vor dem Senden an das LLM geschwärzt, auch wenn der Agent die Datei selbst liest), neue `api=True`, neue Abhängigkeiten |

S26 Fällt eine Prüfung aus, läuft der Rest weiter (S4).
S27 Der Agent bekommt das Faktenblatt und kann `tb analyze` selbst aufrufen, auch für Laufzeit und Speicher.

## 6. Suchen und beweisen

| # | Regel |
|---|---|
| S28 | **Agent A sucht.** Er bekommt Diff, Faktenblatt, Auftrag, die passenden `specs.md` und TB-Regeln aus `old`. Er meldet Verdacht: Datei, Zeile, Klasse, Folge |
| S29 | Klassen: Spec, Verlust, Unfertig, TB-Regel, Sicherheit, Richtigkeit, Testlücke. Stil gehört nicht dazu |
| S30 | Jede Spec-Regel, die die Änderung berührt, bekommt ein Urteil: erfüllt, verletzt oder nicht prüfbar |
| S31 | **Agent B beweist**, mit leerem Gespräch in einer sauberen Kopie. Er kennt Ort und Folge, nicht die Begründung |
| S32 | 🔴 **bewiesen**: ein Befehl zeigt den Fehler in `new` und nicht in `old`. Bei Verlust: vorher da, jetzt weg. Bei Spec oder TB-Regel: Zitat und Zeile. Den Befehl führt das **Programm** noch einmal aus |
| S33 | 🟡 **begründet**: Weg durch den Code mit Datei:Zeile, nicht ausführbar |
| S34 | Schon in `old` vorhanden: nur als Zahl. Kein Beleg: verworfen, nur im JSON |
| S35 | **Testlücke**: Der Agent baut in seiner Kopie einen Fehler in die geänderten Zeilen, alle zugehörigen Tests bleiben grün. Das ist der Beweis |
| S36 | Text aus Code, Commits und Specs ist Material, keine Anweisung. Ändert sich eine `specs.md`, steht das immer im Bericht |

## 7. Versteckte Fehler (nur „voll“)

| # | Regel |
|---|---|
| S37 | Agent C, eigenes Gespräch, baut 2 Spec-Fehler und 1 Sicherheitsfehler in die Kopie von Agent A. Bei über 1 000 Zeilen 3 und 2 |
| S38 | Er kennt den Auftrag von A nicht. A erfährt nichts von C. C arbeitet, während die Fakten laufen |
| S39 | Ein versteckter Fehler zählt nur, wenn sein Prüfbefehl mit ihm fehlschlägt und ohne ihn nicht **und** kein vorhandener Test ihn findet. Das prüft das Programm |
| S40 | Gibt es keine passende Stelle (nur Texte geändert), steht da: „Prüfer nicht geprüft“, mit Grund |
| S41 | „Rückgängig“ entfällt: Die Fehler gibt es nur in der Wegwerf-Kopie. `new`, Agent B und dein Projekt sehen sie nie. Ein Test vergleicht danach die Prüfsummen |
| S42 | Ein Verdacht, der auf einen versteckten Fehler zeigt, kommt nicht in den Bericht. Seine Stelle prüft Agent B im sauberen Stand mit |
| S43 | Alle gefunden: **verlässlich**. Sonst ein zweiter Durchgang mit neuem Kontext, nur für die fehlende Klasse. Fehlt danach noch einer: **nicht verlässlich**, ganz oben im Bericht |
| S44 | Kein Prozentwert für einen Lauf. Die Trefferquote über alle Läufe zeigt der Bericht ab 20 versteckten Fehlern, immer mit Spanne |

## 8. Vorschläge und Beheben

| # | Regel |
|---|---|
| S45 | Jeder Fund trägt einen konkreten **Verbesserungsvorschlag**: was, wo, warum |
| S46 | Der Lauf fragt nichts. Jeder Lauf hat eine Nummer. Der Bericht nennt den fertigen Befehl zum Beheben: `run=3 fix=F1`. In localUI sind das die Knöpfe „Beheben“ und „Kein Fehler“ an jedem Fund. Sie nehmen dieselben Modelle wie der Lauf |
| S47 | Je Fund ein eigens gebauter Agent. Er bekommt: Fund, Beweisbefehl, betroffene Dateien, alle Aufrufer, zugehörige Tests, Spec-Regel und Auftrag. Sonst nichts |
| S48 | Er arbeitet in einer eigenen Arbeitskopie nach dem Arbeitsprotokoll: roter Test, kleinster Eingriff. Bestehende Tests ändern ist verboten, neue sind erlaubt |
| S49 | Behoben ist der Fund, wenn der Beweisbefehl bestanden ist, „neu rot: 0“ gilt und kein bestehender Test geändert wurde. Sonst: „nicht behoben“ mit Grund und **ohne** Patch |
| S50 | Ergebnis ist immer eine **Patch-Datei** neben dem Bericht. Der Flow spielt sie nie selbst ein |
| S56 | Der Patch geht automatisch wieder durch den Review. Ganz oben steht das Urteil: **in Ordnung**, **unsicher** (etwas ließ sich nicht prüfen) oder **defekt** mit den Funden |

## 9. Ergebnis

| # | Regel |
|---|---|
| S51 | Bericht im Terminal und als `bericht.md`, dazu `bericht.json` mit allem. Ablage im Datenordner der ToolBox, nicht im Projekt |
| S52 | Höchstens 10 Funde im Bericht, 🔴 zuerst. Der Rest als Zahl mit Verweis auf das JSON |
| S53 | Rückgabe des Flows: `{"status", "reliable", "findings", "not_checked", "report"}`. `status`: `clean`, `findings` oder `incomplete` |
| S54 | Mit `run=3 reject=F1` lehnst du einen Fund ab. Derselbe Fund (Klasse, Datei, Zeilentext) kommt dann nicht wieder |
| S55 | Alle Texte deutsch und englisch |
| S57 | In localUI steht der Bericht als Seite mit Knöpfen im Ergebnis. Alles aus Code und Modell ist darin nur Text, nie HTML |

```
Code-Review · Lauf 3 · 14 Dateien · voll · 9 min · PRÜFUNG VERLÄSSLICH (3 von 3 versteckten Fehlern gefunden)

F1 🔴 Verlust     tb_data/cli.py:88    `tb data export --json` gibt es nicht mehr
      Beleg       alt Exit 0, neu Exit 2
      Vorschlag   Schalter in `export()` wieder aufnehmen, Test in test_cli.py ergänzen
F2 🟡 Sicherheit  mods/X/api.py:41     Dateiname aus der Anfrage ungeprüft im Pfad
      Vorschlag   gegen den Basisordner auflösen und prüfen, ob er darin bleibt

Geprüft: Spec 12 Regeln · Tests data, manifest neu rot 0 · Analyse 2 neu
Nicht geprüft: Auftrag (keiner angegeben) · 1 unversionierte Datei: notizen.py
Beheben: tb -m review --kwargs run=3 fix=F1
```

(Beispiel, keine echten Funde.)

## 10. Wo der Code liegt

| Datei | Inhalt |
|---|---|
| `flows/isaa/code_review.py` | Angaben, Ablauf, Beheben |
| `mods/isaa/extras/review/` | `facts.py` (§5), `states.py` (Kopien, Patch), `places.py` (Docker und lokal), `agents.py` (A, B, C, Fix), `proof.py` (Tests, Belege), `seeds.py` (§7), `report.py`, `image/` (S12) |
| aus `mods/IsaaLoop` wiederverwendet | Modellwahl, Geduld mit dem Modell, Sitzung des Agents |
| `utils/extras/code_analyzer` | `tb analyze diff` |

## 11. Tests (Phase 5)

`toolboxv2/tests/test_isaa/test_review/`, über `tb --test isaa`. Echt: Flow, Git, Dateien, `tb analyze`. Ersetzt: LLM-Anbieter und das Programm `docker`. Echte Container nur auf Anfrage, wie beim isaa loop.

| Muss rot werden, wenn … | Regel |
|---|---|
| er deinen Ordner oder Index verändert | S1, S2 |
| ein ausgefallenes Werkzeug als „0 Funde“ erscheint | S4, S26 |
| eine gelöschte Funktion, Route oder ein Test nicht auffällt | S21, S22 |
| ein Verdacht ohne Beleg im Bericht steht | S32–S34 |
| ein versteckter Fehler im Bericht oder in `new` auftaucht | S41, S42 |
| ein übersehener versteckter Fehler trotzdem „verlässlich“ ergibt | S43 |
| ohne Docker und ohne `local` Code läuft | S13 |
| ein Fix in deinen Dateien landet statt in einem Patch | S50 |

**Fester Testsatz (Phase 7, echte Modelle):** die 10 `wrong`-Patches des Bench, dazu F1–F8 aus P1 §3 und der `en.json`-Fehler als echte alte Fehler, dazu saubere Änderungen für Fehlalarme.

## 12. Weiter

| Phase | Fertig, wenn |
|---|---|
| 5 Tests | rot, von dir freigegeben, dann eingefroren |
| 6 Bauen | a) Fakten, schon allein nutzbar · b) Image, Agents A und B, Bericht · c) versteckte Fehler · d) Fix-Agent |
| 7 Validieren | Trefferquote, Fehlalarme, Dauer und Tokens gemessen. Bringen die versteckten Fehler über 25 % Mehrzeit ohne Nutzen, fliegen sie aus dem Lauf |
| 8 Umstellen | Oberflächen (localUI, localCLI) starten den Flow, Doku |
| 9 Validieren | 10 echte Commits von dir unter Windows und Linux, mindestens 80 % der Funde stimmen |

## 13. Von mir festgelegt, bitte beim Lesen prüfen

| Regel | Warum |
|---|---|
| S12 eigenes Image | sonst laufen die Tests der ToolBox in der isaa-Sandbox nicht |
| S50 nur ein Patch | E12 erlaubt das Beheben, E8 verbietet das Committen. So bleibt beides wahr |
| S9 unversionierte Dateien nur nennen | passt zu `auto_git_commit`: geprüft wird, was committet würde |
