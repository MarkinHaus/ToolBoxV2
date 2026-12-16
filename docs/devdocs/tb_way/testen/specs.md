# Specs: `tb --test` (OODA 2)

> **Source of Truth** für den Testeingang. Entscheidungen E1–E15: [`OODA1_analyse.md`](OODA1_analyse.md) §1/§1b. Neue Entscheidungen aus §8 werden E16 ff.
> Kurzfassung für alle: [`konvention.md`](konvention.md). **Stand: zur Freigabe.**

## 1. Aufruf (E1, E9)

```
tb --test [bereich …] [--fast] [--slow] [--online] [-- pytest-optionen]
```

| Teil | Regel |
|---|---|
| Bereiche | Namen aus §3. Keiner angegeben → alle (E7). Unbekannter Name → Meldung mit der Liste, Exit 2 |
| Stufen | `--fast`, `--slow`, `--online` sind kombinierbar. Keine angegeben → fast + slow (E4) |
| `--` | Alles danach geht unverändert an pytest (`-x`, `-k`, `--lf`, `--junitxml=…`). Davor hat `tb` nichts von pytest |
| `--kwargs` | entfällt für `--test` (F1). Alte Form `--kwargs registry` → Hinweis auf die neue Form, Exit 2 |
| Doppelt | `-n` gehört bei `tb` zu `--name`. Worker-Zahl daher nur nach `--` (`-- -n 2`) |

## 2. Stufen (E3, E4)

| Stufe | Regel | Quelle |
|---|---|---|
| fast | alles ohne Eintrag | Default |
| slow | Test braucht ≥ 2 s (Aufruf-Phase) | Liste `SLOW` im Namespace |
| online | Live/Betrieb (`testing_guide.md` Regel 9): Server-Start, Browser, Docker, MinIO, echtes LLM, Netz | Liste `ONLINE` im Namespace |

- Ein Test hat **genau eine** Stufe. Steht er in beiden Listen, gilt online.
- Der bisherige Marker `icli2_betrieb` geht in `online` auf. Der Marker bleibt registriert, damit alte Befehle nicht brechen.
- **Wächter:** Braucht ein Test ohne slow/online-Eintrag ≥ 2 s, steht er am Ende in einem Block „zu langsam für fast“ (Nodeid + Zeit). Er macht den Lauf **nicht** rot (E16, Frage 1).
- Erstbefüllung von `SLOW`/`ONLINE`: aus der Messung in OODA 1 (286 Nodeids), geprüft in OODA 4.

## 3. Namespace in der Wurzel-`conftest.py` (E2, E10, E11)

Eine Tabelle, ein Ort. Jeder Test gehört zu **genau einem** Bereich. Passen zwei Einträge, gewinnt der längste Pfad (Zusatzdatei vor Ordner).

| Bereich | Pfade | Zusatzdateien (aus anderen Ordnern geholt) |
|---|---|---|
| `core` | `toolboxv2/tests/test_core`, `toolboxv2/tests/*.py` | — |
| `mini` | `toolboxv2/tests/test_mini` | — |
| `web` | `toolboxv2/tests/test_web` | — |
| `isaa` | `toolboxv2/tests/test_isaa`, `mods/isaa/base/IntelligentRateLimiter` ohne die F8-Datei (`test_gateway.py`, `zai_test.py`; ganz online) | — |
| `clis` | `toolboxv2/tests/test_clis` | — |
| `exotic` | `toolboxv2/tests/test_exotic` | — |
| `manifest` | `toolboxv2/tb_manifest/tests` | `test_core/test_legacy_env_warning.py`, `test_core/test_tb_home_layout_clean.py`, `test_core/test_manifest_save_env_syntax.py`, `test_mini/test_manifest/` |
| `tb_logger` | `toolboxv2/tb_logger/tests` | — |
| `container` | `toolboxv2/mods/ContainerManager/tests` | — |
| `isaa_ui` | `toolboxv2/mods/isaa/ui/tests` | — |
| `videoflow` | `toolboxv2/mods/videoFlow/tests` ohne die F8-Dateien | — |
| `registry` | `tb-registry/tests`, eigene venv, eigener pytest-Lauf | — |

- `com` kommt mit tb_com dazu: eine Zeile in dieser Tabelle, sonst nichts.
- **Draußen** (E15): die 8 F8-Dateien und `check_*.py` stehen in einer Liste `AUSGESCHLOSSEN` mit Grund. Sie werden nicht gesammelt. `tb --test` nennt am Ende ihre Zahl.
- Testdateien bleiben reines unittest (E2). Bereich und Stufe setzt die `conftest.py` als Marker (`area_<name>`, `slow`, `online`), nie der Testcode.
- Was in keinem Bereich liegt, läuft nicht. Die Wurzel-`tests/` und `llm-gateway/tests` → Frage 2.

## 4. Ausführung (E5, E6)

| Punkt | Regel |
|---|---|
| Arbeitsordner | Repo-Wurzel (dort liegt die Wurzel-`conftest.py`). Heute `toolboxv2/` |
| Gesammelt wird | nur die Pfade der gewählten Bereiche. Die Stufe wählt die `conftest.py` danach aus |
| Parallel | fast + slow: `-n auto --dist loadfile` (eine Datei bleibt auf einem Worker, `setUpClass` läuft einmal). online: seriell (Ports, Browser, Docker) |
| `TB_HOME` | je Worker ein eigener Ordner unter dem Lauf-`TB_HOME` (F3), gilt für **alle** Bereiche, nicht nur `toolboxv2/tests` (F7). Schreibschutz ebenso |
| Live-Ausgabe | jede Zeile von pytest sofort durchreichen, ungepuffert, Farbe bleibt an. Vor jedem pytest-Lauf eine Kopfzeile: Bereiche, Stufen, Befehl |
| `registry` | eigener pytest-Lauf nach dem Hauptlauf, in `tb-registry/.venv`. Fehlt der Checkout: Zeile „registry übersprungen: kein Checkout unter …“, der Rest läuft (E13) |
| Ohne Checkout (Wheel) | Tests sind nicht im Wheel. → Frage 3 |
| Abhängigkeiten | `pytest-timeout` und `pytest-cov` kommen in die `dev`-Gruppe (F4) |

## 5. Ende und Exit-Code

Am Ende eine Zusammenfassung: je pytest-Lauf passed/failed/errors/skipped, dazu „übersprungene Bereiche“, „ausgeschlossene Dateien“, „zu langsam für fast“.

| Exit | Wann |
|---|---|
| 0 | alle Läufe grün; auch wenn eine Stufe in einem Bereich leer ist (z. B. `manifest --online`) |
| 1 | mindestens ein Test rot oder Sammelfehler |
| 2 | Bedienfehler: unbekannter Bereich, alte `--kwargs`-Form, kein Checkout (Frage 3) |
| 130 | Strg+C: laufendes pytest wird beendet, keine Waisen-Prozesse |

Mehrere Läufe: der höchste Exit-Code gewinnt (130 vor 2 vor 1 vor 0).

## 6. CI (E14)

- `py-check`: nur `tb --test`, also fast + slow aller Bereiche, je Matrix-Zeile.
- Eigener Schritt `tb --test --online`, mit dem Timeout des heutigen icli2-Betriebsschritts. Er ersetzt diesen Schritt.
- Der Integrations-Schritt (`build.yml:779`) entfällt.

## 7. Prüfbar in OODA 3

| # | Prüfung | Gegenprobe |
|---|---|---|
| T1 | Auswahl Bereich × Stufe ergibt genau die erwarteten Nodeids (kleiner Fake-Baum) | Eintrag aus `SLOW` löschen → Test wandert nach fast |
| T2 | Zusatzdatei landet in `manifest`, nicht in `core` | Längster-Pfad-Regel umdrehen → rot |
| T3 | Default = alle Bereiche, fast + slow, ohne online | online-Test im Default → rot |
| T4 | Optionen nach `--` kommen bei pytest an (`-k`, `-x`) | heutiges `args_.extend` → rot |
| T5 | Exit-Codes 0/1/2 und „höchster gewinnt“ | |
| T6 | `registry` ohne Checkout: Hinweis, Rest läuft, Exit 0 | |
| T7 | Live: erste pytest-Zeile kommt an, bevor der Lauf endet | Ausgabe puffern → rot |
| T8 | zwei Worker bekommen verschiedene `TB_HOME` | |
| T9 | Wächter meldet einen unmarkierten 2,5-s-Test, Lauf bleibt grün | |
| T10 | `AUSGESCHLOSSEN`-Dateien werden nicht gesammelt | |

## 8. Fragen Runde 3

| # | Frage | Optionen | Empfehlung |
|---|---|---|---|
| 1 | Wächter bei unmarkiertem Test ≥ 2 s | **a)** nur melden · b) Lauf rot machen · c) in CI rot, lokal melden | **a**: Zeiten schwanken je Rechner, rot erst nach einem Monat Erfahrung |
| 2 | Wurzel-`tests/` (gui_tray, compose, tray, 2 isaa-Dateien) und `llm-gateway/tests` | **a)** neue Bereiche `desktop` (gui_tray + tray), `repo` (compose), die 2 isaa-Dateien zu `isaa`, `llm_gateway` mit eigener venv wie registry · b) draußen lassen, in `AUSGESCHLOSSEN` melden | **a** |
| 3 | `tb --test` ohne Checkout (Wheel) | **a)** Meldung „Tests gibt es nur im Checkout“, Exit 2 · b) Exit 0 mit Hinweis | **a**: ein Testlauf ohne Tests darf nicht grün aussehen |
| 4 | Bereich `clis` enthält `test_manifest_service_manager.py` | **a)** bleibt in `clis` (testet den CLI-Dienst) · b) zu `manifest` | **a** |
