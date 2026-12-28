# Specs: `tb --test` (OODA 2)

> **Source of Truth** für den Testeingang. Entscheidungen E1–E15: [`OODA1_analyse.md`](OODA1_analyse.md) §1/§1b. E16–E19 stehen in §8.
> Kurzfassung für alle: [`konvention.md`](konvention.md). **Stand: freigegeben** (Owner, Runde 3 nach Empfehlung). §9 kam in OODA 3 dazu, um die Tests anzubinden.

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
- **Wächter:** Braucht ein Test ohne slow/online-Eintrag ≥ 2 s, steht er am Ende in einem Block „zu langsam für fast“ (Nodeid + Zeit). Er macht den Lauf **nicht** rot (E16).
- Erstbefüllung von `SLOW`/`ONLINE`: aus der Messung in OODA 1 (286 Nodeids), geprüft in OODA 4.

## 3. Namespace in der Wurzel-`conftest.py` (E2, E10, E11)

Eine Tabelle, ein Ort. Jeder Test gehört zu **genau einem** Bereich. Passen zwei Einträge, gewinnt der längste Pfad (Zusatzdatei vor Ordner).

| Bereich | Pfade | Zusatzdateien (aus anderen Ordnern geholt) |
|---|---|---|
| `core` | `toolboxv2/tests/test_core`, `toolboxv2/tests/*.py` | — |
| `mini` | `toolboxv2/tests/test_mini` | — |
| `web` | `toolboxv2/tests/test_web` | — |
| `isaa` | `toolboxv2/tests/test_isaa`, `tests/test_isaa` (E17), `mods/isaa/extras/telegram_interface/tests`, `mods/isaa/extras/zen`, `mods/isaa/CodingAgent/project_dev_ui`, `mods/isaa/base/chain`, `mods/isaa/model_tool_test.py` (online) (E20), `mods/isaa/base/IntelligentRateLimiter` ohne die F8-Datei (`test_gateway.py`, `zai_test.py`; ganz online) | — |
| `clis` | `toolboxv2/tests/test_clis` | — |
| `exotic` | `toolboxv2/tests/test_exotic` | — |
| `manifest` | `toolboxv2/tb_manifest/tests` | `test_core/test_legacy_env_warning.py`, `test_core/test_tb_home_layout_clean.py`, `test_core/test_manifest_save_env_syntax.py`, `test_mini/test_manifest/` |
| `tb_logger` | `toolboxv2/tb_logger/tests` | — |
| `container` | `toolboxv2/mods/ContainerManager/tests` | — |
| `isaa_ui` | `toolboxv2/mods/isaa/ui/tests` | — |
| `videoflow` | `toolboxv2/mods/videoFlow/tests` ohne die F8-Dateien | — |
| `desktop` | `tests/gui_tray`, `tests/test_tray_start_local_ui.py` (E17) | — |
| `repo` | `tests/test_compose_consistency.py` (E17) | — |
| `kurse` | `toolboxv2/mods/Kurse/tests` (E20) | — |
| `registry` | `tb-registry/tests`, eigene venv, eigener pytest-Lauf | — |
| `llm_gateway` | `llm-gateway/tests`, eigene venv, eigener pytest-Lauf (E17) | — |

- `com` kommt mit tb_com dazu: eine Zeile in dieser Tabelle, sonst nichts.
- **Draußen** (E15): die 8 F8-Dateien und `check_*.py` stehen in einer Liste `AUSGESCHLOSSEN` mit Grund. Sie werden nicht gesammelt. `tb --test` nennt am Ende ihre Zahl.
- Testdateien bleiben reines unittest (E2). Bereich und Stufe setzt die `conftest.py` als Marker (`area_<name>`, `slow`, `online`), nie der Testcode.
- Was in keinem Bereich und nicht in `AUSGESCHLOSSEN` liegt, ist ein Fehler: ein Test prüft das (T11).

## 4. Ausführung (E5, E6)

| Punkt | Regel |
|---|---|
| Arbeitsordner | Repo-Wurzel (dort liegt die Wurzel-`conftest.py`). Heute `toolboxv2/` |
| Gesammelt wird | nur die Pfade der gewählten Bereiche. Die Stufe wählt die `conftest.py` danach aus |
| Parallel | fast + slow: `-n auto --dist loadfile` (eine Datei bleibt auf einem Worker, `setUpClass` läuft einmal). Bereiche in `SPREAD` (Tests ohne geteilten Zustand): `--dist worksteal`. online: seriell (Ports, Browser, Docker) |
| `TB_HOME` | je Worker ein eigener Ordner unter dem Lauf-`TB_HOME` (F3), gilt für **alle** Bereiche, nicht nur `toolboxv2/tests` (F7). Schreibschutz ebenso |
| Live-Ausgabe | jede Zeile von pytest sofort durchreichen, ungepuffert, Farbe bleibt an. Vor jedem pytest-Lauf eine Kopfzeile: Bereiche, Stufen, Befehl |
| `registry` | eigener pytest-Lauf nach dem Hauptlauf, in `tb-registry/.venv`. Fehlt der Checkout: Zeile „registry übersprungen: kein Checkout unter …“, der Rest läuft (E13) |
| Ohne Checkout (Wheel) | Tests sind nicht im Wheel: Meldung „Tests gibt es nur im Checkout“, Exit 2 (E18) |
| Abhängigkeiten | `pytest-timeout` und `pytest-cov` kommen in die `dev`-Gruppe (F4) |

## 5. Ende und Exit-Code

Am Ende eine Zusammenfassung: je pytest-Lauf passed/failed/errors/skipped, dazu „übersprungene Bereiche“, „ausgeschlossene Dateien“, „zu langsam für fast“.

| Exit | Wann |
|---|---|
| 0 | alle Läufe grün; auch wenn eine Stufe in einem Bereich leer ist (z. B. `manifest --online`) |
| 1 | mindestens ein Test rot oder Sammelfehler |
| 2 | Bedienfehler: unbekannter Bereich, alte `--kwargs`-Form, `tb`-Optionen vor `--`, kein Checkout (E18) |
| 130 | Strg+C: laufendes pytest wird beendet, keine Waisen-Prozesse |

Sammelfehler brechen keinen Lauf ab (E23). pytest-Codes werden zuerst übersetzt: 1, 2 (abgebrochen), 3 (interner Fehler) → 1 · 4 (pytest-Bedienfehler, z. B. falsche Option nach `--`) → 2 · 5 (nichts gesammelt) → 0. Danach gewinnt über mehrere Läufe der höchste (130 vor 2 vor 1 vor 0).

**Achtung beim Lesen:** Ein pytest-Abbruch (2) wird also zu tb-Exit 1, nicht zu 2. Exit 2 heißt bei `tb --test` immer: falsch aufgerufen.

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
| T11 | jede Testdatei im Repo liegt in genau einem Bereich oder in `AUSGESCHLOSSEN`; jeder Eintrag in `SLOW`/`ONLINE`/`AUSGESCHLOSSEN` zeigt auf eine vorhandene Datei | neue Testdatei ohne Bereich → rot |
| T12 | CI ruft Tests nur über `tb --test`; kein `pytest tests/integration` | |

## 8. Runde 3 (freigegeben nach Empfehlung → E16–E19)

| # | Frage | Optionen | Empfehlung |
|---|---|---|---|
| 1 | Wächter bei unmarkiertem Test ≥ 2 s | **a)** nur melden · b) Lauf rot machen · c) in CI rot, lokal melden | **a**: Zeiten schwanken je Rechner, rot erst nach einem Monat Erfahrung |
| 2 | Wurzel-`tests/` (gui_tray, compose, tray, 2 isaa-Dateien) und `llm-gateway/tests` | **a)** neue Bereiche `desktop` (gui_tray + tray), `repo` (compose), die 2 isaa-Dateien zu `isaa`, `llm_gateway` mit eigener venv wie registry · b) draußen lassen, in `AUSGESCHLOSSEN` melden | **a** |
| 3 | `tb --test` ohne Checkout (Wheel) | **a)** Meldung „Tests gibt es nur im Checkout“, Exit 2 · b) Exit 0 mit Hinweis | **a**: ein Testlauf ohne Tests darf nicht grün aussehen |
| 4 | Bereich `clis` enthält `test_manifest_service_manager.py` | **a)** bleibt in `clis` (testet den CLI-Dienst) · b) zu `manifest` | **a** |

| # | Entscheidung |
|---|---|
| E16 | Wächter meldet nur, macht nicht rot |
| E17 | neue Bereiche `desktop`, `repo`, `llm_gateway` (eigene venv); Wurzel-`tests/test_isaa` → `isaa` |
| E18 | ohne Checkout: Meldung, Exit 2 |
| E19 | `test_manifest_service_manager.py` bleibt in `clis` |

## 9. Schnittstelle für die Tests (OODA 3)

`tb --test` wird in `main_runner` **vor** dem Runner-Split und vor jedem App-Start behandelt (`registry` ist auch ein Runner-Name). Alles nach `--test` gehört dem Testeingang.

**Wurzel-`conftest.py`** (Namespace, E10):

| Name | Inhalt |
|---|---|
| `AREAS` | `dict` Bereich → Tupel repo-relativer Pfade (Ordner oder Datei), Reihenfolge = Default-Reihenfolge |
| `OWN_RUN` | `dict` Bereich → (Arbeitsordner, venv-Ordner), repo-relativ: `registry`, `llm_gateway` |
| `SLOW`, `ONLINE` | `frozenset` von Nodeid-Präfixen (Datei, `Datei::Klasse`, ganze Nodeid oder Ordner) |
| `EXCLUDED` | `dict` Pfad → Grund |
| `SLOW_LIMIT_S` | `2.0` |
| `area_of(relpath, areas=AREAS)` | Bereich oder `None`; längster Pfad gewinnt |
| `tier_of(nodeid, slow=SLOW, online=ONLINE)` | `"fast"`, `"slow"` oder `"online"`; online vor slow |
| pytest-Optionen | `--tb-areas=a,b` (Default: alle ohne `OWN_RUN`; unbekannter Name → pytest-Bedienfehler mit der Liste der Bereiche), `--tb-tiers=fast,slow` (Default), `--tb-slow-limit=<s>` |
| Ausgabe am Ende | Block `zu langsam für fast:` mit Nodeid + Zeit; Zeile `ausgeschlossen: <n> Dateien` |
| `TB_HOME` | je Worker `<Lauf-TB_HOME>/<worker-id>`; ohne xdist `<Lauf-TB_HOME>/main`. Immer gesetzt, auch wenn vorher eins gesetzt war |

**`toolboxv2/__main__.py`:**

| Name | Verhalten |
|---|---|
| `TbTestUsageError` | Bedienfehler → Meldung auf stderr, Exit 2 |
| `load_test_namespace(repo_root)` | lädt `repo_root/conftest.py`; fehlt sie oder `AREAS` → `TbTestUsageError` (E18) |
| `parse_test_argv(argv, areas)` | → `TbTestRequest(areas, tiers, pytest_args)`, alles Tupel; Bereiche in Tabellen-Reihenfolge |
| `build_test_runs(request, repo_root, ns, python=sys.executable)` | → `(runs, notices)`; `runs` = Liste `TbTestRun(label, cmd, cwd, env)` |
| `run_test_runs(runs, notices, out=sys.stdout)` | Kopfzeile je Lauf, Zeilen live nach `out`, Hinweise und Zusammenfassung am Ende; gibt den Exit-Code zurück |
| `combine_exit_codes(codes)` | höchster nach 130 > 2 > 1 > 0; leer → 0 |
| `run_test_command(argv, repo_root, out=sys.stdout)` | alles zusammen; gibt den Exit-Code zurück |

- Läufe: einer für fast/slow (parallel), einer für online (seriell), je einer pro gewähltem `OWN_PROCESS`-Bereich (E21, fast/slow, parallel) und je einer pro gewähltem `OWN_RUN`-Bereich (nur bei fast/slow).
- `OWN_RUN`-Bereich ohne Checkout oder ohne venv: Hinweis `<bereich> übersprungen: …`, kein Lauf.

## 10. Fund aus OODA 3 (F9) und Frage Runde 4

T11 hat beim Schreiben 7 Testdateien gefunden, die heute **nirgends** laufen (OODA 1 hat sie übersehen). Gemessen mit pytest:

| Datei | Ergebnis |
|---|---|
| `mods/Kurse/tests/test_store.py` | 13 grün |
| `mods/isaa/extras/telegram_interface/tests/test_telegram_interface.py` | 43 grün |
| `mods/isaa/extras/zen/test_zen_plus.py` | 137 grün |
| `mods/isaa/CodingAgent/project_dev_ui/test_db.py` | 15 grün |
| `mods/isaa/base/chain/test_chain_tools.py` | 44 grün, **21 rot** |
| `mods/isaa/model_tool_test.py` | 1 grün, 19 s; Skript für echtes Ollama |
| `mods/TestWidget/wiget_test.py` | 0 Tests |

| Frage | Optionen | Empfehlung |
|---|---|---|
| Wohin damit? | **a)** Kurse → neuer Bereich `kurse`; telegram, zen, CodingAgent, chain → `isaa` (die 21 roten werden sichtbar); `model_tool_test.py` → `isaa`, online; `wiget_test.py` → `AUSGESCHLOSSEN` („keine Tests“) · b) alle 7 nach `AUSGESCHLOSSEN` | **a** |

**Entschieden: a** (E20). `kurse` steht in `ALL_AREAS` des Tests; `wiget_test.py` steht in `AUSGESCHLOSSEN`.

## 11. Nach OODA 3

| # | Entscheidung |
|---|---|
| E20 | F9 nach Empfehlung a |
| E21 | `tb_logger` und `kurse` bekommen je einen **eigenen pytest-Lauf** (gleiche venv), Folge von README-Regel 11: tb_logger D1; `kurse` ersetzt beim Import `sys.modules["toolboxv2"]` (in OODA 4 gefunden). Tabelle `OWN_PROCESS` im Namespace. Bestätigt mit der Freigabe von OODA 4 |
| E22 | F11: `tests/gui_tray/test_tauri_cli_and_onboarding.py` nutzt `monkeypatch.setattr` statt `subprocess.run` global zu ersetzen |
| E23 | Jeder pytest-Lauf von `tb --test` läuft mit `--continue-on-collection-errors`: ein Sammelfehler bleibt rot (Exit 1), die übrigen Tests laufen trotzdem, seriell wie parallel |

| E24 | OODA 5: Wächter-Tests für B1 (Abbruch ohne übrige Prozesse) und B2 (eigene venv sammelt eigenen Baum) in `test_testeingang_waechter.py`; Testing-Guide Regel 13 „Der Test ist die Handprüfung“ |

Tests sind **eingefroren** (Owner): `test_testeingang.py` seit OODA 3, `test_testeingang_waechter.py` seit OODA 5 (E24).
