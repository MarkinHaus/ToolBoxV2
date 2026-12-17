# OODA 4 Bericht: `tb --test`

> Grundlage: [`specs.md`](specs.md) (E1–E21), eingefrorene Tests `toolboxv2/tests/test_core/test_testeingang.py`. Master: `6d8b7a7`.
> **Stand: freigegeben** (Owner, mit Frage 1 = a, Frage 2 = a; E21 bestätigt). Nachtrag in §7.

## 1. Ergebnis

| Prüfung | Ergebnis |
|---|---|
| Eingefrorene Tests (59, 173 Subtests) | **59/59 grün** |
| Gegenproben (Code kaputt → Test rot) | **13/13 rot**: T1, T2, T3, T3b, T4, T5, T6, T7 (Ausgabe puffern), T8, T9, T10, T11, E18 |
| Gate: alter CI-Befehl auf master vs. `tb --test` auf dem Branch, gleiche Tests | Gemeinsam 5048 Tests: **neu rot 4, alle F11**; neu grün 59 (die Testeingang-Tests). Zeit: alt **847 s** seriell → neu **142 s** (Hauptlauf 112 s, tb_logger 23 s, kurse 7 s; 4 Kerne) |
| Nur im neuen Lauf (neue Bereiche) | 699 Tests: 664 grün, 35 rot = 21 chain (F9 bekannt), 8 videoFlow (Extras `elevenlabs`/`fal_client` fehlen, Setup-Fehler), 4 F11, 2 alt |
| Nur im alten Lauf | 259 Tests: jetzt Stufe online, nicht im Default |
| `tb --test manifest --fast` | 138 grün in 7 s; Kopfzeile, Live-Ausgabe, Zusammenfassung |
| `tb --test --online` | läuft; Exit 1 durch F10 (inzwischen auf master behoben, nicht erneut gemessen) |
| Schreibschutz | meldet eine neue Datei im Checkout weiterhin (Gegenprobe: Exit 1) |

## 2. Was gebaut wurde

| Datei | Änderung |
|---|---|
| `conftest.py` (Wurzel) | Namespace `AREAS`, `OWN_RUN`, `OWN_PROCESS`, `EXCLUDED`, `SLOW`, `ONLINE`; `area_of`, `tier_of`; Optionen `--tb-areas/--tb-tiers/--tb-slow-limit`; Auswahl, Marker, Wächter; `TB_HOME` je Worker + Schreibschutz + `TB_EMBED_LOCAL=0` für **alle** Bereiche (F3, F7) |
| `toolboxv2/tests/conftest.py` | Isolation, Schreibschutz, Embed-Schalter → Wurzel (eine Regel, ein Ort). `pytest_xdist_make_scheduler` entfernt: gab immer `LoadScheduling` zurück und hat `--dist loadfile` still ersetzt |
| `toolboxv2/__main__.py` | `tb --test` vor Runner-Split und App-Start; `parse_test_argv`, `build_test_runs`, `run_test_runs`, `combine_exit_codes`, `run_test_command`. Alter Block (`--kwargs`, `args_.extend` → `None`, F1/F2) und `run_tests` gelöscht |
| `.github/workflows/build.yml` | `py-check`: `tb --test`; online-Schritt `tb --test --online` (ersetzt icli2-Betriebsschritt); Job `integration-tests` gelöscht (F6) |
| `pyproject.toml` | `dev` + `pytest-timeout`, `pytest-cov` (F4) |
| `flows/isaa/icli.py` | Aufrufer `--test --kwargs 0=-x` → `--test -- -x` |
| Doku | `konvention.md` (Stand umgesetzt), `AGENTS.md`, `README.md` Regel 13, `tb_manifest`/`tb_logger` `02_entwickeln.md` → `tb --test <bereich>` |

## 3. Änderungen an eingefrorenen Tests

| Test | Änderung | Freigabe |
|---|---|---|
| `test_live_output` | Marker `'ers'+'te'`/`'zwe'+'ite'`: die Kopfzeile zeigt den Befehl, dort standen sie schon | Owner, OODA 4 |
| `ALL_AREAS` | `kurse` (E20) | Owner, vor dem Einfrieren |

## 4. Funde

| # | Fund | Stand |
|---|---|---|
| F9 | 7 Testdateien liefen nirgends | E20, umgesetzt |
| F10 | master `e39e906`: `adapters/setup.py` importiert `strata`, Datei fehlte → 11 Testmodule nicht importierbar; serieller CI-Lauf bricht nach 11 s ab | **auf master behoben** (`6d8b7a7`) |
| F11 | `tests/gui_tray/test_tauri_cli_and_onboarding.py:48` setzt `tauri_cli.subprocess.run = …` ohne `monkeypatch` → globales `subprocess.run` im Worker ersetzt, in den zwei Gate-Läufen 7 bzw. 8 spätere Tests rot (je nach Worker-Verteilung, u. a. `test_core`, `tb_manifest/test_isolation`), Schreibschutz stürzt ab. Lief bisher nirgends, ist jetzt Bereich `desktop` | **gemeldet**, Frage 1 |
| F12 | Ein Test schreibt `docs/.docs_index.json` (15 MB) ins Checkout, auch auf master; der Schreibschutz meldet es | gemeldet |
| F13 | `kurse/tests/test_store.py` ersetzt beim Import `sys.modules["toolboxv2"]` | E21: eigener Prozess |
| F14 | Ein serieller pytest-Lauf (online) bricht bei Sammelfehlern ab, der parallele läuft weiter. Exit ist beide Male 1, die Zahl der gelaufenen Tests nicht | Frage 2 |
| F15 | Wächter meldete 13 unmarkierte Tests ≥ 2 s (u. a. `test_mcp/test_server.py::…test_call_tool_unknown` 39 s) | in `SLOW` eingetragen |

## 5. Nicht geprüft (OODA 5)

| Was | Warum |
|---|---|
| Windows, macOS | kein Rechner hier |
| `tb --test` aus dem Wheel (E18) | nur als Test mit fehlender `conftest.py`, nicht mit echtem Wheel |
| `registry`, `llm_gateway` mit venv | hier keine venv → beide übersprungen mit Hinweis |
| CI-Lauf auf GitHub | erst nach Merge |
| online vollständig | nach F10-Fix nicht erneut gelaufen; viele online-Tests brauchen Netz, das hier gesperrt ist |

## 6. Fragen

| # | Frage | Optionen | Empfehlung |
|---|---|---|---|
| 1 | F11 | **a)** 1 Zeile im Test: `monkeypatch.setattr(tauri_cli.subprocess, "run", …)` · b) `desktop` in `OWN_PROCESS` · c) so lassen | **a** |
| 2 | F14 | **a)** alle Läufe mit `--continue-on-collection-errors`: Sammelfehler bleiben rot, die übrigen Tests laufen trotzdem · b) so lassen | **a** |
| 3 | E21 (`tb_logger`, `kurse` im eigenen Prozess) | bestätigen | ja |

## 7. Nachtrag nach der Freigabe

| # | Umsetzung | Prüfung | Gegenprobe |
|---|---|---|---|
| E22 (F11) | `test_frontend_build_baut_im_paketroot_und_installiert_subpakete`: Parameter `monkeypatch`, `monkeypatch.setattr(tauri_cli.subprocess, "run", …)` | gui_tray-Datei + `test_cli_version` + `test_gitignore` im selben Prozess: 14 grün | alte Zeile: dieselbe Folge gab `'_Run' object has no attribute 'stdout'` |
| E23 (F14) | `--continue-on-collection-errors` in allen Läufen (`build_test_runs`) | seriell mit 1 Sammelfehler: 13 grün + 1 error, Exit 1; parallel: 14 grün + 1 error, Exit 1 | ohne Schalter seriell: `1 error`, kein Test lief |

**Gate danach** (gleiche Baseline `6d8b7a7`): gemeinsam 5048 Tests, **neu rot: 0**. Nur im neuen Lauf: 31 rot (vorher 35; die 4 F11-Opfer sind weg). Hauptlauf 108 s, tb_logger 23 s, kurse 5 s.
