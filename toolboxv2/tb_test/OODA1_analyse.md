# OODA 1 — Ist-Analyse tb_test (`tb test`)

Stand: `origin/master` = `c7e2ec6` (enthält die Test-Beschleunigung: Volllauf seriell 5142 s → 576 s).
Ziel (Owner): **`tb test` wird die einzige Anlaufstelle zum Testen.**

## 1. Vorgaben des Owners (werden in OODA 2 zu E-Nummern)

| # | Vorgabe |
|---|---|
| V1 | `tb test` ist die einzige Anlaufstelle: für Menschen, Agenten und CI |
| V2 | Stufen wählbar: **fast**, **slow**, **online** |
| V3 | Bereiche gezielt wählbar: `tb_logger`, `manifest`, `com`, `core`, `web` … |
| V4 | Default: **alle** Bereiche |
| V5 | Die Einteilung (Bereich, Stufe) steht als **Namespace in `conftest.py`**, die Testdateien bleiben reines unittest |

## 2. Wie heute getestet wird

| Wer | Befehl | Was läuft | Problem |
|---|---|---|---|
| Mensch | `tb --test` (Flag, kein Unterbefehl) | `pytest tests -n auto -ra` in `toolboxv2/` | siehe F1–F4 |
| Mensch | `tb test` | — | `Unknown command: 'test'` (geprüft) |
| CI `py-check` (12er-Matrix) | `python -m pytest toolboxv2/tests/ -m "not icli2_betrieb"` | nur `toolboxv2/tests`, seriell | Paket-Tests fehlen (F5) |
| CI `icli2 Betriebstests` | `pytest …/test_icli2_widget_betrieb.py -m icli2_betrieb --timeout=120` | 1 Datei | eigener Marker statt Stufe |
| CI Integration | `tb --test -n test \|\| pytest tests/integration/ \|\| true` + `continue-on-error` | — | kann nie rot werden (F6) |
| Agent nach tb_way | `python -m unittest discover -s toolboxv2/<paket>/tests -t .` + gezielte pytest-Dateien (`02_entwickeln.md`) | je Paket | Dateiliste je Paket von Hand gepflegt |
| Agent (Analyse-Session) | CI-Befehl kopiert + `MOCK_EXTERNAL_SERVICES=true IS_OFFLINE_DB=true --timeout=180` | `toolboxv2/tests` | jeder Agent erfindet den Befehl neu |
| Agent/Mensch | `python check_*.py` einzeln | 21 Skripte in `isaa/extras/icli2/tests` | kein Runner, kein Ergebnis-Format |

## 3. Wo Tests liegen (alle per pytest gemessen, Linux, 4 Kerne)

| Ort | Stil | Tests | Zeit | In CI? | Stand |
|---|---|---|---|---|---|
| `toolboxv2/tests` (`test_core`, `test_mini`, `test_web`, `test_isaa`, `test_clis`, `test_exotic`) | unittest + pytest-Funktionen | 5229 | 576 s seriell; fast-Teil 57 s mit `-n 4` | ja | ~190 rot (alt) |
| `toolboxv2/tb_manifest/tests` | unittest, eingefroren | 83 | 9 s | **nein** | grün |
| `toolboxv2/tb_logger/tests` | unittest, eingefroren (OODA 3) | 49 | 10 s | **nein** | rot **gewollt** (Code fehlt bis OODA 4) |
| `mods/ContainerManager/tests` | unittest | 142 | 3 s | **nein** | grün |
| `mods/isaa/ui/tests` | — | 38 | 1 s | **nein** | grün |
| `mods/videoFlow/tests` | — | 12 Dateien | — | nein | Import-Fehler: `cv2`, `reportlab` (Extras) |
| `mods/isaa/base/IntelligentRateLimiter`, `mods/isaa/extras/toolkit` | Tests neben dem Code | 5 Dateien | — | nein | Import-Fehler (`litellm`; `IsisSession` existiert nicht) |
| `tests/` (Repo-Wurzel) | gemischt | 58 | 4 s | nein | 3 Playwright-Fehler |
| `tb-registry/tests`, `llm-gateway/tests` | eigene Projekte, eigene venv | 8 + 3 Dateien | — | nein | nicht gemessen |
| `mods/isaa/extras/icli2/tests/check_*.py` | Skripte | 21 | — | nein | kein Runner |

Zusätzlich gehören Tests aus `toolboxv2/tests` fachlich zu Paketen, z. B. tb_manifest: `test_core/test_legacy_env_warning.py`, `test_tb_home_layout_clean.py`, `test_manifest_save_env_syntax.py`, `test_mini/test_manifest/` (`02_entwickeln.md`).

## 4. Konfiguration heute

| Datei | Wirkt auf | Inhalt |
|---|---|---|
| `conftest.py` (Wurzel) | **alle** Pfade | Marker `requires_minio`, `requires_llm`, `integration`, `real_app`; CI-Mocks (MinIO, LiteLLM) |
| `toolboxv2/tests/conftest.py` | nur `toolboxv2/tests` | `TB_HOME`-Isolation, Schreibschutz, App-Reset je Test, `TB_EMBED_LOCAL=0`, Marker `serial` |
| `pyproject.toml [tool.pytest.ini_options]` | alle | `asyncio_mode=auto`, Marker `icli2_betrieb`; **keine** `testpaths` |
| `pyproject.toml [dependency-groups] dev` | — | `pytest`, `pytest-xdist`, `pytest-asyncio`; **fehlt:** `pytest-timeout`, `pytest-cov` |

Fast/slow/online gibt es noch nicht. Messbasis aus der Beschleunigung: 286 Tests ≥ 2 s bzw. Live/E2E (Liste liegt vor).

## 5. Funde

| # | Fund | Beleg | Stand |
|---|---|---|---|
| F1 | `tb --test` verwirft alle Argumente: `args_.extend([...])` liefert `None` → `run_tests(args=None)` → immer `-n auto -ra`. `-x`, `--cov`, `--kwargs` kommen nie an | `__main__.py:1513,1519` | OODA 4 |
| F2 | `tb --test` bricht ohne `tb-registry`-Checkout mit `exit(1)` ab, auch für toolboxv2-Tests | `__main__.py:1498` | OODA 4 |
| F3 | `tb --test` läuft mit `-n auto`, aber alle xdist-Worker teilen dasselbe `TB_HOME` (die Sperr-Env wird vererbt) | `tests/conftest.py:22` | OODA 4 |
| F4 | `--cov` braucht `pytest-cov`, das in `dev` fehlt | `pyproject.toml:343` | OODA 4 |
| F5 | Paket-Tests (`tb_manifest`, `tb_logger`, `ContainerManager`, `isaa/ui`) laufen in keiner CI | `build.yml:156` | OODA 4 |
| F6 | Der Integrations-Schritt kann nie rot werden (`\|\| true` + `continue-on-error`); `tests/integration/` existiert nicht | `build.yml:779` | OODA 4 |
| F7 | Paket-Tests unter pytest ohne `TB_HOME`-Isolation und Schreibschutz: die greifen nur in `toolboxv2/tests` | Conftest-Geltung | OODA 4 |
| F8 | 4 Testorte sind kaputt (fehlende Extras, `IsisSession` existiert nicht) | §3 | gemeldet |

## 6. Fragen an den Owner (je mit Empfehlung)

| # | Frage | Optionen | Empfehlung |
|---|---|---|---|
| 1 | Wo liegt der Code von `tb test`? | **a)** eigener Baustein `toolboxv2/tb_test/` (Runner + Namespace-Tabelle, eigene Specs/Tests, wie tb_manifest) · b) `utils/clis/test_cli.py` | **a** |
| 2 | Welche `conftest.py` trägt die Namespaces? | **a)** Wurzel-`conftest.py`: sieht alle Testorte · b) `toolboxv2/tests/conftest.py`: sieht nur diesen Ordner | **a**; die Tabelle selbst als Daten in `tb_test`, die conftest liest sie |
| 3 | Wie wird ein Test einem Bereich zugeordnet? | **a)** über Pfade plus Zusatzdateien; ein Test darf in mehreren Bereichen sein · b) nur Pfade | **a** (tb_manifest braucht Dateien aus `toolboxv2/tests`) |
| 4 | Was heißt **online**? | a) braucht Netz · **b)** braucht Netz **oder** ein externes Programm/Dienst (Browser, Docker, MinIO, echtes LLM, echter Server-Start) | **b** |
| 5 | Grenze **fast/slow** | 1 s / **2 s** / 5 s (fast-Teil seriell: 68 / 114 / 184 s) | **2 s**; ein Wächter meldet unmarkierte Tests über der Grenze |
| 6 | Default-Stufen bei `tb test` (Bereiche = alle, V4) | a) fast+slow+online · **b)** fast+slow, online nur mit `--online` · c) nur fast | **b**: offline immer lauffähig |
| 7 | Pakete mit eingefrorenen roten Tests (jetzt tb_logger) | **a)** Status „in Arbeit“ in der Tabelle → nicht im Default, gezielt mit `tb test tb_logger` · b) immer dabei | **a** |
| 8 | Runner | **a)** pytest für alle Orte (Testcode bleibt unittest) · b) je Paket `unittest discover` | **a** (geprüft: tb_manifest läuft unter pytest, 83 grün) |
| 9 | Parallel | **a)** `-n auto --dist loadfile` mit `TB_HOME` je Worker (F3); slow/online seriell · b) immer seriell | **a** (gemessen: gleiche Fehlerliste wie seriell) |
| 10 | Altes `tb --test` und CI | **a)** `tb --test` → Hinweis „nutze `tb test`“ und Weiterleitung; CI ruft nur noch `tb test …`; Integrations-Schritt löschen · b) Flag löschen | **a** |
| 11 | Außerhalb des Scopes? | `tb-registry`, `llm-gateway` (eigene venv), `check_*.py`, die kaputten Orte (F8) | erst draußen; Bereiche später nachtragen |

## 7. Zwischenschritte danach

| OODA | Ergebnis | Gate |
|---|---|---|
| 2 Specs | `tb_test/specs.md`: CLI (`tb test [bereich …] [--fast\|--slow\|--online] [-k] [-x] [--serial]`), Namespace-Tabelle, Stufen-Regeln, Ausgabe, Exit-Codes | Specs freigeben |
| 3 Tests | `tb_test/tests/`: Auswahl (Bereich × Stufe), Exit-Code, Weiterleitung `tb --test`, `TB_HOME` je Worker, Wächter | Tests freigeben |
| 4 Bauen | Runner, Wurzel-`conftest.py`, `__main__.py`, CI auf `tb test`, `tb_way`-Doku | OODA 4 freigeben |
| 5 Betrieb | `tb test` im Checkout, aus dem Wheel, unter Windows, in CI; Vergleich gegen die Baseline: „neu rot: 0“ | OODA 5 freigeben |
