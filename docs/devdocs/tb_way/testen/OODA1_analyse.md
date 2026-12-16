# OODA 1 — Ist-Analyse: Testen über `tb --test`

Stand: `origin/master` = `c7e2ec6` (enthält die Test-Beschleunigung: Volllauf seriell 5142 s → 576 s).
Ziel (Owner): **`tb --test` wird die einzige Anlaufstelle zum Testen.** Kein eigener Baustein: die Logik bleibt im bestehenden `tb --test`.
Die Konvention steht in [`konvention.md`](konvention.md).

## 1. Entscheidungen (Runde 1)

| # | Entscheidung |
|---|---|
| E1 | `tb --test` ist die einzige Anlaufstelle: für Menschen, Agenten und CI. Es gibt keinen Unterbefehl `tb test` und keinen Baustein `tb_test` |
| E2 | Drei Stufen: **fast**, **slow**, **online** (= Live-/Betriebstests, `testing_guide.md` Regel 9) |
| E3 | Grenze fast/slow: **2 s** je Test |
| E4 | Default: **alle Bereiche**, Stufen **fast + slow**. online nur auf Anfrage |
| E5 | Bereiche gezielt wählbar (`tb_logger`, `manifest`, `com`, `core`, `web` …) |
| E6 | Bereich und Stufe stehen als **Namespace in `conftest.py`**. Die Testdateien bleiben reines unittest |
| E7 | **Parallel** ausführen, mit **Live-Ausgabe im Terminal**: nichts verschlucken. Der heutige `run_tests` streamt pytest bereits Zeile für Zeile, das bleibt |
| E8 | Die Konvention steht in `tb_way/testen/konvention.md`, `AGENTS.md` verweist darauf |

## 1b. Entscheidungen (Runde 2: Fragen aus §6)

| # | Frage | Entscheidung |
|---|---|---|
| E9 | 1 Aufruf | `tb --test [bereich …] [--fast\|--slow\|--online]`; pytest-Optionen nach `--` |
| E10 | 2 Ort | Namespace in der **Wurzel-`conftest.py`** |
| E11 | 3 Bereiche | `core`, `mini`, `web`, `isaa`, `clis`, `exotic`, `manifest`, `tb_logger`, `container`, `isaa_ui`, `videoflow`, `registry`; `com` kommt mit tb_com |
| E12 | 4 tb_logger | **im Default**: die Umsetzung ist fast fertig (Owner). Kein Status „in Arbeit“ |
| E13 | 5 registry ohne Checkout | Hinweis, Bereich überspringen, der Rest läuft |
| E14 | 6 CI | nur noch `tb --test …`; online als eigener Schritt; toter Integrations-Schritt entfällt |
| E15 | 7 F8, `check_*.py` | bleiben draußen, F8 nur gemeldet; die 20 grünen Tests daneben bekommen einen Bereich (`videoflow`; IntelligentRateLimiter → `isaa`, online) |

## 2. Wie heute getestet wird

| Wer | Befehl | Was läuft | Problem |
|---|---|---|---|
| Mensch | `tb --test` | `pytest tests -n auto -ra` in `toolboxv2/`, Ausgabe live | F1–F4 |
| CI `py-check` (12er-Matrix) | `python -m pytest toolboxv2/tests/ -m "not icli2_betrieb"` | nur `toolboxv2/tests`, seriell | F5 |
| CI `icli2 Betriebstests` | `pytest …/test_icli2_widget_betrieb.py -m icli2_betrieb --timeout=120` | 1 Datei | eigener Marker statt Stufe online |
| CI Integration | `tb --test -n test \|\| pytest tests/integration/ \|\| true` + `continue-on-error` | — | F6 |
| Agent nach tb_way | `python -m unittest discover -s toolboxv2/<paket>/tests -t .` + gezielte pytest-Dateien (`tb_manifest/02_entwickeln.md`) | je Paket | Dateiliste je Paket von Hand |
| Agent (Analyse-Session) | CI-Befehl kopiert + `MOCK_EXTERNAL_SERVICES=true IS_OFFLINE_DB=true --timeout=180` | `toolboxv2/tests` | jeder Agent erfindet den Befehl neu |
| Agent/Mensch | `python check_*.py` einzeln | 21 Skripte in `mods/isaa/extras/icli2/tests` | kein Runner, kein Ergebnis-Format |

## 3. Wo Tests liegen (per pytest gemessen, Linux, 4 Kerne)

| Ort | Tests | Zeit | In CI? | Stand |
|---|---|---|---|---|
| `toolboxv2/tests` (`test_core`, `test_mini`, `test_web`, `test_isaa`, `test_clis`, `test_exotic`) | 5229 | 576 s seriell; fast-Teil 57 s mit `-n 4` | ja | ~190 rot (alt) |
| `toolboxv2/tb_manifest/tests` (eingefroren) | 83 | 9 s | **nein** | grün |
| `toolboxv2/tb_logger/tests` (eingefroren, OODA 3) | 49 | 10 s | **nein** | rot **gewollt** bis OODA 4 |
| `mods/ContainerManager/tests` | 142 | 3 s | **nein** | grün |
| `mods/isaa/ui/tests` | 38 | 1 s | **nein** | grün |
| `tests/` (Repo-Wurzel) | 58 | 4 s | nein | 3 Fehler (F8) |
| `tb-registry/tests` | 8 Dateien | — | nein | eigene venv; heute Teil von `tb --test` |
| `llm-gateway/tests` | 3 Dateien | — | nein | eigene venv |
| `mods/videoFlow/tests` | 26 | 1 s | nein | 14 grün, 2 rot, 10 Fehler (F8) |
| `mods/isaa/base/IntelligentRateLimiter` (Tests neben dem Code) | 9 | 1 s | nein | 6 grün, 2 rot, 1 Fehler (F8); ruft `api.z.ai` → online |
| `mods/isaa/extras/toolkit` | 2 Dateien | — | nein | beide kaputt (F8) |
| `mods/isaa/extras/icli2/tests/check_*.py` | 21 Skripte | — | nein | kein pytest-Test |

Fachlich zu tb_manifest gehören auch `test_core/test_legacy_env_warning.py`, `test_tb_home_layout_clean.py`, `test_manifest_save_env_syntax.py` und `test_mini/test_manifest/`. Ein Bereich ist also mehr als ein Ordner.

## 4. Konfiguration heute

| Datei | Wirkt auf | Inhalt |
|---|---|---|
| `conftest.py` (Wurzel) | **alle** Pfade | Marker `requires_minio`, `requires_llm`, `integration`, `real_app`; CI-Mocks |
| `toolboxv2/tests/conftest.py` | nur `toolboxv2/tests` | `TB_HOME`-Isolation, Schreibschutz, App-Reset, `TB_EMBED_LOCAL=0`, Marker `serial` |
| `pyproject.toml` | alle | `asyncio_mode=auto`, Marker `icli2_betrieb`; keine `testpaths`; `dev` ohne `pytest-timeout`, `pytest-cov` |

Freie CLI-Namen (geprüft gegen `__main__.py`): `--fast`, `--slow`, `--online`. Belegt: `-n` (= `--name`), `--kwargs`.

## 5. Funde

| # | Fund | Beleg | Stand |
|---|---|---|---|
| F1 | `tb --test` verwirft alle Argumente: `args_.extend([...])` liefert `None` → immer `-n auto -ra`; `-x`, `--cov`, `--kwargs` kommen nie an | `__main__.py:1513,1519` | OODA 4 |
| F2 | `tb --test` bricht ohne `tb-registry`-Checkout mit `exit(1)` ab, auch für toolboxv2-Tests | `__main__.py:1498` | OODA 4 |
| F3 | Alle xdist-Worker teilen dasselbe `TB_HOME` (die Sperr-Env wird vererbt) | `tests/conftest.py:22` | OODA 4 |
| F4 | `--cov` braucht `pytest-cov`, das in `dev` fehlt | `pyproject.toml:343` | OODA 4 |
| F5 | Paket-Tests laufen in keiner CI | `build.yml:156` | OODA 4 |
| F6 | Integrations-Schritt kann nie rot werden; `tests/integration/` existiert nicht | `build.yml:779` | OODA 4 |
| F7 | Paket-Tests haben unter pytest weder `TB_HOME`-Isolation noch Schreibschutz: die gelten nur in `toolboxv2/tests` | Conftest-Geltung | OODA 4 |
| F8 | Kaputte Orte, siehe Tabelle unten | Lauf | gemeldet |

**F8 im Einzelnen**: 8 Dateien mit Sammelfehlern, nicht behoben. Ohne `--continue-on-collection-errors` bricht pytest den ganzen Ordner ab, dann laufen auch die 20 grünen Tests daneben nicht:

| Ort | Fehler | Ursache |
|---|---|---|
| `mods/videoFlow/tests/engine/generators/test_pdf_generator.py` (+2 weitere) | `No module named 'reportlab'` | Extra nicht installiert |
| `mods/videoFlow/tests/engine/generators/test_clip_generator.py` | `No module named 'cv2'` | Extra nicht installiert |
| `mods/isaa/base/IntelligentRateLimiter/test_minimax_provider.py` | `No module named 'litellm'` | Extra nicht installiert |
| `mods/isaa/extras/toolkit/test_isis_login.py`, `test_scraping.py` | `cannot import name 'IsisSession'` | Klasse gibt es nicht mehr: Test veraltet |
| `tests/test_app/playwright_test/test_assets/test_email_witing_list.py` (3 Tests) | Fixture-Fehler | Playwright-Skript, kein pytest-Test |

## 6. Fragen Runde 2 (beantwortet → E9–E15)

| # | Frage | Optionen | Empfehlung |
|---|---|---|---|
| 1 | Aufruf | **a)** `tb --test [bereich …] [--fast\|--slow\|--online]`; pytest-Optionen nach `--` (`tb --test manifest -- -x -k loader`) · b) Bereiche über `--kwargs` wie heute | **a** |
| 2 | In welcher `conftest.py` steht der Namespace? | **a)** Wurzel: sieht alle Testorte · b) `toolboxv2/tests/conftest.py`: sieht nur diesen Ordner | **a** |
| 3 | Bereichsliste (erste Fassung) | `core`, `mini`, `web`, `isaa`, `clis`, `exotic` (Unterordner von `toolboxv2/tests`) · `manifest`, `tb_logger`, `container`, `isaa_ui`, `videoflow` (Paket-Tests + zugehörige Dateien) · `registry` (eigene venv). `com` kommt mit tb_com dazu | so übernehmen |
| 4 | Bereich mit gewollt roten Tests (tb_logger bis OODA 4) | **a)** Status „in Arbeit“ → nicht im Default, gezielt mit `tb --test tb_logger` · b) immer dabei | **a** |
| 5 | `registry` ohne Checkout (Wheel-Installation) | **a)** Hinweis + überspringen, Rest läuft · b) Abbruch wie heute | **a** |
| 6 | CI | **a)** CI ruft nur noch `tb --test …` (fast+slow je Matrix, online in eigenem Schritt); toter Integrations-Schritt fällt weg | **a** |
| 7 | F8 und `check_*.py` | **a)** die 8 kaputten Dateien und `check_*.py` bleiben draußen, F8 wird nur gemeldet; die 20 grünen Tests daneben bekommen einen Bereich (`videoflow`; IntelligentRateLimiter → `isaa`, Stufe online) · b) F8 jetzt mit reparieren | **a** |

## 7. Zwischenschritte danach

| OODA | Ergebnis | Gate |
|---|---|---|
| 2 Specs | [`specs.md`](specs.md): Aufruf, Namespace-Tabelle, Stufen-Regeln, Live-Ausgabe, Exit-Codes | Specs freigeben |
| 3 Tests | Auswahl (Bereich × Stufe), Exit-Code, Live-Ausgabe, `TB_HOME` je Worker, Wächter für die 2-s-Grenze | Tests freigeben |
| 4 Bauen | `tb --test` in `__main__.py`, Wurzel-`conftest.py`, CI, Doku | OODA 4 freigeben |
| 5 Betrieb | `tb --test` im Checkout, aus dem Wheel, unter Windows, in CI; Vergleich mit der Baseline: „neu rot: 0“ | OODA 5 freigeben |
