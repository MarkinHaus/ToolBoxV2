# OODA 5 Bericht: `tb --test` im Betrieb

> Grundlage: OODA 4 (freigegeben), master `6d8b7a7`. Linux, Python 3.13, 4 Kerne. **Stand: zur Freigabe.**

## 1. Ergebnis

| Prüfung | Wie | Ergebnis |
|---|---|---|
| Terminal | echtes pty, Start aus fremdem cwd (`/tmp`) | erste Zeile nach 1,5 s, Farben an, Kopfzeile, Exit 0 |
| Abbruch | `tb --test core isaa` nach 20 s: Strg+C an die Gruppe · SIGINT nur an `tb` · SIGTERM · SIGHUP · 2× Strg+C | **B1** gefunden + behoben. Danach alle: Exit 130, **0 Waisen**, pytest-Zusammenfassung sichtbar (~10,6 s); 2× Strg+C: 3,4 s |
| Wheel | `uv build --wheel`, frische venv, `env -i HOME=<tmp>`, fremdes cwd; `tb --test`, `tb --test manifest --fast`, `python -I -m toolboxv2 --test` | Wheel ohne Tests/`conftest.py`; alle drei Exit 2 „Tests gibt es nur im Checkout“; HOME und cwd leer (keine App gestartet) |
| Checkout, fremde Umgebung | `env -i HOME=<tmp>`, fremdes cwd, `tb --test manifest container --fast` | 284 grün, Exit 0, HOME und cwd leer |
| Eigene venv | `tb-registry/.venv`, `llm-gateway/.venv` angelegt (beide in `.gitignore`) | **B2** gefunden + behoben. Danach: `llm_gateway` 99 grün; `registry` 60 grün, 22 skip, 3 Fehler (F16) |
| Bestandsaufrufe | `--test --kwargs registry`, `--test -n test` (alte CI), `-n test --test`, `--kwargs 0=-x` | alle Exit 2 mit Hinweis auf die neue Form; Hinweis zu `-n` geschärft |
| icli-Tool `tb_run_tests` | genau sein Befehl `python -m toolboxv2 --test -- -x` | stoppt nach dem 1. Fehler, 39 s (Tool-Limit 300 s), alle 5 Läufe mit Kopf + Ergebnis |
| CI-Nachbau | frische venv, Schritte wie `py-check` (`pip install uv pytest pytest-asyncio pytest-xdist pytest-timeout`, `-e isaa`, `-e ".[web]"`), `tb --test -- --tb=short -rfE` | Installation 9 s, Lauf 137 s, Exit 1 (alte rote Tests). Gegen Gate 3: **1 Test mehr rot** = F17 |
| online | `tb --test --online -- --timeout=120` | 263 gelaufen in 408 s: 206 grün, 57 rot, 1 Fehler, alle durch Umgebung (Netz hier gesperrt: LLM, MinIO, Registry; `textual` fehlt in der Mess-venv). Gegenprobe icli2-Betrieb mit dem **alten** CI-Befehl: dieselben 7 rot. `tb_logger`/`kurse` ohne online-Tests: Exit 5 → 0 |

## 2. Behoben in OODA 5 (eigener Bereich)

| # | Fund | Ursache | Fix | Gegenprobe |
|---|---|---|---|---|
| B1 | SIGINT nur an `tb`: 1 xdist-Worker blieb; SIGTERM: pytest + 3 Worker blieben | `tb` beendete nur den pytest-Controller, kein Handler für SIGTERM/SIGHUP; `readline()` blockierte Fristen | pytest in eigener Prozessgruppe; Abbruch → SIGINT an die Gruppe, Ausgabe weiter (Lese-Thread), nach 15 s SIGTERM, dann SIGKILL; SIGTERM/SIGHUP wie Strg+C; 2. Strg+C → nächste Stufe. Windows: `CREATE_NEW_PROCESS_GROUP`, `CTRL_BREAK_EVENT`, `taskkill /T` (**nicht geprüft**) | alter Code: Waisen wie oben |
| B2 | `llm_gateway`: 0 Tests gesammelt, Exit 5 → zählte grün | eigener pytest-Lauf fand die Repo-`pyproject.toml` (rootdir = Repo) und die Wurzel-`conftest.py`, deren Bereichsfilter alles verwarf | `OWN_RUN`: `--rootdir=. --confcutdir=.` und `-c pyproject.toml` des eigenen Ordners | alter Befehl: `collected 0 items` |
| F12 | `docs/.docs_index.json` (15 MB) im Checkout nach jedem vollen Lauf | `test_mcp/test_server.py::test_call_tool_unknown` bootete die echte App; `docs_init()` indizierte `docs/` des Checkouts (gefunden per Audit-Hook auf `os.replace`) | Test wie seine Nachbarn: App als initialisiert, keine echte App (Datei 38 s → 0,7 s; aus `SLOW` gestrichen). Schreibschutz-Meldung steht jetzt in eigener Zeile | ohne Fix: Datei entsteht |
| F17 | `test_fallback_tray`: in CI rot ohne Pillow | Tray **zeichnete** sein Icon mit Pillow | Tray lädt das App-Icon `utils/extras/tray_icon.png` (Kopie von `src-tauri/icons/128x128.png`, in `package-data`). Test: Datei + `package-data` ohne Pillow; Laden nur mit Pillow, sonst sauber übersprungen (ohne Pillow läuft pystray ohnehin nicht) | Zeile in `package-data` weg → rot; Datei weg → rot. Wheel gebaut: Icon drin, lädt aus `site-packages` |
| F19 | `test_core/test_tb_logger_test_isolation.py` im echten CI (Ubuntu 3.12) rot: „logger in the deleted folder still running“ | 6 `test_tb_logger_*.py` lagen in `test_core` → Hauptlauf; eine App im selben Worker startete den Logger neu (Regel 11) | die 6 Dateien gehören zum Bereich `tb_logger` (eigener Prozess). `tb --test tb_logger`: 98 grün (vorher 82) | `core` sammelt sie nicht mehr |
| CI | echter GitHub-Runner: `registry`, `llm_gateway` „übersprungen: keine venv“ | CI legte die eigenen venvs nie an | Schritt „Eigene venvs“ in `build.yml` vor `tb --test`: `uv venv … --python 3.12`, `uv pip install --python <venv>` (`python -m uv` zielt sonst auf den Aufrufer, lokal gefunden) | lokal im sauberen Worktree: registry 60 grün + 3 F16, gateway 99 grün |

## 3. Funde (gemeldet, nicht behoben)

| # | Fund | Vorschlag |
|---|---|---|
| F16 | `tb-registry/tests/test_health.py`: Fixture `client` fehlt (3 Fehler, auch ohne `tb`) | Owner: nicht beheben, notiert in `tb-registry/README.md` |
| F18 | icli-Tool `tb_run_tests` kürzt die Ausgabe auf die **ersten** 6000 Zeichen: das sind Kopfzeile und Fortschrittspunkte, die Fehler stehen am Ende | letzte 6000 Zeichen nehmen |

## 4. Nicht geprüft

| Was | Warum |
|---|---|
| Windows, macOS | kein Rechner verbunden (`list_computer_folders` leer) |
| echtes GitHub-CI | `workflow_dispatch` von `build.yml` baut **und veröffentlicht**; nicht ohne dein OK |

## 5. Vorschlag: neue Tests (brauchen Freigabe)

| Test | Prüft |
|---|---|
| Abbruch ohne Waisen | `tb --test` auf Fake-Baum mit `-n 2`, SIGTERM an `tb` → Exit 130, kein Prozess der Gruppe übrig (POSIX) |
| `OWN_RUN` eigener Baum | Fake-`OWN_RUN`-Ordner mit eigener `pyproject.toml` und Test → wird gesammelt (nicht 0) |
