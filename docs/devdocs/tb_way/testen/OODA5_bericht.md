# OODA 5 Bericht: `tb --test` im Betrieb

> Grundlage: OODA 4 (freigegeben), master `dd19864`. Lokal: Linux, Python 3.13, 4 Kerne. Echtes GitHub-CI: Ubuntu, macOS, Windows × Python 3.10–3.13. **Stand: freigegeben** (Owner, mit E24: Wächter-Tests eingefroren).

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
| **Echtes GitHub-CI** | `build.yml` per `workflow_dispatch` auf dem Branch (Lauf 50167779220), alle Python-Jobs | Alle Läufe laufen durch, Live-Ausgabe und Zusammenfassung im Log. Hauptlauf vorher (alter Befehl, `097e5a9`): Ubuntu 250 rot in 12 min, Windows 264 rot in 16 min. Jetzt: Ubuntu/macOS 168 rot in ~3 min, Windows 188 rot in ~8 min (alte rote Tests, Umgebung). `tb_logger` 98 grün (Win: F22), `kurse` 13, `llm_gateway` 99 grün, `registry` 60 grün + F16 (+ F21). F12/F17/F19 in keinem Job mehr rot. Nichts veröffentlicht (Tauri-Build rot, kein `nightly`) |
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
| F18 | icli-Tool `tb_run_tests` kürzt die Ausgabe auf die **ersten** 6000 Zeichen: das sind Kopfzeile und Fortschrittspunkte, die Fehler stehen am Ende | Owner: Tool wird entfernt (macht der Owner selbst) |
| F20 | `utils/system/cache.py` `FileCache`: `shelve.open(self.filename)` ignoriert `folder` → Cache landet im **cwd** (Produkt: isaa, WhatsAppTb, toolbox). Linux räumt per `cleanup` weg; macOS (`.db.db`) und Windows (`.bak/.dat/.dir`) nicht → Schreibschutz rot in 5 CI-Jobs | `os.path.join(folder, filename)`; Bereich `mini`, nicht meiner |
| F21 | `registry`: 22 Tests starten `docker compose up` (MinIO); auf Runnern mit Docker scheitert der Pull von `minio/mc:latest` („pull access denied“) → 22 Fehler; ohne Docker übersprungen | Image anpinnen/ersetzen; eigentlich Stufe online (eigene venv kennt keine Stufen) |
| F22 | `tb_logger` nur auf Windows: 2 Tests lesen Dateien ohne `encoding` (`UnicodeDecodeError` cp1252); 1× `TwoProcessesTest` doppelte Einträge (Sender-Lock) | **behoben** vom tb_logger-Owner in `7ed2bb3` (Encoding, Sender-Lock-Byte); siehe §6 |

## 4. Nicht geprüft

| Was | Warum |
|---|---|
| Abbruch (Strg+C) auf Windows/macOS | nur Linux geprüft; CI kann kein Strg+C senden, kein Rechner verbunden. Laufen + Ausgabe auf Windows/macOS: im echten CI geprüft |

## 5. Neue Wächter-Tests (eingefroren, E24)

`toolboxv2/tests/test_core/test_testeingang_waechter.py`, Stufe slow. Jeder Test ist die Handprüfung aus §1/§2 als Test (`testing_guide.md` Regel 13, neu): Eingang `run_test_command(argv, repo)` in eigenem Prozess wie `tb --test`, nur das Repo ist ein Fake-Baum im Temp-Ordner. Kein Mock.

| Test | Handprüfung | grün | Gegenprobe |
|---|---|---|---|
| `TestAbbruchOhneWaisen` (POSIX) | 2 Worker laufen, SIGTERM nur an `tb` → Exit 130, „── tb --test ──“ sichtbar, Worker + pytest weg | 4 s | ohne SIGTERM-Handler → rot; ohne eigene Prozessgruppe → rot |
| `TestEigeneVenvSammeltEigenenBaum` | `OWN_RUN`-Ordner wie `llm-gateway` (`pyproject.toml` ohne pytest-Abschnitt), echte venv → `1 passed`, Exit 0 | 2 s | ohne `--rootdir/--confcutdir/-c` → rot (Repo-`conftest.py` lädt). Erste Fassung mit pytest-Abschnitt blieb ohne Fix grün → Aufbau korrigiert |

Allein und im Gesamtlauf (`tb --test core`) grün, keine Prozesse übrig, Schreibschutz still.

## 6. Nachtrag nach der Freigabe (Owner: „encoding hinzufügen, master prüfen“)

Grundlage: master `7ed2bb3` (tb_logger-Windows-Fixes) gemergt.

| Was | Ergebnis |
|---|---|
| `charmap`-Fehler im echten Windows-CI | 4 Tests: `tb_logger/tests/test_cli.py:47` und `test_openobserve.py:131` (in `7ed2bb3` behoben); `test_core/test_manifest_legacy_observability.py:45` und `tests/gui_tray/test_tauri_cli_and_onboarding.py:144` (liest `__main__.py`, das seit OODA 4 Umlaute enthält) → jetzt `encoding="utf-8"`; dazu das Fake-Docker-Skript in `test_openobserve.py` |
| Gegenprobe ohne Windows | Plugin fängt jedes `read_text`/`open` ohne Encoding aus einer Testdatei ab (`-X warn_default_encoding`, Hülle um `io.text_encoding`). Alter Stand: genau die 4 CI-Zeilen; neuer Stand: keine davon |
| übrige Stellen ohne Encoding | 354 Zeilen im Standardlauf, fast alle ASCII-Inhalt (`"{}"`, PIDs, Code) → unter cp1252 harmlos, im Windows-CI nicht rot. Gemeldet, nicht angefasst (F24) |
| 2 neue tb_logger-Tests in `test_core` (`auth_case`, `token_name`) | zu `AREAS["tb_logger"]` (eigener Prozess, wie F19): `tb --test tb_logger` 106 grün. Regel in `konvention.md` §3 |
| `build.yml` | Tests laufen richtig (echter CI-Lauf §1, alle 3 OS). Auf master erst nach Anwenden dieses Patches mit `registry`/`llm_gateway` |
| `release.yml` | **kein** Testlauf, nur Smoke-Test der Binaries. Rot seit mindestens 19.11., unabhängig von `tb --test` (F23). Kommentar am `--test`-Aufruf auf das neue Verhalten (Exit 2 ohne Checkout) korrigiert |

| # | Fund | Vorschlag |
|---|---|---|
| F23 | Release-Binaries: macOS/Windows stürzen schon bei `--version` ab: `__main__.py:42` `from .utils.toolbox import App` (relativer Import, seit `b6cfd10`), Nuitka kompiliert `__main__.py` als Skript. Linux: Build-Container ohne `libc6-dev` (`limits.h`), Compiler mit `Error -9` (Speicher) beendet | absoluter Import `from toolboxv2.utils.toolbox import App as TbApp`; `libc6-dev` in die apt-Liste, weniger parallele Jobs |
| F24 | 354 Datei-Zugriffe ohne `encoding` in Tests (meist ASCII) | bei Gelegenheit je Bereich, Regel: `encoding="utf-8"` immer angeben |
