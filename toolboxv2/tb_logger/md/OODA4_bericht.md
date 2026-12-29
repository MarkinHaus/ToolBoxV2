# OODA 4 — Bericht: Implementierung und Migration

Grundlage: `specs.md` (freigegeben 2026-12-16), Tests `tests/` (eingefroren, **unverändert**).
Commits: `e47a191` (Paket + Migration), `c89e1be` (F23), danach Bericht + F21-Test. Basis: `b155b58` (Stand OODA 3).

## 1. Ergebnis

| Prüfung | Ergebnis |
|---|---|
| Eingefrorene Tests `tb_logger/tests` (79) | 76/79 OK; 3 rot = D1 (Testfehler im Helfer) |
| Dieselben 79 mit Helfer-Fix (§5, D1) | 79/79 OK, auch unter Last (paralleler Gate-Lauf) |
| Gegenprobe: dieselben Tests auf `b155b58` (ohne Code) | 49 gesammelt (3 Module: ImportError), 45 rot, 4 grün (nur `test_helpers_fake`) |
| Gate (Suite wie OODA 1, eigene Worktrees + venvs), vorher `b155b58` | 2415: 2349 grün · 22 rot · 44 skip |
| Gate nachher `e47a191` (`tb_logger/tests` im eigenen Prozess, D1b) | 2412: 2346 grün · 22 rot · 44 skip (−8 alte Logger-/Preset-Tests, +5 neue) |
| **NEU rot** | **0** (dieselben 22 wie OODA 1: a4 3, docker_build 1, installer_smoke 8, cli_service_manager 2, depmanager 3, session 2, vfs_view 3) |
| Alte Module | `utils/system/tb_logger.py`, `observability_adapter.py`, `openobserve_setup.py`, `clis/observability_helper.py` gelöscht; kein Import mehr |
| Smoke `python -m toolboxv2 logs status` (Temp-`TB_HOME`) | rc 0, 3 Kategorien, Datei unter `TB_HOME/logs` |

## 2. Paket

| Datei | Inhalt |
|---|---|
| `__init__.py` | `start`, `get_logger`, `flush`, `shutdown`, `status`, `AuditLogger`, `LOGGER_NAME`; Handler beim Import (P2); Fork-Neustart |
| `engine.py` | Thread `tb-logger`, eine asyncio-Schleife: Writer (Takt/500, ein `write` je Datei) + Sender (Lock, Offsets, Antworten §6) |
| `files.py` | Tagesdateien, `.send-state.json` atomar, `read_batch` (ganze Zeilen), Aufräumen, `.sender.lock` (flock/msvcrt) |
| `sender.py` | HTTP/1.1 über `asyncio.open_connection(ssl=…)`, keep-alive, 10 s, Endpoint-Prüfung (E8/E14) |
| `anonymize.py` | §5 / P4–P6, rein, gibt Kopie zurück |
| `settings.py` | Manifest → `LogSettings`, Salt (P8), Secret-Werte (P7), `.env`-Leser (stdlib) |
| `record.py`, `audit.py` | Format §4, Kategorie je Eintrag; `log_action` wie bisher |
| `openobserve.py`, `cli.py` | §9 (Docker, Token, connect), §10 `tb logs …` |
| tb_manifest `schema.py` | Block §8; `LogLevel.CRITICAL`; `dashboard.verify_ssl: true` |

## 3. Migration

| Weg | Ersatz |
|---|---|
| `App.set_logger` (Prefix-Heuristik), `log_db`, `_setup_observability`, `observability_health_check_and_anabel`, `_schedule_log_cleanup`, `setup_log_sync` | `tb_logger.start(debug=args.debug)` in `App.__init__`, `tb_logger.shutdown()` am Ende von `App.exit` |
| `tb obs`, `--lm`, `edit_logs`, `edit_log_files`, `unstyle_log_files` | `tb logs …` → `tb_logger.cli.main(argv)` |
| `setup_logging` (Public API `toolboxv2.setup_logging`) | `tb_logger.start()` (D5) |
| 6 Re-Exporte/Direktimporte + 3 relative (`main_tool`, `getting_and_closing_app`, `__init__`) | `toolboxv2.tb_logger` |
| `features/{core,mini,cli}`, `atomic_icli.json` | Dateilisten |
| ContainerManager | `ingest.endpoint` + `allow_http_hosts` je O2-Quelle (E14), neuer Test (4) |
| `TOOLBOX_LOGGING_LEVEL` gesetzt von Presets, `tb manifest set app.log_level`, Admin-Flow, Tauri, `env-template` | entfernt (sonst Warnung bei jedem Start, F24). Nur noch gelesen: `workers/config.py` (tb_web), `FaissVectorStore` (isaa) |
| Alte Tests | `test_logger.py` gelöscht (abgedeckt durch `tb_logger/tests`); `test_file_handler` ohne `setup_logging`; `test_auth_*` echter `AuditLogger` statt `MagicMock`; `test_profile_presets` prüft E15 |

## 4. Befunde, sofort behoben

| # | Befund | Fix | Gegenprobe |
|---|---|---|---|
| F21 | Alte Manifeste enthalten `cleanup.enabled`, `keep_levels`, `dashboard.flush_interval`, `slow_on_init` (auch das getrackte `toolboxv2/tb-manifest.yaml`). Bei `strict` wäre Löschen = Ladefehler | Felder bleiben lesbar, ohne Wirkung, `exclude=True` (werden beim Speichern entfernt) | neuer Test `test_manifest_legacy_observability`: grün; ohne die 4 Felder rot („Unknown keys …“) |
| F22 | Platte nicht schreibbar (z. B. Prozess als `nobody`) → `flush`/`shutdown` warten ewig. Gefunden über `HandEnvTest` (Timeout 120 s) | `flush` → `False`, Einträge bleiben im Speicher; bei Ende: eine laute Zeile „N Einträge verloren“ | `HandEnvTest` 3/3 in 1,5 s (vorher Timeout) |
| F23 | `save_env_file` legt neue `.env` mit `0644` an, darin `TB_JWT_SECRET` (außerhalb tb_logger) | neue Datei `0600`, bestehende behält ihren Modus | neuer Test: mit Fix grün, ohne rot |
| F24 | Presets/`manifest set` setzten `TOOLBOX_LOGGING_LEVEL` selbst → Warnung bei jedem Start | siehe §3 | `test_profile_presets` (E15) grün |
| F25 | Audit (`INFO`) fiel bei `app.log_level: WARNING` weg; widerspricht E6 „lokal wird alles geschrieben“ | Audit umgeht die Level-Prüfung | `test_decisions` AuditAlwaysWritten: grün; ohne Ausnahme rot |
| F26 | Lücke in F22: Nach einem gescheiterten Schreiben liest `_drain` die Queue nicht mehr → das 2. `flush` hängt ewig. Gefunden mit dem neuen D2-Test | Queue wird weiter gelesen, Einträge bleiben im Speicher, Marker bekommt `False` | `test_decisions` DiskFailure: grün; ohne Fix hängt er (Timeout) |
| F27 | Meldung „cannot write logs“ kam bei jedem Schreiben neu (Zähler im Text = neue Ursache) | Text ohne Zähler → einmal laut | derselbe Test: mit altem Text 3 statt 1 Meldung |

## 5. Entscheidungen — freigegeben 2026-12-16 (D1–D9)

Umgesetzt: D1 Helper-Fix, D8 ANSI entfernen (`engine._ANSI`), neue Tests `tests/test_decisions.py` (D2, D3, D8). tb_logger danach 82/82 grün.

| # | Frage | Empfehlung |
|---|---|---|
| D1 | **2 Fehler im eingefrorenen Helfer** `_helpers.py`: (a) `manifest_yaml()` macht `dedent(extra)`, dadurch landen `cleanup:`/`allow_http_hosts:` auf oberster Ebene → 3 Tests rot (`test_size_limit…`, `test_audit_removed…`, `test_http_remote_refused…`). (b) `LoggerCase` beendet keinen Logger, den andere Tests (App) im selben Prozess gestartet haben → im gemeinsamen pytest-Lauf schreiben die Tests in ein fremdes `TB_HOME`. Fix: 2 Zeilen (Diff unten) | Fix freigeben |
| D2 | F22: Bei Plattenfehler gibt `flush` auf statt ewig zu warten | so lassen, Test dazu in `test_engine` (neu) |
| D3 | F25: Audit immer schreiben | so lassen, Test dazu (neu) |
| D4 | `verify_ssl: false` nur für Loopback/`allow_http_hosts`, sonst abgelehnt (E8) | so lassen |
| D5 | `toolboxv2.setup_logging` entfällt (externe Aufrufer brechen) | so lassen |
| D6 | Senden einer Kategorie einschalten schickt auch ihre lokale Historie (bis `max_age_days`) | so lassen, in Doku nennen |
| D7 | E18/P7 schwärzt jeden `.env`-Wert ≥ 8 Zeichen, auch harmlose (`development`) und den Token-Namen `tb-logger` | so lassen oder Mindestlänge 12 |
| D8 | ANSI-Farbcodes stehen in `msg` (`\u001b[100m…`). Vorschlag: beim Schreiben entfernen (+ Test) | entfernen |
| D9 | `mini`/`colab` schreiben jetzt `INFO` in die Datei (vorher Env `WARNING`) | so lassen |

## 6. Offen für OODA 5

O2 v1.2.0 echt: Stream-Autocreate beim ersten Ingest, Token-Name `tb-logger` doppelt (2. `server up` auf frischen Daten), `docker run` mit echtem Image; Wheel (`python -I`), Installer, Docker-Container mit `.env`-Mount, Altnutzer-Manifeste.

### Diff zu D1 (nicht angewendet)

```diff
-        """) + textwrap.dedent(extra_ingest) + textwrap.dedent(extra)
+        """) + extra_ingest + extra                 # caller gives the indentation
@@ class LoggerCase.setUp
         self.tbl = tbl
+        tbl.shutdown(timeout=1.0)          # one started by other tests (App) in this process
```
