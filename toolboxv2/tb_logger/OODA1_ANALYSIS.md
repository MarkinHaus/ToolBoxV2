# tb_logger — OODA 1: Ist-Analyse

Quelle: `toolboxv2/utils/system/tb_logger.py` (1288 Zeilen, Stand `86eeafe`).
Ziel des Projekts: Logger als eigenes uv-Paket in `toolboxv2/tb_logger/` (aktuell leer: `__init__.py`, `README.MD`).

## 1. Aufgaben des Loggers (was er heute tut)

| # | Aufgabe | Komponente | Ort |
|---|---------|-----------|-----|
| 1 | JSONL-Formatierung (Loki/ELK-kompatibel), `extra=`-Felder werden gemerged, nicht-serialisierbares → `str()` | `JsonLogFormatter` | :29 |
| 2 | Logger-Setup inkl. Datei-Rotation, Level-Validierung, File/Console/Socket/DB-Handler, Rückgabe `(logger, filename)` | `setup_logging` | :1000 |
| 3 | Alternatives Setup (JSON-Console + DB) — **ungenutzt** im Repo | `setup_production_logging` | :290 |
| 4 | Async-Batch-Persistenz in MobileDB (Queue + Worker-Thread, 100 Einträge / 5 s, `encrypted=True`) | `MobileDBLogHandler` | :92 |
| 5 | Live-Push an Observability-Backend (OpenObserve), Split system/audit | `ObservabilityLogHandler` + `enable/disable/is_live_observability_*` | :179, :1157 |
| 6 | Audit-Events mit Schema (`audit_action, user_id, resource, status, details`) + Query/Summary über MobileDB | `AuditLogger` | :338 |
| 7 | Sync MobileDB → MinIO (manuell, Zeitraum, nur audit/system, Auto-Thread) + Forward an Adapter mit persistiertem Watermark | `LogSyncManager` | :510 |
| 8 | Globaler Zustand: aktiver Loggername, registrierte Log-DB, app_id, node_id | Modul-Globals | :22, :970 |
| 9 | Datei-Utilities für CLI (`tb --remove-logs …`): ANSI-Styles entfernen, Logfiles löschen/bearbeiten | `unstyle_log_files`, `edit_log_files` | :1255 |

## 2. Konfigurationen

**Aufrufer `App.set_logger`** (`utils/toolbox.py:505`) — Modus über `logger_prefix` / `debug`:

| Modus | Bedingung | level | Loggername | Console | file_level |
|------|-----------|-------|-----------|---------|-----------|
| Test | `"test" in prefix` & !debug | NOTSET | `toolbox-test` | ja | NOTSET |
| Live | `"live" in prefix` & !debug | DEBUG | `toolbox-live` | nein | WARNING |
| Debug | `"debug" in prefix` oder endet auf `D` | DEBUG | `toolbox-debug` | ja | WARNING |
| Args-Debug | `debug=True` | env `TOOLBOX_LOGGING_LEVEL` (default WARNING) | `toolbox-{prefix}-debug` | ja | = level |
| Default | sonst | ERROR | `toolbox-{prefix}` | nein | = level |

**Weitere Stellschrauben**
- `setup_logging(online_level, is_online)` → `SocketHandler` an `H:P` aus `Logs.info` (default `localhost:62435`).
- `logs_directory` default: `tb_root_dir.parent / "logs"` (Import aus `toolboxv2`).
- MobileDB: `App.__init__` erzeugt `system_logs.db` (200 MB) und registriert sie via `set_log_db(db, node())` **vor** `set_logger` (`toolbox.py:215-223`).
- Manifest `observability.*` (`toolbox.py:323`): `dashboard` (endpoint, org, user/pw, streams, flush_interval, verify_ssl), `sync` (target minio|remote, interval_seconds, bucket, Credentials), `cleanup`.
- Env: `TOOLBOX_LOGGING_LEVEL`.

## 3. Einbindung ins System (Kopplung)

**Abhängigkeiten des Loggers nach innen** (müssen für ein eigenständiges Paket gelöst werden):
- `..extras.Style` → `Style.RED/Bold`, `remove_styles` (:20)
- `toolboxv2.tb_root_dir` (:1026)
- `..extras.db.mobile_db.SyncStatus` (:682, :726, :850) — nur Enum-Werte `"dirty"`, `"synced"`
- MobileDB-Interna: `db._get_connection()` + Tabelle `metadata` für den Watermark (:811, :825)
- Duck-typed: `db.put/get/list/mark_synced`, `minio.put_object/bucket_exists/make_bucket/_base_url`, `adapter.send_batch/send_audit_batch/close`
- optional `urllib3` (:942)

**Konsumenten nach außen**
- 101 Importstellen `get_logger` über Re-Exports (`toolboxv2`, `toolboxv2.utils`, `toolboxv2.utils.system`); 327 Aufrufe `get_logger()`.
- Direkte Modulimporte `utils.system.tb_logger`: `__init__.py:390`, `__main__.py:178`, `utils/__init__.py:13`, `utils/system/__init__.py:7` (re-exportiert auch `remove_styles`), `toolbox.py:31/306/325/364/1710`, `types.py:29` (`AuditLogger`), `main_tool.py`, `getting_and_closing_app.py`, `daemon_util.py`, `cryp.py`, `ws_worker.py`, `minio_manager.py`.
- `features/mini/feature.yaml:11` listet `utils/system/tb_logger.py` als Datei.
- Doku: `docs/reference/logs.md` (viele Import-Pfade), `docs/storage/ref_blobdb.md`, `utils/clis/observability_helper.py:213` (gedruckter Hinweis).
- Verwandt, aber separat: `observability_adapter.py` (253 Z., nur stdlib), `openobserve_setup.py` (523 Z., Deploy-CLI).

**Packaging:** Root-`pyproject.toml` hat `[tool.uv.workspace] members = ["llm-gateway"]`, `[tool.uv.sources] isaa = {workspace=true}`; `isaa` hat eigenes `pyproject.toml` in `mods/isaa/`. Vorlage für ein Paket-in-Paket existiert also.

## 4. Beobachtete Defekte (Smoke-Run, reproduzierbar)

Skript: Logger 3× aufsetzen mit MobileDB, dann 1 system- + 1 audit-Eintrag.

| ID | Befund | Evidenz | Ursache |
|----|-------|---------|---------|
| A | **Thread-Leak**: jedes `setup_logging` startet einen neuen `LogBatchWorker`, alte werden nie geschlossen; ungeflushte Batches gehen bei Exit verloren | 0 → 3 Threads nach 3× Setup | `logger.handlers.clear()` ohne `close()` (:1101) |
| B | **Loggername-Drift**: `toolbox.py` importiert `loggerNameOfToolboxv2` als Kopie (`toolboxV2`), Modul-Global ist danach `smk` → `set_logger` cleart den falschen Logger | `imported copy = toolboxV2`, global = `smk` | `from … import <str>` + `global`-Mutation (:1034) |
| C | **Audit-Einträge gehen für Queries verloren**: Batch wird komplett nach dem *ersten* Eintrag klassifiziert; Audit in `system_*`-Chunk wird von `AuditLogger.query` nie gelesen | 1 Chunk `system_*`, `query(u1)` → 0 (erwartet 1) | `is_audit = '"audit_action"' in batch[0]` (:155) |
| D | `Logs.info` wird per `eval()` gelesen (Code-Ausführung aus Datei) | :1063 | Legacy |
| E | `except PermissionError and FileNotFoundError and BaseException` ≡ `except BaseException` (schluckt auch `KeyboardInterrupt`) | :1078 | Syntax-Missverständnis |
| F | `edit_log_files` nutzt hart `./logs`, `setup_logging` aber `tb_root_dir.parent/logs` → CLI findet Dateien je nach CWD nicht | :1278 vs :1027 | inkonsistente Defaults |
| G | Console-Format inkonsistent: `setup_logging` = Plaintext, `setup_production_logging` = JSON | :1116 vs :321 | zwei Setup-Wege |

Bestehende Tests: `toolboxv2/tests/test_mini/test_system/test_logger.py` — 5/5 grün; decken nur `setup_logging`, `get_logger`, `unstyle_log_files` ab (keine DB, Audit, Sync, Observability).

## 5. Warum der Umzug nicht trivial ist

1. 100+ Importstellen über drei Re-Export-Ebenen → braucht Kompatibilitäts-Shim oder Massen-Rewrite.
2. Mutierbarer globaler Loggername (B) ist de-facto API: `get_logger()` hängt davon ab, wer zuletzt `setup_logging` rief.
3. Rückwärtsabhängigkeiten auf `toolboxv2` (Style, tb_root_dir, mobile_db) widersprechen einem eigenständigen Paket.
4. Persistenzformat (`logs/{node}/{date}/{audit|system}_{ts}.jsonl`, MinIO-Pfad `{app_id}/…`, Watermark-Key) ist ein Vertrag mit bestehenden Daten und Dashboards.

## 6. Offene Lücken (Entscheidungen für OODA 2)

**Entschieden (User, nach OODA 1):**
- Import-Name: `toolboxv2.tb_logger` (Subpackage mit eigenem `pyproject.toml`).
- Kompatibilität: alle internen Imports umschreiben, `utils/system/tb_logger.py` bleibt als Re-Export-Shim.
- Scope: Core, Audit + Sync, Observability (inkl. `observability_adapter.py`), CLI-Datei-Utils. `openobserve_setup.py` bleibt draußen.
- Defekte A–F werden im Umzug gefixt; Spec (OODA 2) beschreibt das korrigierte Verhalten, Persistenzformat bleibt kompatibel.

**Noch offen (Klärung in OODA 2):**
1. Rückwärts-Abhängigkeiten: `Style`/`remove_styles` ins Paket kopieren (stdlib-Regex) oder optional importieren? `tb_root_dir` → Default `logs_directory` via Parameter/Env statt Import?
2. `SyncStatus` + `db._get_connection()`: Protocol für die Log-DB definieren (inkl. `get_meta/set_meta` für den Watermark) oder MobileDB-Interna weiter nutzen?
3. `setup_production_logging` (ungenutzt): streichen oder als zweiter Weg behalten? Console-Format (G): Plaintext oder JSON?
4. `Logs.info` (D): Format auf JSON umstellen + Altformat via `ast.literal_eval` migrieren?
5. Shim: `DeprecationWarning` ja/nein?
6. Paket-Dependencies: null Pflicht-Deps (minio/urllib3 nur optional/extras)? uv-Workspace-Member im Root registrieren?
7. Tests: pytest-Stil; bestehende `test_logger.py` (unittest) verbatim kopieren und adaptieren nach `toolboxv2/tb_logger/tests/`. Reicht eine echte MobileDB im Tempdir + Fakes für MinIO/Adapter?
8. Gleichbehandlung `features/mini/feature.yaml` und `pyproject` package-data (Paketordner einschließen).
