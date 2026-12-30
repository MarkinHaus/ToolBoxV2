# OODA 1 — Ist-Analyse tb_logger

Stand: `origin/master` = `1645204` · Vorab-Fixes auf dem Branch: `f37b73b`, `e3509d0`, `5f25461` (Secrets/F17, siehe §5).
Früherer Versuch `origin/claude/fervent-shannon-755qme` (`25b3c63`, Basis `86eeafe`): Funde A–C übernommen (§4). Seine Entscheidungen (DB-Sync im Scope, Shim) gelten nicht mehr, denn der Start-Prompt und deine Antworten (§6) gehen vor.

## 1. Bestand

| Datei | Zeilen | Aufgabe heute | Ziel |
|---|---|---|---|
| `utils/system/tb_logger.py` | 1288 | Formatter, Handler (Datei, Socket, MobileDB, Observability), `AuditLogger`, `setup_logging`, `LogSyncManager`, Datei-Utils | tb_logger; DB-Teile raus |
| `utils/system/observability_adapter.py` | 253 | `OpenObserveAdapter`: POST `/_json`, Basic Auth, liest `OPENOBSERVE_*`-Envs direkt | ersetzt |
| `utils/system/openobserve_setup.py` | 523 | O2 per Docker, S3, Import MinIO→O2 | ersetzt (nur Disk) |
| `utils/clis/observability_helper.py` | 516 | CLI `tb obs` | ersetzt |
| `utils/toolbox.py` | – | `set_logger` (Level per Prefix-Heuristik), `log_db`, `_setup_observability`, DB-Cleanup, Exit-Flush | umstellen |
| `flows/exotic/o2_intel.py` | 974 | O2-Abfrage-Client | bleibt draußen |

## 2. Aufrufer (`git grep`, ohne Tests)

| Nutzung | Umfang | Folge |
|---|---|---|
| `get_logger` importiert | 104 Dateien, davon 94 über `from toolboxv2 import get_logger` | Re-Export bleibt; 13 Dateien importieren `tb_logger` direkt → umstellen |
| `app.audit_logger.log_action(...)` | 47 Aufrufe in 16 Dateien | Signatur bleibt gleich |
| `AuditLogger.query/get_user_actions/get_actions_summary` | 0 Aufrufer | löschen |
| `set_log_db/get_log_db`, `LogSyncManager`, `MobileDBLogHandler` | nur `toolbox.py` + `observability_adapter.py` | löschen (DB = tb_data) |
| `setup_production_logging` | 0 | löschen |
| `edit_log_files/unstyle_log_files` | `__main__.py` (`--lm`, `--remove-logs`) | ersetzt durch `tb logs` |
| `TOOLBOX_LOGGING_LEVEL` | `toolbox.py`, `init_onboarding.py`, `toolbox_admin.py`, `FaissVectorStore.py` | Alt-Env → Warnung |
| Dateilisten | `features/mini/feature.yaml:11`, `features/cli/feature.yaml:23`, `flows/isaa/atomic_icli.json:34,46` | Pfade anpassen |

## 3. Pfade und Envs

| Was | Heute | Soll |
|---|---|---|
| Log-Ordner | `tb_root_dir.parent/logs` → Checkout `<repo>/logs`, Wheel `site-packages/logs`; CLI `./logs` relativ zu cwd | `resolve(manifest.paths.logs_dir)` = `TB_HOME/logs` |
| O2-Daten | `./openobserve-data` relativ zu cwd | unter `TB_HOME/.data/` |
| `OPENOBSERVE_ENDPOINT/USER/ORG` | Env, direkt gelesen | nur Manifest (`${VAR}` erlaubt) |
| `OPENOBSERVE_PASSWORD` | Env + hartes `toolbox-dev-2026`; per `docker run -e` in `ps` sichtbar | nur `.env`; nur fürs Server-Setup |
| `STREAM`, `AUDIT_STREAM`, `VERIFY_SSL`, `DATA_DIR`, `PORT`, `DOCKER_IMAGE`, `CONTAINER`, `S3_*`, `IMPORT_*`, `TOKEN` | Env | Manifest bzw. raus |

## 4. Funde

| # | Fund | Beleg | Stand |
|---|---|---|---|
| F1 | Logs nicht unter `TB_HOME`, Ort hängt von cwd ab | `tb_logger.py:1026,1278` | OODA 4 |
| F2 | `eval()` auf `Logs.info` | `:1063` | OODA 4 (löschen) |
| F3 | `except A and B and C: pass` ist dasselbe wie `except BaseException` | `:1078` | OODA 4 |
| F4 | keine Anonymisierung und keine Schwärzung vor dem Senden | Adapter | OODA 4 |
| F5 | TLS standardmäßig aus (`verify_ssl=False`), Helper immer aus | `schema.py:532`, Helper | OODA 4 |
| F6 | Passwort `toolbox-dev-2026` hart im Code | `observability_helper.py:37` | OODA 4 |
| F7 | `save_manifest` hat aufgelöste Secrets ins Manifest geschrieben | real: `password: geheim123` | **behoben** `f37b73b` |
| F8 | Fehler beim Senden nur per `print`/`debug`; Daten weg, wenn O2 nicht erreichbar | `:277`, `toolbox.py:287` | OODA 4 |
| F9 | Cleanup nur in der DB, Dateien wachsen ohne Grenze | `toolbox.py:408` | OODA 4 |
| F10 | `app.log_level` wird ignoriert | `toolbox.py:491` | OODA 4 |
| F11 | keine Schalter je Kategorie | – | OODA 4 |
| F12 | ein Thread je Handler, kein definierter Flush | `:108,:216` | OODA 4 |
| F13 | `setup_production_logging` ungenutzt | grep | OODA 4 |
| F14 | o2_intel und ContainerManager nicht im Wheel | `pyproject.toml:86,94` | gemeldet |
| F15 | ContainerManager schrieb das Passwort im Klartext in die Container-Manifeste | real | **behoben** `f37b73b` |
| F16 | `paths.logs_dir` steht im Schema, wird nirgends benutzt | grep | OODA 4 |
| F17 | Manifest nach `/app/…` gemountet, das Image liest aber `/data/…` → im Container nie gelesen; SSH-Image: `chown -R /data` + `set -e` = Crash | real mit Docker | **behoben** `e3509d0`, `5f25461` |
| F18 | App-Start mit Checkout-`TB_HOME` schreibt `minio_cluster_config.json` ins Paket und lädt von `dl.min.io` | Proxy-Log | gemeldet |
| F19 | `import toolboxv2` ohne `TB_HOME` legt `<repo>/logs` an | Zeitstempel | OODA 4 (= F1) |
| F20 | Die Test-Suite schreibt trotz Schreibschutz in den Checkout (`logs/`, `test_cache.db.db`, `mods_sto/`) | `git status` | gemeldet |
| A | Thread-Leak: jedes `setup_logging` startet einen neuen DB-Worker, alte werden nie geschlossen | `25b3c63` | entfällt (DB raus); Regel: ein Thread |
| B | Loggername wandert: das globale `loggerNameOfToolboxv2` wird überschrieben, `get_logger()` hängt am letzten Setup | `25b3c63`, `:1034` | OODA 4 (fester Name) |
| C | Batch wird nach dem ersten Eintrag als audit/system eingestuft → Audit landet im falschen Strom | `25b3c63`, `:155` | OODA 4 (Kategorie je Eintrag) |

## 5. Tests heute (Baseline)

| Satz | Ergebnis |
|---|---|
| Gate: `test_core`, `test_clis`, `test_mini`, ContainerManager, tb_manifest, isaa `test_vfs` | 2415 Tests: 2349 grün / 22 rot / 44 skip; **NEU rot: 0** gegenüber master |
| schon vorher rot | a4_betriebsbefunde 3, docker_build 1, installer_smoke 8, cli_service_manager 2, depmanager 3, session 2, vfs_view 3 |
| `test_mini/test_system/test_logger.py` | 5 Tests: nur `setup_logging`, `get_logger`, `unstyle`; keine Inhalte, keine Pfade |

## 6. Fragen und Antworten (Runden 1–4)

| # | Frage | Antwort Owner → E-Nummer in `specs.md` |
|---|---|---|
| 1 | DB-Teile | nicht unser Thema; teils weg, teils tb_data |
| 2 | lokal anonymisieren? | ja |
| 3 | Hintergrund oder passiv? | nicht blockierend, „0 Unterbrechung“; **ein** Thread für Schreiben und Senden, darin async; Platte in Batches |
| 4 | Abhängigkeiten | stdlib + tb_manifest |
| 5 | Default je Kategorie | opt-in; error automatisch an; Kategorie telemetry entfällt |
| 6 | Secrets | Manifest wie öffentlich behandeln; Secrets nur als `${VAR}` aus `.env` |
| 7 | Log-Ordner | `paths.logs_dir` |
| 8 | Format | JSONL + Rotation aus der stdlib |
| 9 | SocketHandler | raus |
| 10 | O2-Setup | in tb_logger: lokal aufsetzen und remote anbinden; die CLI ruft tb_logger |
| 11 | o2_intel, OTel | beide draußen; JSON-Strom statt OTel |
| 12 | alte Logdateien | nichts tun, liegen lassen |
| 13 | Audit-API | kompatibel |
| 14 | Puffer | nie verwerfen; die Logdatei ist der Sendepuffer (Byte-Offset) |
| 15 | Salt | pro Installation |
| 16 | O2-Speicher | nur Platte; MinIO später über tb_data |
| 17 | Sender | Option a: asyncio-Streams + `ssl`, eigener kleiner HTTP/1.1-POST |
| 18 | Arbeitsweise | Funde sofort mitfixen und melden; zu jeder Änderung eine `.patch` |
