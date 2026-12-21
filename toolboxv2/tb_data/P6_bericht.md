# P6 – tb_data Implementierung: Bericht

Branch `claude/bold-sagan-kjkkli`, Basis `e366b01` (Merge der freigegebenen Specs), Patch `patches/P6_tb_data_impl.patch`.

## 1. Ergebnis

| Punkt | Stand |
|---|---|
| Eingefrorene Tests `tb_data/tests/` | 138/138 grün (fast+slow), online 1/1 gegen echten MinIO; keine Testdatei geändert |
| Paket | `toolboxv2/tb_data/` 11 Module, 1 659 Zeilen (ohne Tests), `pyproject.toml` (tb-data 0.1.29, uv-Workspace-Member), `README.MD` |
| tb_manifest N1–N5 | umgesetzt; N2/N5 als **Übergang bis Phase 8** (Owner-Entscheidung, s. §3) |
| Eingang `tb data` | früher Zweig in `__main__.py` wie `tb logs`: kein App-Start, kein `.config`, Exit 0/1/2 |

## 2. Prüfungen V1–V8

| # | Prüfung | Ergebnis |
|---|---|---|
| V1 | `tb --test data` | 138 passed; `--online` mit `TB_TEST_MINIO_BIN` (MinIO aus Quelle gebaut): 1 passed |
| V2 | 5 Läufe + seriell | 5 × 138 passed (27,6–32,7 s); `-- -n 0`: 138 passed, 42,4 s |
| V3 | eingebaute Fehler | 22/22 machen ≥ 1 Test rot (Tabelle §2.1); Quellen danach md5-gleich |
| V4 | Laufzeitwächter | keine Meldung; langsamster fast-Test 1,23 s (`test_export_audited`); alles > 2 s ist SLOW |
| V5 | Baseline vorher/nachher | Hauptlauf 163 → 162 failed (13 errors gleich; −1 ist der instabile b7-Test, F6); tb_logger 106/1 skip, kurse 13, data 138 grün; `git status` vor/nach gleich. **Neu rot außerhalb data: 0** (8 N2/N5-Tests angepasst, §2.4) |
| V6 | Handprüfung `tb data …` | alle Schritte wie erwartet (§2.3) |
| V7 | Klartextsuche | `strings -n 6` + `grep -a` über `.data/<app>/` (db, -wal, -shm, blobs) von 3 Stores: 0 Treffer für die Marker; Exportpaket: 0 Treffer, Paket-Key nicht im tar |
| V8 | `wc -l` | §2.2 |

### 2.1 V3 – eingebaute Fehler (Anzahl roter Tests)

| Fehler | rot | Fehler | rot |
|---|---|---|---|
| Klartext statt GCM | 5 | `pickle.loads` im Migrator | 1 |
| AAD ohne ns/key | 3 | `eval` statt `literal_eval` | 1 |
| ohne `BEGIN IMMEDIATE` | 3 | migrate ohne Marker | 2 |
| Key still neu erzeugen | 2 | Poller liefert eigene Seqs | 2 |
| Paket-Key ins tar | 1 | Callback-Fehler bricht Schreiben | 1 |
| Tombstones nicht exportiert | 3 | Stück-AAD ohne Index | 2 |
| `since` ignoriert | 2 | letztes Stück ungeprüft | 1 |
| keine Konfliktkopie | 6 | alte Blob-Datei bleibt | 1 |
| Key-Material im Audit | 1 | Manifest ignoriert | 16 |
| `LIKE` statt wörtlichem Präfix | 1 | Bedienfehler Exit 1 statt 2 | 1 |
| N4 strict ohne Fehler | 1 | Namensraum ungeprüft | 1 |

### 2.3 V6 – Handprüfung (eigene Temp-`TB_HOME`, echter Eingang `tb data`)

| Schritt | Ergebnis |
|---|---|
| `status` auf leerem Home | Exit 0, kein Altdaten-Hinweis, nur `.data/<app>`, `.info/tb_data.key`, Manifest |
| zwei App-IDs schreiben (API, inkl. 2,6-MB-Blob) | getrennte DBs; `status --app-id app2` seq 3 |
| `export - \| import - --key` A→B | 3 übernommen; zweiter Import 3 unverändert; falscher Key → Exit 1 „wrong package key“; B liest Wert + Blob |
| `rekey` mit `TB_DATA_KEY` | „wrapped“; ohne Variable → Exit 1 mit Hinweis; mit → `key_wrapped: True` |
| `migrate --dry-run` / echt / nochmal (Legacy-Fixtures) | Hinweis genau einmal je Aufruf; 15+5+3+4 Werte; seq 27, 12 Namensräume; Wiederholung „already migrated“, ohne Hinweis |
| `migrate --manifest` (`--dry-run`, echt, nochmal) | entfernt `database.mode/redis`, `.bak` angelegt; danach „no old keys“ |
| Bedienfehler | unbekannter Befehl, fehlendes `--key` → Exit 2 |
| App-Start mit Altdaten (`tb -v`) | kein Hinweis – erwartet, kein App-Pfad öffnet heute einen Store (F5) |

### 2.4 V5 – angepasste Tests (Owner: „Tests jetzt anpassen“)

Nach N2/N5 waren 8 Tests rot, weil sie entfallenes Verhalten prüften. Sie prüfen jetzt das neue Verhalten:

| Test vorher | Jetzt |
|---|---|
| `test_tray_daemon_integration::TestProfileDefaults::{local,server,developer}…` (3) | Presets enthalten **kein** `database.mode` mehr (übrige Asserts unverändert) |
| `test_config_wizard::test_save_load_preserves_database_mode` | `test_save_drops_old_database_mode`: `save_manifest` schreibt `database.mode` nicht, neue tb_data-Felder vorhanden |
| `test_manifest_converter::test_services_json_content` | `services.json` ohne Block `database` |
| `…::test_suggest_env_vars_for_redis`, `…_for_minio` | `test_no_db_env_vars_suggested[LR,RR,CB]`: kein `DB_CONNECTION_URI`, `MINIO_*`, `DB_MODE_KEY`, `IS_OFFLINE_DB` |
| `…::test_append_missing_env_vars_creates_file` | ohne DB-Modus, löscht `TB_COOKIE_SECRET` und erwartet genau diesen Vorschlag (vorher abhängig von der Reihenfolge) |

Gegenprobe: Mit `database.mode` wieder im Preset und `save_manifest` ohne Filter werden 3 Tests rot (Preset, Speichern, Onboarding).

Der erste V5-Lauf zeigte außerdem 2 rote Tests in `test_first_run_onboarding`. Das war eine echte Regression (Onboarding: „manifest unreadable“). Behoben nach Owner-Entscheidung (§3); die Tests sind jetzt grün.

### 2.2 V8 – Zeilen

| Datei | Zeilen | Datei | Zeilen |
|---|---|---|---|
| store.py | 476 | blobs.py | 114 |
| migrate.py | 314 | notify.py | 107 |
| package.py | 220 | crypto.py | 78 |
| keys.py | 143 | `__init__`/settings/errors | 34/28/25 |
| cli.py | 120 | **Summe** | **1 659** (Richtwert 1 350) |

Begründung > 250:
- **store.py (476):** öffentliche API (§3: `Store`, `Namespace` mit 16 Methoden), Schema, eine Transaktionsklammer für alle Schreibwege (Busy, Rollback räumt Blobs, Notify nach COMMIT, Tombstone-Pflege), Streaming-Writer, `status/fix`, fork/atexit. Ein Aufteilen hätte private Querzugriffe nur verschoben.
- **migrate.py (314):** fünf eigene Nur-Lese-Decoder (E34 verbietet Altcode-Import): `device.enc`, Fernet/MiniDictDB, FileHandler, BlobStorage-pickle (Unpickler ohne Klassen), CB `offline.db`, dazu optional MinIO und `--manifest`. Je Quelle ~40 Zeilen.
- Mehrumfang ggü. Richtwert (~300 Z.) fast vollständig aus diesen beiden; keine toten Pfade (ruff F/B sauber bis auf 2 × `zip()` ohne `strict` – Absicht, gleiche Längen).

## 3. Eigene Entscheidungen

| Thema | Entscheidung | Grund |
|---|---|---|
| N2/N5 (Owner) | alte Felder `database.mode/local/redis/minio`, `observability.sync` bleiben im Schema mit Beschreibung „hat keine Wirkung; `tb data migrate --manifest`“; nicht mehr gespeichert, nicht mehr in Defaults/Converter; strict → Fehler, `validate` → Hinweis | vollständiges Entfernen bricht `toolbox.py:246`, `file_handler.py:715`, `init_onboarding.py:406`, Service-Manager, Dashboard und den eingefrorenen `tb_manifest/tests/test_schema.py:151` |
| Konflikt mit Tombstone-Verlierer | keine Kopie (nichts zu retten), Konfliktzeile + Audit trotzdem | §9.3 schweigt |
| `status(fix=True)` | zusätzlicher Key `removed` | P15 nennt nur Lesefelder |
| Paket | Feld `check` (mit Paket-Key versiegelt) | falscher Key → `PackageError` vor jeder Schreibung |
| App-ID-Fallback | Präfix `main`, wenn `last-app-prefix.txt` fehlt | sonst leerer Präfix `-<node>` |
| Hinweis auf Altdaten | stderr einmal je Store-Pfad und Prozess; an tb_logger nur `info` | sonst doppelte Terminalzeile |
| Notify-Eigenfilter | Seqs vor COMMIT merken, Poller überspringt sie | kein Doppelaufruf im selben Prozess |
| N2-Presets (Owner, V5) | `database.mode` aus `PROFILE_DEFAULTS` gestrichen; neue API `tb_manifest.set_values({dotted: value})` (Lock, Roh-Datei mit `${VAR}`, Validierung, sonst nichts geschrieben); `first_run.apply_profile`, `manifest_cli set`, `toolbox_admin.manifest_set` (schrieb ohne Lock), `feature_manager` nutzen sie; kein Aufrufer schreibt das Manifest mehr selbst | Preset schrieb `database.mode` roh ins strikte Standard-Manifest → Onboarding „manifest unreadable“ |
| MinIO-Fehler beim Migrieren | `except Exception` → laut gemeldet, Quelle rot, rc=1 | minio wirft eigene, nicht gemeinsame Typen |

## 4. Funde (gemeldet, nicht behoben)

| # | Fund |
|---|---|
| F1 | specs §14 heißt „Umstellung (Phase 9…)“, Auftrag nennt Phase 8 – Nummerierung angleichen |
| F2 | Die 8 N2/N5-Tests sind angepasst (§2.4). Die übrigen Leser von `database.mode` bleiben bis Phase 8 (§7 Punkt 8) |
| F6 | `test_job_session_isolation::test_b7_job_create_default_is_not_chat_session` flackert (einmal grün, einmal rot, unabhängig von tb_data) |
| F7 | `toolbox_admin.manifest_get`, `manifest_cli get` lesen das Manifest weiter roh (nur lesend, unverändert) |
| F3 | Container-HOME enthält `~/.tb_server_cache` → `tb data status` meldet hier korrekt „old data found (cb_offline)“ |
| F4 | MinIO-Server ruft beim Start `dl.min.io` (Update-Check); im Testnetz blockiert, harmlos. Test-Harness könnte `MINIO_UPDATE=off` setzen (eingefroren, daher nur Vorschlag) |
| F5 | Hinweis „beim Start“ (E38) greift heute nur in `tb data …`, weil noch kein App-Pfad einen Store öffnet; wirkt in der App erst ab Umstellung |

## 5. Blockiert

Nichts.

## 6. Vorschläge Specs-Nachtrag

1. §9.3: „Ist der Verlierer ein Tombstone, entsteht keine Kopie; Konfliktzeile und Audit bleiben.“
2. P15: `status(fix=True)` liefert zusätzlich `removed: [Dateien]`.
3. §10: Paket-Manifest enthält `check` (Key-Probe), falscher Key → `PackageError` ohne Schreibung.
4. P4: App-ID-Fallback-Präfix `main`.
5. E38: Hinweis stderr einmal je Prozess und Store; tb_logger-Stufe `info`.
6. N2/N5: Übergangsregel (Felder bleiben wirkungslos im Schema bis Phase 8) festhalten.
7. §14-Phasennummer (F1).

## 7. Vorbereitung Phase 8 (erste umstellbare Aufrufer, aus §14)

| Reihenfolge | Aufrufer | Ziel | Fundstellen | Aufwand |
|---|---|---|---|---|
| 1 | `utils/clis/user_manager.py`, `utils/clis/db_cli_manager.py` (ohne MinIO-Teil) | tb_data direkt | 3 / 2 | S (½ Tag) |
| 2 | `mods/CodeVerification.py` | ns `codeverification` | 4 | S |
| 3 | `utils/workers/fast/tray_api.py` (`LIVE_UI::`) | ns `tray` | wenige | S |
| 4 | `mods/ContainerManager` (`CONTAINER*`, `web_ui`) | ns `containermanager` | 35 | M (1–2 Tage) |
| 5 | `mods/CloudM/AdminDashboard.py`, `DashboardAPI.py` | ns `cloudm.*` | 22 + x | M |
| 6 | `mods/CloudM/auth/*` (`db_helpers`, `state`, `api_session`, `AuthHelpers`) | ns `cloudm.auth` | 31 | L (Auth-Pfad, Tests nötig) |
| 7 | `BlobFile`/`FileHandler` → dünne Adapter | tb_data | `file_handler.py`, `blobs.py` + ~25 Nutzer | M |
| 8 | `database.mode`-Leser entfernen, dann N2/N5 vollständig | – | `toolbox.py:246`, `file_handler.py:715`, `init_onboarding.py:406`, `manifest_service_manager.py:256/287`, `user_dashboard.py:1220`, `toolbox_admin.py`, `manifest_cli.py:863`, ContainerManager `web_ui` | M |
| später | Nutzerdaten (`WidgetsProvider`, `Kurse`, `Minu`, …) | UserDataAPI | – | mit CloudM-Umbau |

Empfehlung: 1–3 als Pilot (klein, intern, ohne Nutzerdaten), dann 4–6; Punkt 8 erst, wenn kein Leser von `database.mode` mehr übrig ist.
