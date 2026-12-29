# tb_data — Phase 1: Bestand

Stand: `da7ab8c` · 2026-12-21 · Nur Beobachtung, kein Produktcode geändert.
Phasenplan der Session: 1 Bestand · 2 Analyse · 3 Entscheidungen (mit Owner) · 4 Specs · 6 Tests · 7 Bauen · 8 Validieren · 9 Umstellen · 10 Validieren.
Entspricht TB-Weg OODA 1 (= Phase 1–3), OODA 2 (= 4), OODA 3 (= 6), OODA 4 (= 7–9), OODA 5 (= 10).

## 1. Was heute „permanente Daten“ speichert — 11 Bausteine, ~11 500 Zeilen

| # | Baustein | Datei (Zeilen) | Verantwortung heute | Backend | Verschlüsselung |
|---|---|---|---|---|---|
| A | `BlobStorage` + `BlobFile` | `utils/extras/blobs.py` (1568) | Blob-Client: create/read/update/delete/list, Watch, Sync, Modus-Erkennung (SERVER/DESKTOP/MOBILE/OFFLINE), dateiähnliche API (`BlobFile` → json/yaml/pickle) | MinIO, Rückfall SQLite (`MobileDB`) | Fernet, Schlüssel = Device-Key oder `key=` |
| B | `MobileDB` | `utils/extras/db/mobile_db.py` (1039) | SQLite-Blobspeicher: put/get/list, Dirty-Tracking, Sync-Status, Konflikte, Watch-Poller, Größenlimit, Manifest (`path → checksum,ts`) | SQLite (WAL, thread-local) | keine eigene, nur Flag `encrypted` |
| C | `MinIOManager` | `utils/extras/db/minio_manager.py` (1043) | MinIO/mc-Binary installieren, Instanzen starten/stoppen, `mc mirror`/Replikation | Prozess + `mc` | – |
| D | `create_minio_client` | `utils/extras/db/minio_helper.py` (35) | Minio-Client aus Dict | – | – |
| E | `ScopedBlobStorage` | `utils/extras/db/scoped_storage.py` (1038) | 6 Scopes (PUBLIC_READ/RW, USER_PUBLIC/PRIVATE, SERVER, MOD), Policy, Pfadbau, Cache, Bucket je Scope | MinIO, USER_PRIVATE zusätzlich `MobileDB` | nur USER_PRIVATE, Fernet(sha256(Device-Key + user_id)) |
| F | `FileHandlerV2` (`FileHandler`) | `utils/system/file_handler.py` (1091) | Key/Value je Mod: `.config` (lokal, verschlüsselt) und `.data` (Scope aus Dateiname, Backend AUTO→CB=Cloud) | JSON-Dateien in `TB_HOME/.config|.data/<mod>/`, sonst `ScopedBlobStorage` | `.config` + `private.data`: Fernet mit Device-Key |
| G | `Code`, `DEVICE_KEY` | `utils/security/cryp.py` (537) | Device-Key erzeugen/laden (`.info/device.enc`, AES-GCM mit sha256(`TB_R_KEY`)), Fernet, AES-GCM, RSA, Hash | Datei | – |
| H | `FileCache`, `MemoryCache` | `utils/system/cache.py` (59) | `@app.tb(memory_cache/file_cache)` | shelve / dict | keine |
| I | Mod `DB` | `mods/DB/` (2973): `tb_adapter.py`, `local_instance.py` (LC), `reddis_instance.py` (LR/RR), `blob_instance.py` (CB), `ui.py`, `types.py` | Globale Key/Value-DB per `TBEF.DB.GET/SET/DELETE/IF_EXIST/APPEND_ON_SET`, Modus aus `DB_MODE_KEY` | LC: `MiniDictDB.json`; LR/RR: Redis; CB: MinIO Bucket `tb-servers`, Rückfall SQLite `~/.tb_server_cache` | LC: ganze Datei Fernet(Device-Key); LR/RR/CB: **keine** |
| J | `CloudM.UserDataAPI` | `mods/CloudM/UserDataAPI.py` (1218) | HTTP-API `get/set/delete/list_data`, `get/set_mod_data`, Mod-Permissions, Access-Log, `ModDataClient` | `ScopedBlobStorage` je User (MinIO oder lokale SQLite `data_dir/user_data/<uid>.db`) | wie E |
| K | `CloudM.LiveSync` | `mods/CloudM/LiveSync/` (~5 800) | Ordner-Sync zwischen Geräten: Shares (Token), WS-Protokoll, presigned URLs, Index (aiosqlite), Konflikt-Kopien, `.sync-trash`, Account-Sync über UserDataAPI (`data_api_sync`, `account_bridge`) | MinIO `tb-shared`, UserDataAPI | zlib → AES-256-GCM, Share-Key im Token; Account-Sync mit `user_pass_sync` |

Nebenspeicher (nicht „Daten-API“, aber permanent): `mods/CloudM/LiveSync/share_store.py` (Shares, AES-GCM mit Device-Key), `mods/CloudM/auth/device_account.py` (`data_dir/device_owner.json`), `utils/system/session.py` (CLI-Session-Tokens via `BlobFile`), `mods/CloudM/auth/user_store.py` (User-Records via `TBEF.DB`), `utils/system/state_system.py` (`tbState.yaml`, Mod-Zip-Versionen — **kein** Nutzerdatum, nicht tb_data).

## 2. File-Map: wer nutzt was

### A/B `BlobStorage` / `BlobFile` (21 Produktdateien)

| Aufrufer | Wie | Daten |
|---|---|---|
| `utils/toolbox.py:265-266` | `app.root_blob_storage`, `app.desktop_blob_storage` (je eine Instanz beim Start) | Standard für alle `BlobFile` ohne `storage=` |
| `utils/system/session.py` | `BlobStorage(...)`, `BlobFile(key=Device-Key)` | CLI-Session-Token |
| `mods/CloudM/LogInSystem.py:55-622` | eigene `BlobStorage`, `cli_sessions/<user>/session.json` | Session |
| `flows/mini/minicli.py` | `cli/macros.json`, `cli/context.c` | CLI-Zustand |
| `flows/isaa/icli.py:12926-13257` | `isaa/dreamer/*.json` | Agent-Zustand |
| `mods/isaa/base/audio_io/omni.py` | `BlobFile(key=…)` | Audio-Profile |
| `mods/FileWidget.py` | Upload/Download in Blobs, `BlobStorage(root.servers, …)` | Nutzerdateien |
| `mods/WidgetsProvider/StorageUtil.py` | `users/<hash>/<name>/bords` | Widget-Boards |
| `mods/WhatsAppTb/client.py` | `BlobStorage()`, `BlobFile` | Dokumente |
| `mods/PasswordManager.py:155` | `app.root_blob_storage` | Passwörter |
| `mods/DB/ui.py:47,83` | Status/Listing von `root_blob_storage` | Admin-UI |
| `utils/workers/event_manager.py:1196` | `system/topology_state.json` | Worker-Topologie |
| `utils/workers/fast/wizard_api.py` | Wizard-Session | Onboarding |
| `utils/clis/user_dashboard.py:736` | `claim/<user>/jwt.c` | JWT |
| `mcp_server/managers.py:83-137` | API-Keys-Datei | MCP-Keys |
| `flows/desktop/bgws.py`, `flows/exotic/o2_intel.py`, `exotic/tb_browser/…` | einzelne Dateien | diverses |

### I Mod `DB` — 87 Aufrufe in 24 Dateien (`GET` 43 · `SET` 24 · `DELETE` 15 · `IF_EXIST` 4 · `APPEND` 1)

| Aufrufer (Anzahl) | Key-Namensräume |
|---|---|
| `CloudM/AdminDashboard.py` (22), `CloudM/auth/db_helpers.py` (10) + `AuthHelpers.py` (9) + `user_store.py` | `AUTH_USER::`, `AUTH_USER_EMAIL::`, `AUTH_USER_PROVIDER::`, `USER::`, `User::`, `CLERK_USER::`, `invitation::`, `email_waiting_` |
| `ContainerManager/__init__.py` (15) | `CONTAINER::`, `CONTAINER_USER::`, `CONTAINER_SSH_PORT_` |
| `WidgetsProvider/StorageUtil.py` (7), `Kurse/store.py` (5), `DashboardAPI.py` (5), `CodeVerification.py` (4), `UserInstances.py` (4) | `user_instances::`, `SharedSection::`, … |
| `utils/clis/user_manager.py`, `db_cli_manager.py`, `workers/fast/tray_api.py`, `__main__.py`, `Minu`, `TruthSeeker`, `UltimateTTT`, `CounterTracker`, `Canvas`, `isaa/live_harness` | einzelne Keys |

### E/J `ScopedBlobStorage` / `UserDataAPI`

| Aufrufer | Wie |
|---|---|
| `mods/CloudM/UserDataAPI.py:155` | `StorageProvider` je User |
| `mods/CloudM/UserDashboard.py:3132` | eigene Instanz, lokale DB `~/.tb_user_files/<uid>.db` |
| `utils/system/file_handler.py:402` | `UserDataAPIBackend` (Import kaputt, s. P2 F2) |
| `utils/clis/user_manager.py` | nur `Scope` |
| `LiveSync/data_api_sync.py`, `HabitTracker`, `Minu/user.py`, `clis/first_run.py`, `workers/server_worker.py` | UserDataAPI über HTTP / `run_http` |

### F `FileHandler` (Mixin oder Instanz)

| Aufrufer | Datei |
|---|---|
| `App.config_fh` (`<id>.config`: debug, provider, ac_user, Autocomplete) | `utils/toolbox.py:190` |
| `class Tools(MainTool, FileHandler)` | `mods/DB/tb_adapter.py`, `mods/CloudM/module.py` (`modules.config`), `mods/CloudM/extras.py`, `mods/SocketManager.py`, `mods/MinimalHtml.py` |
| `FileHandler(...)` | `mods/isaa/module.py:634` |

### G `cryp` (32 Dateien) — Device-Key-Nutzer

`blobs.CryptoLayer`, `scoped_storage.ScopedCryptoLayer`, `file_handler` (`Code()`), `DB/local_instance`, `DB/tb_adapter` (`Code.DK()()`), `session.py`, `LiveSync/config.py` (HMAC-Signatur der Share-Tokens), `LiveSync/share_store.py`, `minicli`, `mcp_server`, `user_dashboard`. Übrige (`AuthHelpers`, `P2PRPC*`, `email_services` …) nutzen nur Hash/RSA/Fernet, nicht ruhende Daten.

### C/D MinIO-Verwaltung

| Aufrufer | Wie |
|---|---|
| `utils/clis/db_cli_manager.py` (`tb db …`) | `MinIOManager`, `MinIOCLIManager`, `ClusterConfig` |
| `utils/extras/blobs.py:50` | importiert `MinIOManager` u. a., nutzt sie **nicht** |
| `LiveSync/minio_helper.py` | eigener Client, presign, eigener Bucket `tb-shared` |

## 3. Konfiguration — wo heute was eingestellt wird

| Quelle | Schlüssel | Gelesen von |
|---|---|---|
| Manifest `database.mode` (LC/LR/RR/CB) | → Converter schreibt Env | `tb_manifest/schema.py:52,210`, `converter.py:232,356` |
| Manifest `database.minio.*` | endpoint, keys, bucket, cloud_* | Converter → `.env` |
| Manifest `observability.sync` | „belongs to tb_data“ (MinIO-Logsync) | heute niemand |
| Env `DB_MODE_KEY`, `DB_MODE_KEY_TEST` | Modus Mod `DB` | `tb_adapter.py:91`, `__main__.py:2880` |
| Env `IS_OFFLINE_DB` | SQLite statt MinIO | `toolbox.py:265`, `blob_instance.py` |
| Env `MINIO_ENDPOINT/ACCESS_KEY/SECRET_KEY/SECURE` | lokaler MinIO | `blobs`, `scoped_storage`, `blob_instance`, `UserDataAPI`, `UserDashboard` (je eigene Defaults) |
| Env `CLOUD_ENDPOINT/ACCESS_KEY/SECRET_KEY/SECURE` vs. Manifest `MINIO_CLOUD_*` | Cloud-MinIO | `blobs`, `blob_instance` |
| Env `TB_R_KEY` (Default `"randomstring"`), `DEVICE_KEY_DIR` | Device-Key | `cryp.py:37` |
| Env `TB_USER_FILES_DB`, `SERVER_ID`, `DB_CACHE_TTL`, `DB_CONNECTION_URI`, `DB_PASSKEY`, `DB_USERNAME` | diverses | `UserDashboard`, `blob_instance`, `tb_adapter` |

## 4. Speicherorte auf der Platte

| Ort | Wer | Über `tb_manifest`? |
|---|---|---|
| `TB_HOME/.data/<app-id>/MiniDictDB.json` | DB LC | ja (`app.data_dir`) |
| `data_root()/blob_cache/blobs.db` | BlobStorage | ja |
| `TB_HOME/.config/<mod>/`, `TB_HOME/.data/<mod>/` | FileHandler | ja |
| `.info/device.enc`, `.info/livesync_shares.enc` | cryp, LiveSync | ja (oder `DEVICE_KEY_DIR`) |
| `data_dir/user_data/<uid>.db`, `data_dir/account_sync/*` | UserDataAPI, LiveSync | ja |
| `~/.tb_server_cache/<server>/offline.db` | DB CB-Rückfall | **nein** |
| `~/.tb_user_files/<uid>.db` | UserDashboard | **nein** |
| `~/.toolboxv2/mobile_data.db` | `create_mobile_db` Default | **nein** |
| MinIO-Buckets `user-data-enc`, `tb-servers` (2×: DB CB **und** SERVER_SCOPE), `tb-public-read`, `tb-public-rw`, `tb-users-public`, `tb-users-private`, `tb-mods`, `tb-shared` | A, I, E, K | – |

## 5. Bestehende Tests (Baseline, eigene venv, Py 3.12, `pytest -q`)

| Satz | Ergebnis |
|---|---|
| `tests/test_mini/test_blob_db.py` | 25 passed |
| `tests/test_mini/test_extras/test_blobs.py` | 38 passed, 8 deselected |
| `tests/test_mini/test_system/test_file_handler.py` | 40 passed |
| `tests/test_mini/test_system/test_session.py` | 10 passed, **2 failed** (`TestSessionStorage::test_clear_session_token_deletes_blob_and_clears_attributes` — Speicherbezug!, `TestSessionNetwork::test_download_file_writes_chunks_to_disk`), Alt-Fehler |
| `tests/test_mini/test_cli_session.py` | 11 passed |
| `tests/test_mini/test_cloudm/test_LiveSync/` (9 Dateien) | 136 passed |

Hinweis: Lauf mit `pytest` direkt, nicht `tb --test` (Konvention) — Baseline über `tb --test` folgt in Phase 6.

## 6. Bestehende Doku

`docs/storage/` (`index.md`, `ref_blobdb.md`, `ref_database.md`, `blob_sharing_api.md`, `blob_watch_api.md`), `toolboxv2/tb_data/README.MD` (Rohfassung Owner: Challenge/Token-API, ein Master-Writer, Queue, Auto-Sync übers Manifest).
