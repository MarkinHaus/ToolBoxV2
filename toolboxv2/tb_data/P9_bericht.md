# Phase 9 – Umstellung des Bestands auf tb_data: Bericht

Base `a7fda8d` · Branch `claude/nifty-rubin-72mi08` · Patch `patches/P9_tb_data_umstellung.patch`

**Stand:** Alle Schritte 1–8 umgesetzt. **Blockiert:** das Entfernen von N2/N5 aus dem Schema (Teil von Schritt 7), weil ein eingefrorener Test es prüft (siehe „Blockiert“).

## 1. Commits

| Commit | Schritt |
|---|---|
| `f0eac6d` | S1 Präfix-Router `tb_data/router.py`, `migrate.py` importiert ihn |
| `a9e483e` | S4 Mod `DB` = Adapter (E45); MiniDictDB/Redis/Blob/Modus gelöscht |
| `13d804b` | S2 Pilot: CodeVerification, tray_api, user_manager, db_cli_manager-Shell |
| `9d62a22` | S3a ContainerManager, AdminDashboard |
| `18ebe9a` | S3b CloudM auth, DashboardAPI, UserDashboard, UserInstances, email_services |
| `75796b0` | S5 BlobFile/FileHandler-Adapter, BlobStorage-Nutzer direkt |
| `26cee51` | S6 MobileDB, MinIO-Manager, MinIO-Setup gelöscht |
| `47debbf` | S7 `database.mode`-/`DB_MODE_KEY`-Leser entfernt |
| `c6e70af` | S8 `UPGRADE.md` |
| `a3ef771` | V3-Lücke im scoped_storage-Test geschlossen |

Reihenfolge S4 vor S2/S3: Nutzerentscheidung „Adapter zuerst“.

## 2. Aufrufer → Namensraum

Router (§17 P1) gibt es genau einmal: `toolboxv2/tb_data/router.py` (`target_ns`). Nutzer: `migrate.py`, `mods/DB/tb_adapter.py`, `CloudM/auth/db_helpers.py` (einzige CloudM-Speicherschicht).

| Aufrufer | Namensraum | Weg |
|---|---|---|
| `utils/clis/user_manager.py` | `cloudm.auth` | tb_data direkt |
| `utils/clis/db_cli_manager.py` | alle (Explorer) | tb_data direkt |
| `mods/CodeVerification.py` | `codeverification` | direkt, `update_json` |
| `utils/workers/fast/tray_api.py` | `tray_api` | direkt |
| `mods/ContainerManager` | `containermanager` | direkt, Pools atomar |
| `CloudM/AdminDashboard.py`, `DashboardAPI.py`, `UserDashboard.py` | über Router (`cloudm.auth`, `.dashboard`, `.userinstances`) | `db_helpers` |
| `CloudM/UserInstances.py` | `cloudm.userinstances` | `db_helpers` |
| `CloudM/email_services.py` (Warteliste) | `cloudm.dashboard` | `update_json` |
| `CloudM/auth/*` | `cloudm.auth` | `db_helpers` |
| `utils/system/session.py`, `CloudM/LogInSystem.py` | `cli_sessions` | direkt (alte Sessions nicht übernommen, Nutzerentscheidung) |
| `mods/PasswordManager.py` | `passwordmanager` | direkt |
| `mods/FileWidget.py` | `filewidget` (Key `<uid>/<pfad>`) | direkt, `open_writer` |
| `mods/WhatsAppTb/client.py` | `whatsapptb.docs` | direkt |
| `flows/exotic/o2_intel.py` | `blob.o2_intel_reports` | direkt |
| `utils/extras/db/scoped_storage.py` (lokal) | `scoped_storage.private` | direkt (statt MobileDB) |
| Mod `DB` (Nutzerdaten-Mods) | Router, Rest `legacy.db` | Adapter |
| `FileHandler` | `fh.<name klein>.config/.data` | Adapter |
| `BlobFile` | `blob.<blob_id klein>` | Adapter |

Neue Konvention: Werte als natürliches JSON; Altwerte (`str(dict)` aus MiniDictDB) liest `utils/system/legacy_value.parse` (json, sonst `ast.literal_eval`, nie `eval`).

## 3. Gelöschte Dateien (grep vorher)

| Datei | Aufrufer laut grep | Behandlung |
|---|---|---|
| `mods/DB/local_instance.py` (MiniDictDB) | Mod DB, eingefrorene Fixtures | Adapter; Fixtures laufen nur auf `<base>` |
| `mods/DB/reddis_instance.py`, `blob_instance.py`, `types.py` | Mod DB, `DB/ui.py`, `bgws.py`, `__main__` | entfernt |
| `utils/extras/db/mobile_db.py` | `scoped_storage.py:38`, `db_cli_manager` | umgestellt |
| `utils/extras/db/minio_manager.py` | nur `db_cli_manager` | MinIO-Teil entfernt |
| `utils/extras/db/minio_helper.py` | keine (LiveSync hat ein eigenes, bleibt) | – |
| `tests/test_mini/test_blob_db.py` | – | BlobDB gelöscht (E45) |
| MinIO-Teil `db_cli_manager` (1388 → ~120 Z.) | `user_manager` (`DEFAULT_BASE_DIR`), `__main__` (`db status`), `service_manager`, `user_dashboard` | angepasst |
| Compose `minio`, `minio-init`, Volume | `tb-registry`-Default `minio:9000` | auf externes MinIO |
| Installer-/Tauri-Option `minio` | `installer.sh/.ps1`, Kopien in `src-tauri`, `installer.rs` | entfernt |
| CI `IS_OFFLINE_DB` | `build.yml` | entfernt |

Erwähnungen ohne Wirkung bleiben: Kommentare `isaa/base/hybrid_memory.py`, `icli2/termguard.py`; `flows/isaa/atomic_icli.json` (generierter Hash-Snapshot, ohnehin veraltet).

## 4. Adapter

| Adapter | Zeilen | Inhalt |
|---|---|---|
| `mods/DB/tb_adapter.py` | 128 | gleiche API/Rückgaben wie LC (`get` Präfix-Liste, `all`, `all-k`, `set`, `delete`, `if_exist`, `append_on_set`) |
| `utils/extras/blobs.py` | 82 | `BlobFile` (r/w, `key=`-Schicht, json); `read/write_pickle`, `BlobStorage`, Watch entfallen |
| `utils/system/file_handler.py` | 140 | Legacy- und Kurz-API, Mixin-tauglich; Scopes/Backends/Async entfallen |
| `CloudM/auth/db_helpers.py` | 68 | `get/put/remove/scan` + alte `_db_*` |

Kein Doppelschreiben, keine Modus-Umschaltung.

## 5. Teständerungen (Bestand)

| Test | Änderung | Grund |
|---|---|---|
| `test_mini/test_blob_db.py` | gelöscht (25) | BlobDB entfällt (E45) |
| `test_core/test_live_ui_owner.py` TestOwnerMounts | Fake-DB → echter tb_data | Speicher gewollt geändert; Gegenprobe Altcode rot |
| `test_cloudm/test_auth_core.py`, `test_auth_api.py` | TBEF.DB-Fake → `StoreApp` (echter Store) | TBEF.DB entfällt im Login-Pfad |
| `test_auth_core`: `test_parse_db_result_handles_bytes`, `_extracts_first_item_from_list`; `test_auth_flow`: `_bytes`, `_list` | entfernt | Entpacken von TBEF.DB-Ergebnissen entfällt |
| `test_auth_core` `test_store_oauth_state_persists_in_db` | `json.loads` entfernt | Wert ist JSON-Objekt |
| `test_auth.py`, `test_auth_flow.py` | MagicMock-App → `StoreApp`; Aufrufprüfung → Key-Prüfung | gleiche Aussage über den echten Weg |
| `test_extras/test_blobs.py` | ServerStatus/CryptoLayer/Watch/BlobStorage/MinIO/pickle entfernt; BlobFile-Tests auf echten Store, + Custom-Key | Klassen gewollt gelöscht (E34) |
| `test_system/test_file_handler.py` | Scope/UserContext/Backend/Async/Factory/Alias entfernt; Legacy-API bleibt | gewollt entfallen |
| `test_system/test_session.py` TestSessionStorage, `test_cli_session.py` | BlobStorage-Mocks → echter Store; `_get_blob_name` → `_session_key` | Speicherort gewollt geändert |
| `test_core/test_data_root.py` | `..._default_base_is_tb_home` → `..._has_no_own_base_path` | FileHandler hat keinen Pfad mehr |
| `test_core/test_installer_protocol.py` | Fixture `"nginx minio"`, erwartet `"nginx"` | Option `minio` gewollt entfernt |
| `test_mini/test_profile_presets.py` | `..._is_offline_db` entfernt, Layering ohne DB-Keys | Presets ohne DB-Modus |
| `conftest.py`, 5 Testdateien, `docs/.../gate.py` | `IS_OFFLINE_DB` entfernt | Variable wird nirgends gelesen |
| `ContainerManager/tests/fakes.py` | FakeDB = echter Store `cmtest-<uuid>` | Double nur an Prozessgrenze |

Eingefroren und unverändert: `tb_data/tests/`, `tb_manifest/tests/`. `MinioTest` und `make_legacy_fixtures.py` laufen nur noch auf `<base>` (sie importieren gelöschten Altcode; Nutzerentscheidung).

## 6. Neue Tests (`toolboxv2/tests/test_data_umstellung/`, Bereich `data`)

36 Tests, alle über den echten Weg (Mod-API → tb_data im richtigen Namensraum → neuer Prozess liest; Klartextprüfung). Migrations-Tests mit den Legacy-Fixtures.

| Datei | Inhalt | vorher rot |
|---|---|---|
| `test_db_adapter.py` | Adapter, migrierte Werte | 3/3 |
| `test_password_manager_store.py` | Vault | 1/1 |
| `test_pilot.py` | CV, Tray, UserManager, `tb db` | rot außer 2 Migrations-/List-Tests (schon über Adapter grün) |
| `test_mods.py` | Container, AdminDashboard, Auth, UserInstances, Warteliste | 11/13 (2 schon über Adapter grün) |
| `test_adapters.py` | BlobFile, CLI-Session, FileHandler, FileWidget, o2, WhatsApp, scoped_storage | rot außer `FileHandler…migrated` (Altcode las dieselben Dateien); CliSession nur über ImportError rot (schwache Gegenprobe) |

## 7. Verifizierung

| # | Ergebnis |
|---|---|
| V1 | `tb --test data manifest`: 186 + 147 grün; neue Tests vorher rot (Tabelle 6) |
| V2 | voller `tb --test` gegen Baseline-Vereinigung: **neu rot 0** (171 failed/13 errors, alle schon in der Baseline; bekannte Flackerer) |
| V3 | 8 eingebaute Fehler (Router, db_helpers, BlobFile-Key, Session-Key, Warteliste, FileHandler-Löschen, scoped_storage-Präfix, tray_api-Namensraum) → je ein Test rot. Die Präfix-Lücke hat der erste Lauf gezeigt; Test ergänzt (`a3ef771`) |
| V4 | `MinIOManager`, `DatabaseModes`: 0. `minio_helper`: nur LiveSync (bleibt). `MobileDB`: Kommentare/Docstrings. `MiniDictDB`: Migration, Tests, Schema-Default `database.local.path`. `DB_MODE_KEY`/`IS_OFFLINE_DB`: nur Tests (Fehlen-Prüfung) und Converter-Kommentar. `database.mode`: nur Schema/Loader/YAML-Presets (blockiert, s. u.) und Tests. `TBEF.DB` im Code: nur `Kurse/store.py`, `WidgetsProvider/StorageUtil.py` (Nutzerdaten-Mods) und der Adapter-Docstring |
| V5 | Altsystem mit `<base>`-Code (Worktree): Login-Nutzer, Container, Tray-Mount, FileHandler-Config, BlobFile → `migrate --manifest`, `migrate` (4 + 19 + 1 Werte) → mit HEAD lesbar: Nutzer über `user_store` und `tb user list`, Container, Mount, Config, Blob. Zweiter `migrate`: „already migrated“ |
| V6 | frisches `TB_HOME`, `tb -init local`, Nutzer, Neustart: Nutzer sichtbar; keine `MiniDictDB.json`, kein `blobs.db`, keine andere `.db` |
| V7 | `grep -a` auf `tb_data.db*` aus V5: Werte 0 Treffer; lesbar nur der Key-Name `AUTH_USER_EMAIL::<E-Mail>` (§18.2, Fund F1) |
| V8 | `git diff --shortstat <base>`: 86 Dateien, +2133 / −11610. tb_data nur `router.py` neu, `migrate.py` −15 Z. (Import), `UPGRADE.md`. Adapter zusammen 418 Zeilen |

Nicht geprüft: `cargo test` für `src-tauri/installer.rs` (GTK fehlt in der Umgebung; Änderung: ein Listeneintrag, eine Testzeile).

## 8. Blockiert

**N2/N5 vollständig aus dem Schema (§18 V6).** Alle Leser sind entfernt. Das Entfernen von `DatabaseMode`, `database.mode/.local/.redis/.minio`, den `database.mode`-Presets der Umgebungen, `loader.py:340` und den YAML-Presets bricht den eingefrorenen Test `tb_manifest/tests/test_schema.py::test_environment_overrides` (prüft `eff.database.mode == "CB"`). Laut Vorgabe: stoppen und fragen. Am Schema hängen zusätzlich der Datenbank-Schritt im `config_wizard` und seine Tests (`test_config_wizard.py`) sowie `test_manifest_schema/loader`.

## 9. Funde (nicht behoben, außerhalb des Auftrags)

| # | Fund |
|---|---|
| F1 | E-Mail steht als Key-Name `AUTH_USER_EMAIL::…` lesbar in der DB (personenbezogen) – Vorschlag: Index-Key hashen |
| F2 | Import von `CloudM.UserDataAPI` ohne `TB_HOME` ruft `get_app` und legt `toolboxv2/.data` und `toolboxv2/logs` im Paket an. Ein Volllauf (s5) hinterließ so einmal Dateien; nicht wiederholbar (Wettlauf mit Tests, die `TB_HOME` kurz entfernen?) |
| F3 | Leerordner `MagicMock/…` im Repo-Wurzel aus Tests mit MagicMock-App (schon vor P9, untracked) |
| F4 | `tb-registry` braucht nach Wegfall des Compose-Profils ein externes MinIO (`REGISTRY_MINIO_ENDPOINT`) |
| F5 | `mcp_server/managers.py`: `BlobFile(str(absoluter Pfad))` → ungültiger Namensraum, fällt auf Datei zurück |
| F6 | `doc_server.py` importiert `LOGCONTEXTMODEL` aus `blobs` (gab es nie) |
| F7 | `toolbox_integration.get_toolbox_app(load_mods=)` → `server_helper` kennt `load_mods` nicht |
| F8 | `event_manager` P2P-Topologie über `BlobFile` scheitert in Tests mit `FakeApp` ohne `id` (Warnung, wie in der Baseline) |
| F9 | Schon vorher kaputt und durch die Umstellung behoben: `PasswordManager` (BlobDB), `FileWidget`-Upload (`BlobFile` ohne blob_id), WhatsApp `DocumentSystem` (fehlende Methoden), `AuthHelpers.get_user_by_name` Legacy-Pfad, LC-Fehler F11 im Adapter |
| F10 | `DB/ui.py`-JS war schon vorher syntaktisch kaputt |
| F11 | Bestehende `except Exception: pass` in `update_user_admin`/`api_session` (nicht von P9) |
| F12 | Doku veraltet: `docs/devdocs/db_cli_manager.md`, `docs/storage/ref_blobdb.md`, `docs/mods/DB/index.md`; UserDataAPI-Log „lokale SQLite“ |
| F13 | Redis-Profil und `REDIS_URL` in Compose ohne DB-Backend (Redis-Modus gelöscht); andere Nutzer nicht geprüft |

## 10. Offene Fragen

| # | Frage | Optionen | Empfehlung |
|---|---|---|---|
| Q1 | N2/N5 aus dem Schema | a) `test_environment_overrides` freigeben (Zeile auf ein anderes Feld der Umgebung ändern), dann Schema, Presets, Wizard-Schritt und Tests entfernen · b) Schema bis Phase 10 so lassen | **a**, kleine Folgeänderung |
| Q2 | Lokale UserDataAPI-Altdateien (`~/.tb_user_files/<uid>.db`, `<data_dir>/user_data/<uid>.db`) werden nicht mehr gelesen (§12: Import mit CloudM-Umstellung) | a) so lassen, im UPGRADE.md genannt · b) Import in `tb data migrate` ergänzen (tb_data-Änderung) | **a** |
| Q3 | Specs ergänzen (nicht geändert): `router.py` in §2, `legacy_value`, Namensräume `cli_sessions`, `filewidget`, `whatsapptb.docs`, `passwordmanager`, `scoped_storage.private`, `blob.o2_intel_reports` | in §14/§17 aufnehmen | ja |

## 11. Vorbereitung Phase 10 (Checkliste)

- [ ] Q1 entscheiden; danach N2/N5 entfernen
- [ ] Upgrade auf einer echten Instanz nach `UPGRADE.md`; `tb data status` vorher/nachher
- [ ] Login (Web, CLI `tb login`), Admin-Dashboard, Warteliste, Container-Start im Betrieb prüfen
- [ ] Nutzerdaten-Mods über den Adapter (Kurse, WidgetsProvider, Minu …) im Betrieb prüfen
- [ ] LiveSync mit externem MinIO; `tb-registry` mit `REGISTRY_MINIO_ENDPOINT`
- [ ] Tauri-Installer bauen (`cargo test`)
- [ ] Doku (F12) und `atomic_icli.json` neu erzeugen
- [ ] CloudM-Umbau: UserDataAPI auf tb_data, dann Mod `DB` löschen (E45), Q2
