# tb_data — Phase 2: Analyse und Aufbereitung

Stand: `da7ab8c` · 2026-12-21 · Grundlage: `P1_bestand.md`. Zweck: Fakten für Phase 3 (Entscheidungen).

## 1. Kernproblem in einem Satz

Für **eine** Aufgabe — Daten eines Mods/Users dauerhaft, sicher und teilbar ablegen — gibt es **5 APIs**, **3 SQLite-Speicher**, **5 MinIO-Clients**, **4 Verschlüsselungsarten** und **keinen** gemeinsamen Schlüssel- oder Sync-Begriff.

| Dimension | Varianten heute |
|---|---|
| API | `TBEF.DB.*` (Key/Value, `Result`) · `BlobFile`/`BlobStorage` (Datei/Blob) · `FileHandler` (Key/Value je Mod) · `ScopedBlobStorage` (Scope+Pfad) · `UserDataAPI` (HTTP, Scope+Pfad) |
| Lokaler Speicher | `MiniDictDB.json` (ganze Datei) · `MobileDB` (SQLite) · `SQLiteCache` in `blob_instance.py` · FileHandler-JSON-Dateien · `shelve` |
| Remote | MinIO über `blobs`, `blob_instance`, `scoped_storage`, `LiveSync/minio_helper`, `db/minio_helper` — je eigene Env-Defaults |
| Krypto | Fernet(Device-Key) · Fernet(sha256(Device-Key+uid)) · AES-GCM+zlib (LiveSync) · XOR-Rückfall („NOT SECURE“) · **keine** (DB CB/LR/RR) |
| Sync | `BlobStorage.sync` · `MobileDBSyncManager` · `BlobDB.sync_to/from_cloud` · `ScopedBlobStorage.sync_private` · `mc mirror` · LiveSync (WS + Index) · `data_api_sync` |

## 2. Verantwortungs-Matrix (wer macht was heute)

| Aufgabe | A Blob | B MobileDB | C MinIOMgr | E Scoped | F FileH. | G cryp | I DB-Mod | J UserDataAPI | K LiveSync |
|---|---|---|---|---|---|---|---|---|---|
| Key/Value-API | | | | | ● | | ● | ● | |
| Blob/Datei-API | ● | ● | | ● | | | | ● | |
| lokaler Speicher | ○ (B) | ● | | ○ (B) | ● | | ● | ○ | ● Index |
| MinIO-Speicher | ● | | | ● | ○ (E, kaputt) | | ● | ○ (E) | ● |
| MinIO betreiben | | | ● | | | | | | |
| Verschlüsselung ruhend | ● | | | ◐ nur private | ◐ | ● Primitive | ◐ nur LC | ○ | ● |
| Schlüssel-Verwaltung | ◐ | | | ◐ | | ● Device | | | ● Share/Account |
| Scopes/Rechte | | | | ● | ◐ Name→Scope | | | ● Mod-Permissions | ● Share-Token |
| Sync/Export | ● | ● | ● mirror | ◐ | | | ◐ | | ● |
| Konflikte | | ◐ Flag | | | | | | | ● Kopie + Trash |
| Watch/Events | ● | ● | | | | | | | ● |
| HTTP-API | | | | | | | ◐ UI | ● | ● WS |

● macht es · ◐ teilweise · ○ delegiert

**Lesart:** Kein Baustein ist „falsch“, aber jede Zeile mit ≥ 2 ● ist eine Dopplung. tb_data muss die Zeilen *lokaler Speicher, MinIO-Speicher, Verschlüsselung, Schlüssel, Sync/Export, Konflikte* übernehmen. *HTTP-API* und *Transport* bleiben draußen (Auftrag: Transport ist nicht tb_data).

## 3. Befunde (✔ = durch Ausführen geprüft, ◆ = im Code gelesen, Zeile angegeben)

### Sicherheit

| # | Befund | Beleg |
|---|---|---|
| F1 | **CB-Modus speichert im Klartext.** `BlobDB.set` → `json.dumps` → `put_object`, ohne Krypto; betrifft `AUTH_USER::` inkl. OAuth-Access/Refresh-Tokens. `docs/storage/index.md` nennt CB „Encrypted“. LR/RR ebenfalls Klartext | ◆ `mods/DB/blob_instance.py:829,587`, `CloudM/auth/user_store.py:15` |
| F2 | **Device-Key fast ungeschützt:** `device.enc` ist mit sha256(`TB_R_KEY`) verschlüsselt, Default `"randomstring"` | ✔ `utils/security/cryp.py:52` |
| F3 | **Device-Key wird bei falschem `TB_R_KEY` still neu erzeugt** (nur Warnung) → alle mit dem alten Key verschlüsselten Daten (LC-DB, `.config`, Sessions) sind danach unlesbar | ◆ `cryp.py:57-63` |
| F4 | **Account-Key liegt beim Server:** `user_pass_sync` erzeugt und speichert der Server (`Code.generate_symmetric_key`) im User-Record → „E2E“-Account-Sync ist gegenüber dem Server nicht privat; im CB-Modus liegt er dazu im Klartext (F1) | ◆ `CloudM/auth/api_session.py:185-194`, `LiveSync/data_api_sync.py:330` |
| F5 | `BlobFile` speichert intern **pickle** und lädt Daten aus MinIO mit `pickle.loads` → Codeausführung, wenn jemand anderes in den Bucket schreiben kann | ◆ `blobs.py:1308,1345,1375,1430` |
| F6 | `MiniDictDB` lädt mit **`eval()`** auf entschlüsselten Inhalt | ◆ `mods/DB/local_instance.py:27` |
| F7 | XOR-„Verschlüsselung“ als Rückfall, wenn Import scheitert | ◆ `blobs.py:220`, `scoped_storage.py:57` |

### Datenverlust / Korrektheit

| # | Befund | Beleg |
|---|---|---|
| F8 | **LC-DB (Default!) schreibt nur bei `exit()`.** Absturz = alle Änderungen seit Start weg; mehrere Prozesse (Worker) = letzter gewinnt | ◆ `local_instance.py:60,105` |
| F9 | **FileHandler `.data` im CB-Modus geht verloren:** `UserDataAPIBackend` importiert `from scoped_storage import …` (falscher Modulname) → Storage `None` → `save` gibt `False`, `save_file_handler` ignoriert das | ✔ `file_handler.py:399`, `:774` |
| F10 | `DB.delete` im CB-Modus immer Fehler „Database is not configured“ (Modusliste ohne `CLUSTER_BLOB`) | ◆ `mods/DB/tb_adapter.py:177` |
| F11 | `MiniDictDB.set` lehnt falsy Werte ab (`0`, `""`, `{}`); `delete(matching=True)` prüft verkehrt herum und poppt den falschen Key | ◆ `local_instance.py:61,93-96` |
| F12 | Private Daten sind an **ein Gerät** gebunden (Key aus Device-Key) → Sync privater Daten auf ein zweites Gerät liefert unlesbare Bytes | ◆ `scoped_storage.py:258`, `blobs.py:189` |
| F13 | Default-`user_id` = md5(MAC) → Namensraum wechselt mit der Netzwerkkarte | ◆ `blobs.py:602` |
| F14 | `FileWidget` nutzt `root_blob_storage.servers` — Attribut existiert nicht → `AttributeError` | ✔ `mods/FileWidget.py:214` |
| F15 | `FileCache` legt Ordner an, öffnet `shelve` aber relativ zum **cwd** (`cache.db`) — alle Mods teilen eine Datei im Startordner | ◆ `utils/system/cache.py:7-16` |
| F16 | Bucket `tb-servers` doppelt belegt: DB-CB (`<server>/<key>.json`) **und** Scope `SERVER_SCOPE` | ◆ `blob_instance.py:77`, `scoped_storage.py:215` |
| F17 | Alt-Test rot: `test_clear_session_token_deletes_blob_and_clears_attributes` | ✔ P1 §5 |

### Struktur / TB-Weg-Regeln

| # | Befund | Regel |
|---|---|---|
| F18 | Pfade außerhalb `tb_manifest`: `~/.tb_server_cache`, `~/.tb_user_files`, `~/.toolboxv2/mobile_data.db`; Envs `DEVICE_KEY_DIR`, `TB_USER_FILES_DB` | 7 |
| F19 | Modus kommt aus Env `DB_MODE_KEY`, nicht aus `manifest.database.mode`; MinIO-Defaults widersprechen sich (`minioadmin` vs. `admin`/leer; `CLOUD_*` vs. `MINIO_CLOUD_*`) | 2, 7 |
| F20 | Stille Fehler: `except Exception: return None/False/pass` in FileHandler-Backends, `FileCache`, `BlobFile.__init__` (bare `except`), `run_sync_in_background` | 6 |
| F21 | `blobs.py` importiert `MinIOManager` u. a. ungenutzt; App-Start baut 2 `BlobStorage` mit MinIO-Probe | 8 |
| F22 | Logs über `print()` und eigene Logger (`logging.getLogger("blobs"/"scoped_storage")`) statt tb_logger | Auftrag |

## 4. Wiederverwendung — was trägt, was fällt

| Bestand | Bewertung | Für tb_data |
|---|---|---|
| `cryp.encrypt_with_key/decrypt_with_key` (AES-256-GCM, Nonce vorn) | gut, klein, getestet über LiveSync | **Kern-Primitive** |
| `LiveSync/crypto.py` (zlib → AES-GCM, Wire-Format dokumentiert, 136 Tests im Paket) | gut | Format-Vorlage für ruhende Daten + Export |
| `LiveSync/conflict.py` (Kopie `<name>.conflict.<device>.<ts>`, `.sync-trash`, nie mergen) | gut, typneutral | Konfliktregel für Import |
| `LiveSync/index.py` (aiosqlite, Checksum/mtime/Status, Dump als gz) | gut | Vorlage Änderungs-Index / Export-Manifest |
| `LiveSync/share_store.py` (Datei, 0600, AES-GCM mit Device-Key) | gut | Muster „Schlüsselring“ |
| `MobileDB` (SQLite WAL, thread-local, Dirty/Sync-Status, Größenlimit) | brauchbar, aber 1 000 Zeilen, Watch-Poller, Singleton-Metaklasse | Schema-Ideen für lokalen Store; Code eher nicht 1:1 |
| `MinIOManager` (Binary installieren, Instanz starten) | brauchbar | MinIO lokal aufsetzen (wie O2 in tb_logger) |
| `ScopePolicyEngine.build_path` / Scope-Begriffe | Begriffe gut, Rechteprüfung gehört zur API-Schicht | Namensräume (`user/mod/server/public`) |
| `get_or_create_device_key` | Idee richtig, Ausführung F2/F3 | ersetzen (gleicher Ort `.info/`) |
| `BlobStorage`/`BlobFile` (pickle, Modi, 2 Clients) | zu breit, F5/F12/F13 | API als Kompat-Adapter erhalten, Innenleben weg |
| `MiniDictDB`, `MiniRedis`, `BlobDB`, `SQLiteCache` | F1/F6/F8/F10/F11 | ersetzen durch tb_data, `TBEF.DB.*` als Adapter |
| `FileHandlerV2` | API breit genutzt (App + 6 Mods) | API erhalten, Backend = tb_data |
| `UserDataAPI` | HTTP + Rechte, nicht Speicher | bleibt CloudM, Speicher darunter = tb_data |
| `FileCache`/`MemoryCache` | Cache, nicht permanent | **nicht** tb_data (Vorschlag), F15 melden |
| Redis-Modi LR/RR | Klartext, kaum genutzt? (Nutzung in Phase 3 klären) | Kandidat zum Streichen |

## 5. Was der Auftrag verlangt vs. Bestand

| Anforderung (Owner) | Bestand | Lücke |
|---|---|---|
| Am Ende nur noch `tb_data`, Backend MinIO **oder** lokale DB | 5 APIs, 3 lokale Speicher | Kern + Adapter für 4 Alt-APIs |
| Immer verschlüsselt mit Default-Device-Key | nur LC, `.config`, private | F1, F7, F2/F3 |
| Später Account-Key oben drauf (CloudM-Data-API für Mod- und User-Daten) | `user_pass_sync` vom Server (F4), Share-Keys | Schlüsselhierarchie festlegen (Hülle/Envelope) |
| Daten einfach mit anderen Geräten teilen, voll oder teilweise | LiveSync (Ordner), BlobStorage.sync, mc mirror | ein Export/Import-Format: Stream oder komprimiertes Zip |
| Transport nicht tb_data | LiveSync mischt WS + MinIO + Index | Schnitt: tb_data liefert/nimmt Paket, tb_com/LiveSync transportiert |
| Konfiguration + Verhalten im Manifest | Env `DB_MODE_KEY`, `MINIO_*`, `IS_OFFLINE_DB` | Manifest-Block `data:` (oder `database:` umbauen) |
| Logs über tb_logger | `print`, eigene Logger | Audit für Schreib-/Sync-Aktionen |
| Rohfassung `README.MD`: Challenge/Token-API, ein Master-Writer + Queue, mehrere Reader | keiner davon | in Phase 3 entscheiden, ob API so bleibt |
| Möglichst viel Bestand wiederverwenden | s. §4 | Primitive + LiveSync-Muster tragen, Fassaden bleiben |

## 6. Skizze Zielbild (Diskussionsgrundlage, nicht entschieden)

```
 Alt-APIs (bleiben als dünne Adapter)        TBEF.DB.*   BlobFile   FileHandler(.data)   ScopedBlobStorage
                                                   \         |           |                  /
 tb_data  API      open(namespace) → get/set/delete/list/exists (+ bytes/json)    export(sel) / import(pkg)
          Krypto   jede Zeile: AES-256-GCM(DEK) · DEK gehüllt mit Device-Key  [+ später Account-Key]
          Store    local: SQLite (eine Datei je Instanz, ein Writer)  |  minio: Bucket/Prefix
          Config   tb_manifest Block `data:` · Logs/Audit tb_logger · Pfade tb_manifest.paths
 Transport (nicht tb_data)                   LiveSync · tb_com · UserDataAPI(HTTP) · Datei/USB
```

Rechte (Scopes, Mod-Permissions) bleiben über tb_data, in CloudM/UserDataAPI. tb_data kennt nur Namensräume und Schlüssel.

## 7. Risiken für Umstellung (Phase 9)

| Risiko | Wo | Folge, wenn ignoriert |
|---|---|---|
| Bestandsdaten in 5 Formaten | `MiniDictDB.json`, `blobs.db`, FileHandler-JSON, MinIO-Buckets, `~/.tb_*` | Nutzer sehen leere Daten |
| Device-Key-Wechsel (F3) während Migration | `.info/device.enc` | unlesbare Altdaten |
| 87 `TBEF.DB`-Aufrufe erwarten `Result` + Eigenheiten (`get` liefert Liste, `"all"`, `"all-k"`, Wildcards `*`) | 24 Dateien | Auth/Admin bricht |
| `BlobFile`-Pfadformat `blob_id/ordner/datei` | 21 Dateien | Sessions, CLI-Zustand weg |
| Mehrere Prozesse schreiben (Worker, Tray, CLI) | LC, SQLite | Lock-Fehler oder Lost-Update |
