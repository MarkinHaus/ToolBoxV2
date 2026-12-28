# tb_data — Specs (Phase 4, freigegeben 2026-12-21)

Grundlage: `P1_bestand.md`, `P2_analyse.md`, `P3_entscheidungen.md` (E1–E40, Owner 2026-12-21). Diese Datei ist die **Source of Truth**. Die Test-Phase schreibt genau gegen diese Punkte Tests. §15 vom Owner am 2026-12-21 entschieden (E41–E44).

## 1. Auftrag in einem Satz

Daten der Instanz **immer verschlüsselt** in **einer SQLite-Datei** (+ verschlüsselte Dateien für Großes) ablegen, gleichzeitige Schreiber ohne Verlust einreihen, Änderungen melden und Daten als **tar-Strom** packen/entpacken. Kein MinIO, kein Transport, keine Rechte (E1, E2, E12).

| Gehört zu tb_data | Gehört **nicht** zu tb_data |
|---|---|
| Speicher, Verschlüsselung, Device-Key, Daten-Keys (DEK), Hülle für einen zweiten Schlüssel | Account-Key erzeugen/speichern (CloudM, E19) |
| `update` atomar, mehrere Prozesse (E9) | Schreiben über Rechnergrenzen (über UserDataAPI / tb_com, E11) |
| Benachrichtigung (E10), Export/Import, Konflikte, Tombstones | Transport, HTTP, Rechte/Scopes (UserDataAPI, E2), Caches (E5) |
| CLI `tb data …`, Migration per Befehl (E36) | LiveSync (bleibt, E30) |

## 2. Paket (E4)

`toolboxv2/tb_data/`, `pyproject.toml` Name `tb-data`, Version 0.1.29, uv-Workspace-Member, im toolboxv2-Wheel, Import `toolboxv2.tb_data`. Abhängigkeiten: stdlib, `cryptography`, `toolboxv2.tb_manifest`, `toolboxv2.tb_logger`. `minio` nur lazy in `migrate.py` für `--from-minio` (§12).

| Datei | Inhalt |
|---|---|
| `__init__.py` | Public API §3, lädt lazy |
| `settings.py` | Manifest-Block §11 → `DataSettings` |
| `keys.py` | Device-Key-Datei, DEK erzeugen/verpacken, `rekey` (§6) |
| `crypto.py` | Wert- und Stückformat §5 |
| `store.py` | SQLite, Schema §4, `Store`, `Namespace`, Transaktionen |
| `blobs.py` | große Werte als Datei (§5.2) |
| `notify.py` | `watch`, Poller (§8) |
| `package.py` | Export/Import tar-Strom (§9), Konflikte, Tombstones |
| `migrate.py` | `tb data migrate` (§12) |
| `cli.py` | `tb data …` (§13) |
| `errors.py` | Fehlertypen §10 |
| `README.MD`, `specs.md`, `tests/` | |

**Legacy-Regel (E34):** `BlobFile`, `BlobStorage`, `FileHandler`, `TBEF.DB` dürfen in `tb_*`-Paketen und neuem Code **nicht** benutzt werden. Neuer Code nutzt `tb_data` direkt. Phase 6 prüft das per Test (Import-Scan über `toolboxv2/tb_*`).

## 3. Public API

```python
from toolboxv2 import tb_data
store = tb_data.open_store(app_id)        # app.id; Datei data_root()/<app_id>/tb_data.db
ns = store.namespace("cloudm.auth")       # Namensraum = eigener DEK (E16)
```

| Aufruf | Verhalten |
|---|---|
| `open_store(app_id) -> Store` | idempotent je Prozess und Pfad. Legt `data_root()/<app_id>/` und `blobs/` an, wenn sie fehlen (E21). Öffnet den Device-Key (§6) — scheitert laut (`DeviceKeyError`) |
| `Store.namespace(name) -> Namespace` | `name` = `[a-z0-9_.-]+`. Erster Zugriff erzeugt den DEK |
| `ns.get(key) -> bytes \| None` | `None` = nicht da oder Tombstone |
| `ns.set(key, value: bytes)` | > `inline_max` → Datei (§5.2), sonst Zeile. Eine Schreib-Transaktion |
| `ns.update(key, fn) -> bytes \| None` | `fn(alt: bytes\|None) -> bytes\|None` läuft **in** `BEGIN IMMEDIATE`; `None` = löschen. Einziger Weg für Lesen-Ändern-Schreiben (E9). `fn` darf nicht schreiben |
| `ns.delete(key) -> bool` | schreibt Tombstone (E27); `False` = war nicht da |
| `ns.exists(key) -> bool`, `ns.list(prefix="") -> list[str]` | ohne Tombstones, sortiert |
| `ns.get_json / set_json / update_json` | UTF-8-JSON über die Bytes-Aufrufe (E22). Kein pickle, kein eval |
| `ns.open_reader(key)` / `ns.open_writer(key, size=None)` | Datei-artig, in Stücken (E24), für GB-Werte ohne alles im RAM |
| `ns.watch(prefix, cb) -> Watch` | §8. `Watch.close()` |
| `store.export(out, *, namespaces=None, key_prefix="", since=None) -> ExportInfo` | §9. `ExportInfo.package_key` (Text), `.until_seq`, `.count` |
| `store.import_(inp, package_key) -> ImportReport` | §9 |
| `store.peer_since(device_id) -> int` | letzter importierter Stand dieses Geräts (E29) |
| `store.conflicts() -> list`, `store.drop_conflicts(ns=None)` | E26 |
| `store.status() -> dict` | Pfad, Größe, Seq, Namensräume, Geräte-ID, Key verpackt ja/nein, Tombstones, Konflikte |
| `ns.wrap_extra(name, key: bytes)` / `ns.unwrap_extra(name, key)` | Hülle E19: DEK zusätzlich mit fremdem Schlüssel verpacken (für CloudM). tb_data speichert nur die Hülle |
| `store.close()` | per `atexit`; nach `os.fork` neue Verbindungen (`os.register_at_fork`) |

Keys sind beliebige Text-Keys (≤ 1024 Byte UTF-8). **Gruppen/Untergruppen** = Präfix (`"USER::u1::"`). Thread-sicher: eine SQLite-Verbindung je Thread.

## 4. SQLite (E9, E21)

`PRAGMA journal_mode=WAL`, `busy_timeout = database.busy_timeout_s`. Schreiben nur in `BEGIN IMMEDIATE … COMMIT`. Kein eigener Lock, keine Queue.

| Tabelle | Spalten |
|---|---|
| `meta` | `k` PK, `v` — `schema=1`, `device_id` (zufällig, nie MAC, F13), `seq`, `tombstone_horizon_seq` |
| `deks` | `ns`, `key_id` (8 Byte, PK zusammen), `wrapped_dev` (DEK mit Device-Key), `extra` (JSON: Name → Hülle, E19), `created` |
| `kv` | `ns`, `key` (PK zusammen), `val` BLOB/NULL, `blob` (Dateiname/NULL), `size`, `ts` (ms, E31), `dev`, `prev_ts`, `prev_dev`, `deleted` 0/1, `seq` (eindeutig, steigt) |
| `peers` | `device_id` PK, `last_seq` (E29) |
| `conflicts` | `ns`, `key`, `copy_key`, `ts`, `dev` |

Jede Änderung (auch Tombstone, Import) bekommt `seq = meta.seq + 1` in derselben Transaktion. `prev_*` = `(ts, dev)` der ersetzten Version (für §9.3).

## 5. Format (E15, E16, E22–E24)

### 5.1 Wert in SQLite (≤ `inline_max`, Default 1 MiB)

`0x01 | flags (1 B) | key_id (8 B) | nonce (12 B) | AES-256-GCM(DEK, data)` · `flags` Bit 0 = zlib (nur wenn kleiner). AAD = `b"tbd1\0" + ns + b"\0" + key + b"\0" + key_id + flags`. Umkopieren eines Wertes auf einen anderen Key → `IntegrityError` beim Lesen.

### 5.2 Große Werte (> `inline_max`)

Datei `blobs/<uuid4>` (Name zufällig, verrät keinen Key). Kopf `0x02 | flags | key_id | chunk_size (4 B)`, dann Stücke `len (4 B) | nonce | GCM(DEK, stück)`. AAD je Stück = AAD §5.1 + `index (8 B) + last (1 B)` → Vertauschen, Weglassen, Abschneiden → `IntegrityError`. Stückgröße `chunk_kb`, Default 4 MiB (E24). Schreiben: Datei `.tmp` → `fsync` → `rename`, danach Zeile in der Transaktion; die alte Datei wird nach `COMMIT` gelöscht. Verwaiste Dateien räumt `tb data status --fix` auf.

## 6. Schlüssel (E16–E20)

| Punkt | Festlegung |
|---|---|
| Device-Key | 32 Byte zufällig, Datei `info_dir()/tb_data.key`, Rechte 0600 (Windows: nur Besitzer), ein Key je `TB_HOME` |
| Dateiformat | JSON `{"v":1,"wrapped":false,"key":b64}` oder mit `TB_DATA_KEY`: `{"v":1,"wrapped":true,"kdf":"scrypt","n":2**15,"r":8,"p":1,"salt":b64,"nonce":b64,"ct":b64}` |
| fehlt die Datei | wird **nur** erzeugt, wenn `tb_data.db` noch nicht existiert. Sonst `DeviceKeyError` („Device-Key fehlt, Daten vorhanden — Sicherung von `tb_data.key` zurückspielen“) |
| öffnen scheitert | `DeviceKeyError` mit Fix-Befehl, z. B. `tb data rekey --old-key-env OLD_TB_DATA_KEY` (E20). **Nie** neu erzeugen |
| `TB_DATA_KEY` geändert/neu/entfernt | wirkt erst nach `tb data rekey` (packt nur die Key-Datei neu, nicht die Daten) |
| DEK | 32 Byte je Namensraum, `key_id` zufällig. Mehrere `key_id` je Namensraum möglich (nach Import fremder Daten) |
| alter `.info/device.enc` | wird nicht angefasst (E18). Nur `migrate.py` liest ihn (mit `TB_R_KEY`) |

## 7. Gleichzeitiges Schreiben (E9, E11)

Abnahme: 3 Prozesse × 300 × `update_json("n", +1)` auf derselben Datei = **900**. Gegenprobe: dasselbe mit `get_json` + `set_json` → < 900 (zeigt, dass der Test den Fehler sieht). Über Rechnergrenzen gilt E11 (Test in Phase 9/10 über UserDataAPI).

## 8. Benachrichtigung (E10)

`ns.watch(prefix, cb)`; `cb(Change)` mit `ns, key, op ("set"\|"delete"), seq, origin ("local"\|"process"\|"import")`.

| Quelle | Weg |
|---|---|
| eigener Prozess | direkt nach `COMMIT`, im schreibenden Thread. Fehler im Callback → tb_logger, Schreiben bleibt gültig |
| anderer Prozess | Poll-Thread `tb-data-notify` (startet mit dem ersten `watch`): alle `notify_poll_ms` (Default 250) `PRAGMA data_version`; geändert → `SELECT … WHERE seq > last` → Callbacks. Eigene Seqs werden übersprungen |
| Import | wie eigener Prozess, `origin="import"` |

## 9. Export / Import (E25–E29, E31)

### 9.1 tar-Strom (`tarfile` `w|` / `r|`)

| Eintrag (Reihenfolge) | Inhalt |
|---|---|
| `manifest.json` | `v`, `device_id`, `created`, `since`, `until_seq`, Auswahl, je `(ns, key_id)`: DEK verpackt mit Paket-Key (AAD = ns + key_id) |
| `r/<seq>.json` | eine Zeile `kv` ohne `blob`; `val` = gespeicherter Chiffretext (Base64). Keine Neuverschlüsselung |
| `b/<seq>` | Datei §5.2 unverändert (Stück-Strom) |

Paket-Key: 32 Byte zufällig je Export, als Text `tbd1-<base64url>` (E28). Er steht **nie** im Paket. Falscher Key → `PackageError` vor dem ersten Schreiben.

### 9.2 Auswahl (E29)

Ohne Angaben = alles. `since=n` = nur `seq > n`, inkl. Tombstones. `since < tombstone_horizon_seq` → `SinceTooOld` (voller Export nötig, E27). Nach Import: `peers[device_id] = until_seq`.

### 9.3 Regeln beim Import (je Zeile, eine Transaktion je Zeile)

| Lokal | Eingehend | Ergebnis |
|---|---|---|
| fehlt | beliebig | übernehmen |
| `(ts, dev)` gleich | – | nichts |
| = `prev` des Eingehenden | neuer | übernehmen (Vorspulen, kein Konflikt) |
| sonst verschieden | | Sieger = größeres `(ts, dev)` (E31). Verlierer → `<key>.conflict.<dev>.<ts>` im selben Namensraum, Zeile in `conflicts`, Change, Audit (E26) |

Tombstones zählen als Version. Aufräumen nach `tombstone_days` (Default 30) beim Start und täglich; setzt `tombstone_horizon_seq`.

## 10. Fehlertypen

`DataError` → `DeviceKeyError`, `IntegrityError`, `PackageError`, `SinceTooOld`, `StoreBusy` (busy_timeout überschritten). Jede Meldung nennt Ursache und Behebung. Kein `except Exception: pass` (Regel 6).

## 11. Manifest-Block `database:` (E32, E39, E40)

```yaml
database:
  inline_max_kb: 1024     # E23
  chunk_kb: 4096          # E24
  tombstone_days: 30      # E27
  notify_poll_ms: 250     # E10
  busy_timeout_s: 30      # E9
```

Entfallen: `database.mode`, `.local`, `.redis`, `.minio`, `observability.sync`, Presets `database.mode`, Converter-Ausgabe `DB_MODE_KEY`/`MINIO_*`. Gelesen werden **keine** Envs (`DB_MODE_KEY`, `IS_OFFLINE_DB`, `MINIO_*`, `DEVICE_KEY_DIR`, `TB_USER_FILES_DB`). Alte Keys → `external_key_mode` (strict: Fehler, open: Warnung) mit Behebung (§15 Q2). Nachtrag in `tb_manifest/specs.md` §12.

## 12. Migration `tb data migrate` (E36, E38)

Nur per Befehl, `--dry-run` zeigt nur. Altdateien bleiben liegen. Marker `meta.migrated_<quelle>`. Ohne Marker und mit gefundenen Altdaten meldet der Start **einmal** (stderr + tb_logger) den Befehl.

| Quelle | Lesen | Ziel |
|---|---|---|
| `.data/<app>/MiniDictDB.json` (LC) | alter Device-Key + `TB_R_KEY`, `ast.literal_eval` (kein eval) | Namensräume nach §14, Rest `legacy.db` |
| `.config/<mod>/`, `.data/<mod>/` (FileHandler-JSON) | ggf. alter Device-Key | `fh.<mod>` |
| `data_root()/blob_cache/blobs.db` (BlobStorage/BlobFile) | alter Key; pickle nur mit Unpickler, der **jede** Klasse ablehnt | `blob.<blob_id>` |
| `~/.tb_server_cache/*/offline.db` (CB offline, Klartext) | direkt | wie MiniDictDB |
| MinIO-Bucket `tb-servers` (CB, Klartext) | `--from-minio` mit alten `MINIO_*` | wie MiniDictDB |
| `~/.tb_user_files/<uid>.db`, `data_dir/user_data/<uid>.db` | alter Key | gehören UserDataAPI → mit CloudM-Umstellung |

Eine Quelle nicht lesbar → laute Meldung mit Behebung, die anderen laufen weiter.

## 13. CLI `tb data`

`status [--fix]` · `rekey [--old-key-env VAR]` · `migrate [--dry-run] [--from-minio] [--manifest]` · `conflicts [list|drop] [--ns]` · `export <datei|-> [--ns …] [--prefix] [--since]` (gibt Paket-Key aus) · `import <datei|-> --key …`.

## 14. Umstellung (Phase 9, E7, E34, E35)

| Bestand | Ziel |
|---|---|
| `TBEF.DB`, interne Daten: `CloudM/auth/*` (`AUTH_*`, `CLERK_USER::`, `USER::`, `invitation::`, `AUTH_CHALLENGE/BLACKLIST/MAGIC_LINK/DEVICE_INVITE::`), `AdminDashboard`, `DashboardAPI` (`Session::`, `email_waiting_list`), `email_services`, `UserInstances` (`CLI::Session::`, `User::Instance::`, `user_instances::`), `ContainerManager` (`CONTAINER*`), `tray_api` (`LIVE_UI::`), `CodeVerification`, `clis/user_manager`, `clis/db_cli_manager` | **tb_data direkt**, Namensraum je Mod (`cloudm.auth`, `containermanager`, …) |
| `TBEF.DB` / `get_mod("DB")`, Nutzerdaten: `WidgetsProvider` (Boards), `Kurse`, `Minu` (`SharedSection::`), `UltimateTTT`, `TruthSeeker`, `CounterTracker`, `Canvas`, `CloudM/extras` | **UserDataAPI** (Umbau mit CloudM) |
| `BlobFile`, `FileHandler` | dünne Adapter auf tb_data (E34). `read_pickle`/`write_pickle` entfallen (kein Aufrufer außerhalb `blobs.py`) |
| `BlobStorage` (`root_blob_storage`, `PasswordManager`, `FileWidget`, `LogInSystem`, `session.py`, `WhatsAppTb`, `DB/ui`, `o2_intel`) | tb_data direkt |
| Mod `DB`, `mobile_db.py`, `scoped_storage.py` (nach CloudM), `minio_manager.py`, `minio_helper.py` (utils), MinIO-Teil `db_cli_manager`, Compose-Profil `minio`, Installer-/Tauri-MinIO, CI | löschen |
| `auth/minio_policy.py`, LiveSync, Abhängigkeit `minio` | bleiben (E30) |

## 15. Entschieden vor der Freigabe (Owner, 2026-12-21: Vorschläge angenommen)

| # | Entscheidung |
|---|---|
| E41 (Q1) | tb_data liefert **nur** die Handle-API (§3). Challenge/Token baut CloudM über `wrap_extra`/`unwrap_extra`. Präzisiert E8 |
| E42 (Q2) | Altes Manifest mit `database.mode` u. a.: die Meldung (strict: Fehler, open: Warnung) nennt `tb data migrate --manifest`. Der Befehl entfernt die alten Keys aus `database:` und `observability.sync`, legt vorher `tb-manifest.yaml.bak` an und läuft **ohne** gültiges Manifest (liest rohes YAML) |
| E43 (Q3) | Zuordnung §14 bestätigt |
| E44 (Q4) | Ein Device-Key je `TB_HOME` (`info_dir()/tb_data.key`), alle App-IDs teilen ihn |

## 16. Tests (Test-Phase, `tb_data/tests/`, unittest, über `tb --test data`)

| Datei | prüft |
|---|---|
| `test_store.py` | API §3, Pfad E21, Tombstones, Keys/Präfixe, Threads |
| `test_concurrency.py` | §7 900 mit echten Prozessen + Gegenprobe; `StoreBusy` |
| `test_crypto.py` | §5: kein Klartext auf Platte (Datei-Scan), Vertauschen/Manipulieren/Abschneiden → `IntegrityError` |
| `test_blobs.py` | > `inline_max` → Datei, Stücke, Streaming ohne alles im RAM, Aufräumen |
| `test_keys.py` | §6 alle Zeilen, Rechte 0600, `rekey`, Fehlermeldung nennt Befehl |
| `test_notify.py` | lokal sofort, anderer Prozess über Poller, Import-Origin |
| `test_package.py` | Rundreise voll/Auswahl/since, falscher Key, `SinceTooOld`, Regeln §9.3 inkl. Vorspulen und Konfliktkopie |
| `test_migrate.py` | jede Quelle §12 mit **Fixtures, die in der Test-Phase mit dem alten Code erzeugt** und eingecheckt werden; bösartiges pickle wird abgelehnt; `--manifest` mit `.bak` (E42) |
| `test_settings.py` | Block §11, alte Keys strict/open, Meldung nennt `tb data migrate --manifest` (E42) |
| `test_isolation.py` | lädt nur `tb_data*`, `tb_manifest*`, `tb_logger*`, `cryptography`; kein `tb_*` importiert Legacy (§2) |

Doubles nur an Prozessgrenzen (Uhr). Eigener pytest-Prozess (Regel 11). Nach Freigabe eingefroren (§17, 2026-12-21).

## 17. Nachtrag Phase 5 (Test-Review mit Owner, freigegeben 2026-12-21)

Die Tests in `tb_data/tests/` sind eingefroren. Sie legen fest, was §3–§13 offen ließen. Quelle: `P5_bericht.md` §6, Review-Entscheidungen T1–T4.

### 17.1 Präzisierungen

| # | Präzisierung |
|---|---|
| P1 | MiniDictDB / CB: Key unverändert, Wert = UTF-8-JSON des alten Werts. Namensraum nach Präfix (erste passende Zeile, groß/klein beachtet), sonst `legacy.db`: |
| | `AUTH_`, `USER::`, `CLERK_USER::`, `invitation::` → `cloudm.auth` |
| | `User::Instance::`, `CLI::Session::`, `user_instances::` → `cloudm.userinstances` |
| | `Session::`, `email_waiting_list` → `cloudm.dashboard` |
| | `CONTAINER` → `containermanager` · `LIVE_UI::` → `tray_api` · `verification_` → `codeverification` |
| P2 | FileHandler: `.config/<Mod>/_main.json` → `fh.<mod klein>.config`, `.data/<Mod>/…` → `fh.<mod klein>.data`; Key aus `_main.json`, Wert JSON |
| P3 | BlobStorage: `blob.<blob_id klein>`, Key = Pfad im Blob (`|` → `/`), Wert = Datei-Bytes |
| P4 | Jeder CLI-Befehl nimmt `--app-id`; Default = `<data_root()/last-app-prefix.txt>-<platform.node()>` (wie die App) |
| P5 | Exit-Codes: 0 ok · 1 `DataError` (stderr) · 2 Bedienfehler; `migrate` 1, wenn eine Quelle scheiterte |
| P6 | `export -`: tar → stdout, Paket-Key → stderr; `export <datei>`: Key → stdout |
| P7 | Marker `migrated_minidictdb`, `_filehandler`, `_blobstorage`, `_cb_offline`, `_minio`; `--dry-run` legt keine DB an und nennt die Quelldateien |
| P8 | Poller meldet je Key die **letzte** Version seit `last` (Set + Delete im anderen Prozess → ein `delete`) |
| P9 | `close()` beendet den Poll-Thread; `open_store` nach `close()` = neues Objekt; ein Store bleibt an die Pfade beim Öffnen gebunden |
| P10 | Namensraum verletzt die Regel → `ValueError`; Key > 1024 B → `ValueError`; Wert nicht `bytes` → `TypeError` |
| P11 | `open_writer`: Wert erst nach `close()` sichtbar (eine Transaktion) |
| P12 | Verpacken mit `TB_DATA_KEY`: `AESGCM(scrypt(TB_DATA_KEY, salt, n, r, p, 32)).encrypt(nonce, device_key, None)`; `TB_DATA_KEY` aus `os.environ`, sonst `TB_HOME/.env` |
| P13 | Stückformat big-endian; `len` = GCM-Chiffrat inklusive Tag |
| P14 | `settings.load() -> DataSettings` (wie tb_logger) |
| P15 | `status()`-Keys: `path, size, seq, namespaces, device_id, key_wrapped, tombstones, conflicts`; `conflicts()` = Liste von Dicts `ns, key, copy_key, ts, dev`; die Konfliktkopie trägt `ts` des Verlierers |
| P16 | `StoreBusy`-Meldung nennt `busy_timeout_s`; `DeviceKeyError` nennt `tb_data.key` bzw. `TB_DATA_KEY` und `tb data rekey --old-key-env` |
| P17 | Audit-Aktionen `rekey`, `export`, `import`, `conflict`, nie mit Key-Material oder Werten |

### 17.2 Festlegungen aus dem Review

| # | Festlegung |
|---|---|
| T1 | Migration nach der vollen Präfix-Tabelle P1 (statt nur auth/container). Fixtures mit dem echten Altcode neu erzeugt |
| T2 | `.gitignore`-Ausnahme für `tb_data/tests/fixtures/**`, `pyproject.toml` schließt `toolboxv2.tb_data.tests*` aus dem Wheel aus (P5 F2, F4) |
| T3 | Ohne Test, bleibt Vertrag: `os.register_at_fork`, `close()` per `atexit`, „`fn` darf nicht schreiben“ (§3), Tombstone-Aufräumen **täglich** (getestet: beim Start), Windows-ACL, `fsync` |
| T4 | pytest-9-`subTest`-Fund (P5 F1) betrifft den Testeingang, nicht tb_data → eigener Punkt außerhalb dieser Reihe |
| T5 | Zusätzlich zu §16: `test_cli.py` (§13), `_helpers.py`, `fixtures/`. Phase 6 baut mit: tb_manifest-Nachtrag N1–N5 (6 Tests in `test_settings.py` hängen daran) und den frühen Eingang `tb data` in `toolboxv2/__main__.py` (wie `tb logs`, ohne App-Start) |

## 18. Nachtrag Phase 7/8 (Validierung mit Owner, freigegeben 2026-12-21)

Phasen ab hier: 6 Implementierung ✔ · 7 Validierung gemeinsam ✔ · 8 eigene Validierung ✔ · **9 Umstellung** · 10 Validierung im Betrieb. Wo `P5_bericht.md`/`P6_bericht.md` „Phase 8“ für Umstellung oder Löschen schreiben, ist Phase 9 gemeint.

### 18.1 Entscheidungen Phase 7 (P6-Vorschläge)

| # | Festlegung |
|---|---|
| V1 | §9.3: Verliert ein **Tombstone**, entsteht keine Kopie; Konfliktzeile und Audit bleiben. Ein Wert, der gegen einen neueren Tombstone verliert, wird als Kopie gesichert |
| V2 | P15: `status(fix=True)` liefert zusätzlich `removed: [Dateien]` |
| V3 | §9/§10: Manifest-Feld `check` (mit dem Paket-Key verpackt): falscher Key → `PackageError` vor jeder Schreibung |
| V4 | P4: Fehlt `last-app-prefix.txt` oder ist leer, ist der Präfix `main` (wie die App) |
| V5 | E38: Altdaten-Hinweis auf stderr einmal je Prozess und Store-Pfad, an tb_logger Stufe `info` |
| V6 | tb_manifest N2/N5 als Übergang: alte Felder bleiben ohne Wirkung im Schema, werden nie gespeichert; vollständiges Entfernen ist der letzte Schritt von Phase 9, wenn kein Leser von `database.mode` mehr übrig ist |
| V7 | E42 bleibt bewusst: Ein bestehendes **strict**-Manifest mit `database.mode` (alter Default) lädt nicht; die App läuft mit Schema-Defaults und meldet `tb data migrate --manifest`. Phase 9 nimmt das in den Release-Hinweis auf |

### 18.2 Phase 8: Paket-Siegel und Security-Fixes

| # | Festlegung |
|---|---|
| S1 | Siegel mit dem Paket-Key `raw`: `mk = HMAC-SHA256(raw, "tbd1-mac")`. Manifest: `mac = HMAC(mk, "tbd1-man\0" + kanon(manifest ohne mac))`, `count` = Zahl der Zeilen. Zeile `r/<seq>.json`: `mac = HMAC(mk, "tbd1-row\0" + Name + "\0" + sha256(kanon(manifest ohne mac)) + "\0" + kanon(zeile ohne mac))`, bei Blob zusätzlich `blob_sha256`. `kanon` = JSON mit sortierten Keys, ohne Leerzeichen. Abweichung → `PackageError`, bevor die Zeile geschrieben wird; fehlende Zeilen → `PackageError` am Ende (vorherige Zeilen bleiben importiert) |
| S2 | Eingehende DEK unter bekannter `(ns, key_id)` mit anderem Inhalt → `PackageError` vor jeder Schreibung |
| S3 | Zeile ohne ihren `b/<seq>` direkt danach, oder `b/` ohne Zeile → `PackageError` |
| S4 | `tb_data.key` mit fehlenden Feldern → `DeviceKeyError` mit Behebung |
| T6 | Tests: `tests/test_p8_review.py` (ergänzt die eingefrorenen Tests, ebenfalls eingefroren). tb_manifest N6 `set_values`: `tb_manifest/tests/test_set_values.py` |

Die Werte und Key-Namen in `r/<seq>.json` bleiben lesbar wie bisher (Werte sind verschlüsselt). Vertraulichkeit der Key-Namen auf dem Transport ist Sache von tb_com.

### 18.3 Entscheidung vor Phase 9 (Owner, 2026-12-21)

| # | Festlegung |
|---|---|
| E45 | Mod `DB` wird in Phase 9 **nicht gelöscht**, sondern ein dünner Adapter: gleiche API (`TBEF.DB.*`, `get_mod("DB")`), Speicher nur noch tb_data, Namensraum `legacy.db` (dort liegen die migrierten Nutzerdaten, §17 P1). `MiniDictDB`, Redis-, MinIO-/CB-Code, `mobile_db.py` werden gelöscht. Mod `DB` verschwindet erst mit dem CloudM-Umbau (UserDataAPI auf tb_data). Präzisiert §14 Zeile „Mod `DB` … löschen“ |

## 19. Nachtrag Phase 9/10 (Umstellung und Betrieb, freigegeben 2026-12-22)

### 19.1 Festlegungen

| # | Festlegung |
|---|---|
| U1 | `router.py` (ergänzt §2): `target_ns(key)` ist die **einzige** Zuordnung Präfix → Namensraum (§17 P1). Migration, Mod `DB` und CloudM (`auth/db_helpers.py`) nutzen sie. Präzisiert E45: der Adapter schreibt über den Router, nur der Rest liegt in `legacy.db` |
| U2 | Umgestellter Code speichert natürliches JSON. Altwerte (JSON-String oder `str(dict)`) liest `utils/system/legacy_value.parse`: `json`, sonst `ast.literal_eval`, nie `eval` |
| U3 | App-ID: Code mit `app` nimmt `app.id`. Speichercode ohne `app` nimmt `running_app_id()` (`utils/system/getting_and_closing_app.py`). `last-app-prefix.txt` gilt nur ohne laufende App (`tb data`, P4), denn eine zweite Instanz (`tb -n x`) schreibt sie um |
| U4 | Einmal-Einträge (Magic-Link, Geräte-Code, OAuth-State, Passkey-Challenge) werden mit `db_helpers._db_take` eingelöst: gültig nur für den Aufrufer, dessen `delete` `True` liefert. Lesen und danach löschen ist nicht erlaubt |
| U5 | Korrigiert V7: Mit einem alten strict-Manifest bricht jeder Datenzugriff mit der Meldung ab, bis `tb data migrate --manifest` gelaufen ist |
| U6 | V6 erledigt: `database.mode/local/redis/minio` und `observability.sync` sind aus dem Schema entfernt, die Meldung für alte Keys bleibt (N4) |
| T7 | Präzisiert P8: Set und Delete **zwischen zwei Abfragen** geben ein `delete`. Liegt eine Abfrage dazwischen, sind es `set`, dann `delete`. Kein Event kommt doppelt. `test_poller_reports_latest_version_per_key` prüft das so (Freigabe Owner) |

### 19.2 Neue Namensräume (ergänzt §14)

| Namensraum | Inhalt |
|---|---|
| `cli_sessions` | CLI-Sitzungen: `<nutzer>` (`session.py`), `login/<nutzer>` (`LogInSystem.py`) |
| `passwordmanager` | Tresor-Einträge |
| `filewidget` | `<uid>/<pfad>` |
| `whatsapptb.docs` | `<id>/meta`, `<id>/data` |
| `scoped_storage.private` | lokaler USER_PRIVATE-Speicher: `d/<pfad>` Bytes, `m/<pfad>` Metadaten |
| `blob.o2_intel_reports` | `reports/<typ>/<zeit>.json` |

### 19.3 Aufgaben für den CloudM-Umbau

| # | Aufgabe |
|---|---|
| C1 | E-Mail-Index `AUTH_USER_EMAIL::<E-Mail>` auf einen Hash der E-Mail umstellen, vorhandene Einträge umschreiben. Bis dahin steht die E-Mail als Key-Name lesbar in der Datenbank |
| C2 | Alte lokale UserDataAPI-Dateien (`~/.tb_user_files/<uid>.db`, `<data_dir>/user_data/<uid>.db`) importieren. Bis dahin bleiben sie liegen und werden nicht gelesen |
| C3 | UserDataAPI und Nutzerdaten-Mods auf tb_data, danach Mod `DB` löschen (E45) |
| C4 | `db_helpers.scan` in **einer** Abfrage statt einem `get_json` je Key (100 000 Nutzer: 2,4 s). Braucht in tb_data einen Aufruf, der Key und Wert zusammen liefert (z. B. `ns.items(prefix)`); Admin-Listen dazu seitenweise laden |
| C5 | `import_` in größeren Transaktionen statt einer je Zeile (100 000 Zeilen: 46 s). Die Regel „Zeilen vor dem Fehler sind importiert“ (§9) bleibt |
| C6 | Abgelaufene `AUTH_BLACKLIST::<jti>` löschen (Feld `expires`). Heute räumt sie niemand auf, der Namensraum wächst dauerhaft |

### 19.4 Grenzen und große Werte (Paket A, freigegeben 2026-12-27)

| # | Festlegung |
|---|---|
| L1 | Die Verbindung gehört dem Thread und schließt, wenn er endet (vorher 2 offene Dateien je beendetem Thread) |
| L2 | Wird ein großer Wert ersetzt, während ihn jemand liest, liest `get`/`open_reader` die Zeile neu. Zeigt sie zweimal auf dieselbe fehlende Datei, ist es ein `IntegrityError`. Der Export nimmt dann die aktuelle Version des Keys; ihre `seq` liegt über `until_seq`, das nächste Delta bringt sie noch einmal (`unchanged`) |
| L3 | `BlobReader.read` ist linear, gleich wie groß die Stücke sind |
| L4 | Präfix-Suche = Bereich `key >= p AND key < ende(p)` über den Index `(ns, key)` (`store.key_range`), Ergebnis wie `str.startswith` |
| L5 | `set` über `inline_max` geht intern durch `open_writer`: erst die Datei, die Schreibsperre nur für die Zeile. `update` und Konfliktkopien beim Import schreiben weiter in der Sperre (E9) |
| L6 | Lässt sich eine alte Blob-Datei nicht löschen, weil sie noch offen ist (Windows), gilt der Schreibvorgang trotzdem. Der nächste Schreibvorgang versucht es erneut, der Rest geht mit `status --fix` |
| L7 | `status --fix` läuft in der Schreibsperre und lässt `.tmp`-Dateien stehen, an denen in der letzten Stunde geschrieben wurde. Scheitert eine Transaktion, wird auch ihre fertige Blob-Datei gelöscht |
| L8 | `open_reader(key).size` = Länge des Werts (für `Content-Length`). Mods geben große Werte mit `open_reader`/`open_writer` weiter, nicht mit `get`/`set` (Beispiel `mods/FileWidget.py`, Download) |
| C4 | `db_helpers.scan` in **einer** Abfrage statt einem `get_json` je Key (100 000 Nutzer: 2,4 s). Braucht in tb_data einen Aufruf, der Key und Wert zusammen liefert (z. B. `ns.items(prefix)`); Admin-Listen dazu seitenweise laden |
| C5 | `import_` in größeren Transaktionen statt einer je Zeile (100 000 Zeilen: 46 s). Die Regel „Zeilen vor dem Fehler sind importiert“ (§9) bleibt |
| C6 | Abgelaufene `AUTH_BLACKLIST::<jti>` löschen (Feld `expires`). Heute räumt sie niemand auf, der Namensraum wächst dauerhaft |

### 19.4 Grenzen und große Werte (Paket A, freigegeben 2026-12-27)

| # | Festlegung |
|---|---|
| L1 | Die Verbindung gehört dem Thread und schließt, wenn er endet (vorher 2 offene Dateien je beendetem Thread) |
| L2 | Wird ein großer Wert ersetzt, während ihn jemand liest, liest `get`/`open_reader` die Zeile neu. Zeigt sie zweimal auf dieselbe fehlende Datei, ist es ein `IntegrityError`. Der Export nimmt dann die aktuelle Version des Keys; ihre `seq` liegt über `until_seq`, das nächste Delta bringt sie noch einmal (`unchanged`) |
| L3 | `BlobReader.read` ist linear, gleich wie groß die Stücke sind |
| L4 | Präfix-Suche = Bereich `key >= p AND key < ende(p)` über den Index `(ns, key)` (`store.key_range`), Ergebnis wie `str.startswith` |
| L5 | `set` über `inline_max` geht intern durch `open_writer`: erst die Datei, die Schreibsperre nur für die Zeile. `update` und Konfliktkopien beim Import schreiben weiter in der Sperre (E9) |
| L6 | Lässt sich eine alte Blob-Datei nicht löschen, weil sie noch offen ist (Windows), gilt der Schreibvorgang trotzdem. Der nächste Schreibvorgang versucht es erneut, der Rest geht mit `status --fix` |
| L7 | `status --fix` läuft in der Schreibsperre und lässt `.tmp`-Dateien stehen, an denen in der letzten Stunde geschrieben wurde. Scheitert eine Transaktion, wird auch ihre fertige Blob-Datei gelöscht |
| L8 | `open_reader(key).size` = Länge des Werts (für `Content-Length`). Mods geben große Werte mit `open_reader`/`open_writer` weiter, nicht mit `get`/`set` (Beispiel `mods/FileWidget.py`, Download) |
