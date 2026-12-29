# tb_data — Phase 3: Entscheidungen (abgeschlossen)

Stand: 2026-12-21 · Grundlage: `P1_bestand.md`, `P2_analyse.md`. Wird mit dem Owner Block für Block entschieden. Jede Antwort wird zu einer E-Nummer und geht in Phase 4 nach `specs.md`.
Format je Frage: Kontext (warum es wichtig ist) · Optionen · **Empfehlung** mit Grund. Fragen-IDs: A–D, U (Umstellung); Entscheidungen: E1 …

## Entschieden

| # | Entscheidung | Frage | Datum |
|---|---|---|---|
| E1 | Umfang: Speicher (lokal/MinIO), Verschlüsselung, Schlüssel, **Packen/Entpacken** von Daten (Auswahl), **Datenstrom ausgeben und annehmen** (Versand später über tb_com), **Benachrichtigung bei Änderung** von Datengruppen und Untergruppen. Nicht: Transport, HTTP, Rechte | A1 | 2026-12-21 |
| E2 | Rechte/Scopes sind nur für LiveSync wichtig (läuft bisher nicht) → nicht tb_data | A1 | 2026-12-21 |
| E3 | ~~MinIO (Server und jede TB-Instanz) ist **immer lokal oder im eigenen Netz**, nie öffentlich. tb_data setzt keinen öffentlichen oder Remote-/Cloud-MinIO voraus (`CLOUD_*`, `cloud_endpoint` entfallen)~~ → überholt durch E12 | A1 | 2026-12-21 |
| E4 | Paket wie tb_manifest/tb_logger: `toolboxv2/tb_data/pyproject.toml`, `tb-data`, 0.1.29, uv-Workspace-Member, Import `toolboxv2.tb_data` | A2 (Regel 8, kein Widerspruch) | 2026-12-21 |
| E5 | `FileCache`/`MemoryCache` bleiben draußen; Bug F15 wird gemeldet | A3 | 2026-12-21 |
| E6 | Redis (LR/RR) wird gestrichen, **ohne** Warnung | A4 | 2026-12-21 |
| E7 | Mod `DB` wird entfernt. `CloudM/UserDataAPI.py` (die „CloudM-Data-API“) wird **der** Wrapper auf tb_data; die 24 Dateien mit `TBEF.DB.*` werden auf UserDataAPI umgestellt (Phase 9). Kein `TBEF.DB`-Adapter | A4, R1 | 2026-12-21 |
| E8 | API: intern Handle je Namensraum (`open(namespace)` → get/set/delete/list), Challenge/Token als dünne Fassade darüber (Details Block C) | A5 | 2026-12-21 |
| E9 | Gleichzeitiges Schreiben (Fall: Prozesse auf **einem** Rechner, z. B. Tray + Worker + CLI): **kein Update geht verloren**. Mittel: SQLite reiht Schreiber ein (WAL, `busy_timeout`); für Lesen-Ändern-Schreiben gibt es **eine** atomare Operation `update(key, fn)` in einer Schreib-Transaktion (`BEGIN IMMEDIATE`). Kein eigener Lock-/Queue-Code. Abnahmetest: 3 Prozesse × 300 Inkremente = 900 | A5, R2 | 2026-12-21 |
| E11 | Gleichzeitiges Schreiben mehrerer **getrennter Instanzen** (auch auf anderen Rechnern): kein Update geht verloren. Sie schreiben über die haltende Instanz (UserDataAPI, später tb_com); deren SQLite reiht ein (E9). Abnahmetest: 3 Instanzen × 300 Inkremente über die haltende Instanz = 900 (Phase 9/10, weil UserDataAPI beteiligt). ~~MinIO-CAS~~ entfällt mit E12 | Owner, B0-1 | 2026-12-21 |
| E12 | **Kein MinIO.** tb_data nutzt nur SQLite (stdlib) + verschlüsselte Dateien. Das Backend bleibt eine kleine Schnittstelle; ein S3-Backend (Garage/RustFS) nur, wenn später ein Fall „mehrere Rechner ohne haltende Instanz“ auftaucht. Gründe: MinIO archiviert, Compose-Profil kaputt (F24), 127 MiB RAM, mehr Code und Testaufbau | B0-3 | 2026-12-21 |
| E13 | Es gibt **keinen** Fall „mehrere Rechner schreiben direkt ohne haltende Instanz“ | B0-1 | 2026-12-21 |
| E14 | Große Inhalte (bis GB: Video, Modelle): als verschlüsselte Datei auf der Platte (in Stücken verschlüsselt, streambar), SQLite führt Index + Metadaten. Kleine Werte liegen direkt in SQLite. Grenze und Stückgröße: Block B/C | B0-2 | 2026-12-21 |
| E15 | Verfahren: AES-256-GCM je Wert bzw. je Stück (E14), 12-Byte-Nonce vorn, AAD = Namensraum + Key + Key-ID (Vertauschen fällt auf). **Immer** verschlüsselt, kein Klartext-Modus, kein XOR-Rückfall. Basis: `cryp.encrypt_with_key/decrypt_with_key` | C1 (Empfehlung, kein Widerspruch) | 2026-12-21 |
| E16 | Schlüssel-Hierarchie: ein Daten-Key (DEK) je Namensraum; Werte mit DEK, DEK verpackt mit Device-Key, später zusätzlich mit Account-Key (E19). Teilen = DEK für Empfänger verpacken. Schlüsselwechsel = nur DEK neu verpacken | C2 | 2026-12-21 |
| E17 | Device-Key: eigene Datei in `tb_manifest`-Pfad `.info/` (neuer Name, Rechte 0600), optional verpackt mit eigenem Secret `TB_DATA_KEY` aus `.env` (nicht `TB_R_KEY`, das dient P2P/Remote). Keine neue Abhängigkeit. Lässt er sich nicht öffnen → **lauter Fehler**, nie still neu erzeugen | C3 | 2026-12-21 |
| E18 | Neu anfangen: tb_data erzeugt beim ersten Start einen **eigenen** Device-Key. Der alte `.info/device.enc` bleibt unangetastet; die Migration (Block U) liest Altdaten nur, wenn sie ihn mit dem aktuellen `TB_R_KEY` öffnen kann | C4 | 2026-12-21 |
| E19 | Account-Key gehört zu **CloudM** (Erzeugen, Speichern, Wiederherstellen). tb_data liefert nur die Hülle: eine zweite Verpackung des DEK mit einem von außen übergebenen Schlüssel. Ziel in CloudM: auf dem Gerät erzeugt, Server speichert ihn nur verpackt. `user_pass_sync` bleibt bis dahin unverändert | C5, Owner | 2026-12-21 |
| E20 | `TB_DATA_KEY` gesetzt, geändert oder entfernt → tb_data verpackt den Device-Key **nur per Befehl** neu (`tb data rekey`), nie automatisch. Passt der Schlüssel beim Start nicht → lauter Fehler, **die Meldung nennt den Befehl zur Behebung** (z. B. `tb data rekey --old-key …`) | Owner | 2026-12-21 |
| E21 | **Eine** SQLite-Datei je Instanz mit allen Namensräumen und einer gemeinsamen Änderungstabelle (E10); große Dateien (E14) daneben in `blobs/`. Ort: `tb_manifest.data_root()/<app-id>/`, der Unterordner wird angelegt, wenn er fehlt | B1, Owner | 2026-12-21 |
| E22 | Der Kern speichert nur `bytes`; Helfer `get_json`/`set_json`/`update_json` (E9). Kein pickle, kein eval. Andere Formate wandelt der Aufrufer selbst um | B5 | 2026-12-21 |
| E23 | Werte bis **1 MiB** liegen in SQLite, größere als verschlüsselte Datei in `blobs/` + Index. Grenze im Manifest einstellbar | B7 | 2026-12-21 |
| E24 | Große Dateien in Stücken zu **4 MiB**, jedes Stück eigene AES-GCM-Nonce (E15) | B8 | 2026-12-21 |
| E25 | Paket = **tar-Strom** (stdlib `tarfile`, `w|`/`r|`): zuerst `manifest.json`, dann Einträge. Jeder Wert/jedes Stück ist vor dem Verschlüsseln mit zlib komprimiert (wie LiveSync); das tar selbst bleibt unkomprimiert. Gleiche Bytes als Strom (tb_com) oder `.tar`-Datei | D1 | 2026-12-21 |
| E26 | Konflikt beim Import (beide Seiten seit letztem Abgleich geändert): neuere Version gewinnt, Verlierer bleibt als `<key>.conflict.<gerät>.<zeit>`, dazu Benachrichtigung (E10) + Audit. Nichts wird gemischt. Aufräumen per Befehl (`tb data conflicts` auflisten / löschen) | D3, Owner | 2026-12-21 |
| E27 | Löschungen als Tombstones (Zeit, Gerät), werden mit exportiert; Aufräumen nach N Tagen (Manifest, Default 30). Wer länger offline war, bekommt einen vollen Export | D4 | 2026-12-21 |
| E28 | Paket-Schlüssel: je Export ein zufälliger Paket-Key, der die DEKs verpackt; er geht **getrennt** an den Empfänger (wie ein LiveSync-Share-Token, z. B. QR/Code-Wort). Später zusätzlich Account-Key-Hülle (E19), dann brauchen eigene Geräte keinen extra Key | D5 | 2026-12-21 |
| E29 | Export-Auswahl: `export(namespaces, key_prefix, since)`; ohne Angaben = alles, mit `since` = nur Änderungen inkl. Tombstones. Der Empfänger merkt sich je Gerät den zuletzt importierten Stand | D2 | 2026-12-21 |
| E30 | LiveSync bleibt **vorerst unverändert**, nicht Teil dieses Pakets. tb_data übernimmt crypto, Konfliktregel und Index als Vorlage. Später wird LiveSync Ordner-Adapter auf dem tb_data-Strom + tb_com | D6 | 2026-12-21 |
| E31 | „Neuer“ = Wanduhr in ms, Gleichstand → Geräte-ID. Kein eigener Uhr-Code; falsche Uhr kostet nichts, weil der Verlierer als Kopie bleibt (E26) | D7 | 2026-12-21 |
| E32 | Manifest: der Block **`database:` wird umgebaut** und gehört tb_data (Größen aus E23/E24/E27, Benachrichtigung). Alte Keys (`mode`, `local`, `redis`, `minio`) fallen weg; ein altes Manifest scheitert über den bestehenden `external_key_mode` (strict = Fehler, open = Warnung), kein eigener Code. Die Meldung nennt die Behebung. Converter schreibt keine `DB_MODE_KEY`/`MINIO_*` mehr; die Envs werden nicht mehr gelesen. Änderung liegt im Paket tb_manifest → dort mit Freigabe nachziehen | U1 | 2026-12-21 |
| E33 | Logs: Schreibfehler und Sync-Ereignisse → tb_logger; Audit für Export, Import, Teilen, Rekey, Konflikte. **Nie** Werte oder Schlüssel loggen | U2 (Empfehlung, kein Widerspruch) | 2026-12-21 |
| E34 | `BlobFile` und `FileHandler` sind **Legacy**: bleiben nur als dünne Adapter (gleiche API, innen tb_data; pickle, MinIO, Modi fallen weg), damit Bestandsaufrufer laufen. **Neuer Code und alle `tb_*`-Pakete dürfen sie nicht nutzen, sondern immer tb_data direkt.** Bestandsaufrufer wechseln später einzeln | U3a, Owner | 2026-12-21 |
| E35 | **Interne Daten** (Auth-User, Container, Einladungen, Admin …) nutzen tb_data **direkt**. **Echte Nutzerdaten** (Einstellungen, Spielstände …) gehen über UserDataAPI. Präzisiert E7: die 24 `TBEF.DB`-Dateien werden in den Specs je Key-Namensraum einer der beiden Seiten zugeordnet | U3b | 2026-12-21 |
| E36 | Bestandsdaten **nur per Befehl** `tb data migrate` (mit `--dry-run`); nichts automatisch. Bis dahin sind alte Daten (z. B. Auth-User) nicht sichtbar. Altdateien bleiben liegen | U4 | 2026-12-21 |
| E37 | Alt-Fehler: F10/F11 entfallen mit Mod `DB` (E7); F14, F15 (E5), F17, F23, F24 werden nur gemeldet | U5 | 2026-12-21 |
| E38 | Sind Altdaten vorhanden und fehlt der Migrations-Marker, meldet der Start **einmal** laut (stderr + tb_logger), dass Altdaten gefunden wurden, und nennt `tb data migrate`. Kein Import | O1 | 2026-12-21 |
| E39 | `observability.sync` wird mit E32 aus dem tb_manifest-Schema gestrichen | O2 | 2026-12-21 |
| E40 | Die tb_manifest-Änderung (E32, E39) läuft in Phase 4 mit: Abschnitt „Manifest“ in den tb_data-Specs + Nachtrag in `tb_manifest/specs.md`, beides im Phase-4-Patch zur Freigabe | O3 | 2026-12-21 |
| E10 | Benachrichtigung: im eigenen Prozess per Callback sofort; prozessübergreifend über das Backend (SQLite `PRAGMA data_version` abfragen, MinIO Bucket-Notifications). Kein eigener Kanal | R3 | 2026-12-21 |

## Rückfragen zu Block A (beantwortet)

| # | Antwort |
|---|---|
| R1 | → E7: UserDataAPI ist der Wrapper, Aufrufer werden umgestellt |
| R2 | → E9. Beleg (Py 3.13, stdlib `sqlite3`, WAL, 3 Prozesse × 300): getrenntes `get` + `set` → **300 / 306** (Updates verloren, **kein** Fehler); `BEGIN IMMEDIATE` + get + set + `COMMIT` → **900**, 0,25 s. Heute (Mod `DB` LC) hätte jeder Prozess eine eigene Kopie im Speicher: am Ende gilt die des zuletzt beendeten Prozesses |
| R2b | ~~Nur eine Instanz schreibt auf MinIO~~ → vom Owner korrigiert, s. E11. Beleg: MinIO aus Quellcode (`github.com/minio/minio` `v0.0.0-20260212201848-7aac2a2c5b7c`), `minio-py` 7.2.20, 3 Prozesse × 300: getrennt `get` + `put` → **310 / 349**; bedingter PUT + Wiederholen → **900** (2×), 20–33 Wiederholungen je Prozess, 3,4 s |
| R3 | → E10 |

## Folgen für spätere Blöcke

| Punkt | Folge |
|---|---|
| UserDataAPI heute nur HTTP mit Request-User | gelöst durch E35: interne Daten direkt auf tb_data |
| UserDataAPI nutzt heute `ScopedBlobStorage` | wird durch tb_data ersetzt; Rechte/Scopes bleiben in UserDataAPI (E2) |
| E12 kein MinIO | Rückbau in Phase 9: `MinIOManager`, MinIO-Teil `db_cli_manager`, Manifest `database.minio`, Compose-Profil `minio`, Installer (sh/ps1/Tauri `installer.rs`), CI `build.yml`, Abhängigkeit `minio` in `pyproject.toml` **bleibt, solange LiveSync sie braucht** (E30) |
| E18 alter Key bleibt | Bis zur Umstellung nutzen ihn weiter: LiveSync (`config.py` HMAC der Share-Tokens, `share_store.py`), `session.py`, `minicli`, `mcp_server`, `FileHandler .config`. Erst mit ihrer Umstellung (Phase 9) fällt `cryp.DEVICE_KEY` weg |
| E17 Details für Specs | Verhalten ohne `TB_DATA_KEY` (Datei unverpackt, nur 0600) vs. mit; Neuverpacken s. E20 |
| `auth/minio_policy.py` bleibt | `PermissionChecker` = Rechtelogik von UserDataAPI (`UserDataAPI.py:62`, E2), `CredentialBroker` = LiveSync (`minio_helper.py:405`, E30). Nur `PolicyGenerator`-Reste prüfen, wenn LiveSync umgestellt ist |
| E12 + LiveSync (E30) | LiveSync behält bis zu seiner Umstellung seinen eigenen MinIO-Teil (`minio_helper`, presign, Bucket `tb-shared`); tb_data nutzt ihn nicht. Bei der Umstellung: Dateien als tb_data-Strom über HTTP/tb_com |
| E10 ohne MinIO | `data_version` sagt nur *dass* → Änderungstabelle (Folge-Nr., Namensraum, Key) |

## Block A — Umfang und Schnitt (entschieden → E1–E10)

| # | Frage | Kontext | Optionen | Empfehlung |
|---|---|---|---|---|
| A1 | Was gehört zu tb_data? | P2 §2: Speicher, Krypto, Schlüssel, Export/Import, Konflikte sind doppelt; HTTP und Transport nicht gefordert | a) nur Store + Krypto · b) + Export/Import + Konfliktregel · c) + Rechte/Scopes + HTTP | **b** — Auftrag nennt Teilen/Sync ausdrücklich; Rechte bleiben CloudM, Transport bleibt draußen |
| A2 | Paketform | wie tb_manifest/tb_logger (Regel 8) | a) `toolboxv2/tb_data/pyproject.toml`, Name `tb-data`, 0.1.29, Workspace-Member, Abhängigkeiten stdlib + `cryptography` + `tb_manifest` + `tb_logger` (+ `minio` optional) · b) Teil von `utils` | **a** |
| A3 | `FileCache`/`MemoryCache` (Cache, nicht permanent) | F15 Bug, aber Funktions-Cache | a) draußen lassen, Bug melden · b) in tb_data | **a** |
| A4 | Redis-Modi LR/RR | Klartext (F1), Nutzung unklar, Manifest kennt sie | a) streichen (Manifest-Werte → Warnung, wie tb_logger E12) · b) als 3. Backend behalten | **a** — Ziel „nur MinIO oder lokal“; vorher bestätigst du, dass niemand Redis produktiv nutzt |
| A5 | Rohfassung `README.MD` (`create_challenge`, `get_token`, `get/set/delete(key, value, token)`) | Token = wer darf auf welchen Namensraum; deckt sich mit Account-Key-Idee | a) genau so · b) `open(namespace, key=…)` gibt Handle, Token/Challenge ist Schicht darüber · c) beides: Handle-API intern, Token-API als Fassade | **b** — einfacher zu testen und zu adaptieren; Challenge/Token kommt mit dem Account-Key (Block C) |

## Block B0 — Brauchen wir MinIO überhaupt? (entschieden → E12–E14)

### Status MinIO (Online-Recherche, Sekundärquellen; Daten teils widersprüchlich)

| Punkt | Stand |
|---|---|
| Fertige Binaries + Images (Community) | eingestellt, laut mehreren Quellen ab Okt. 2025; nur noch Quellcode |
| Wartung | seit 03.12.2025 Wartungsmodus: nur kritische Sicherheitsfixes „case by case“, keine Features |
| Repo | als „no longer maintained“/archiviert gemeldet (Feb. bzw. Apr. 2026, Quellen uneins) |
| Lizenz | AGPLv3, bleibt |
| hier geprüft | `docker pull minio/minio` → „repository does not exist“ (✔). Selbst gebaut: letzter Stand `v0.0.0-20260212…` (✔). **`compose.yaml` Profil `minio` (`minio/minio:latest`, `minio/mc:latest`) ist damit kaputt** → Fund F24 |

### Was TB vom Objektspeicher wirklich braucht (nach E1–E11)

| Bedarf | Ohne Objektspeicher lösbar? |
|---|---|
| Daten nur lokal/LAN (E3) | ja, SQLite auf der Instanz |
| mehrere Schreiber auf **einem** Rechner (E9) | ja, SQLite (Beleg 900) |
| mehrere Instanzen auf **mehreren** Rechnern (E11) | ja, wenn eine Instanz die Daten hält und die anderen über UserDataAPI (HTTP, gibt es schon, E7) bzw. später tb_com schreiben; deren SQLite reiht ein. Nein, wenn mehrere Rechner **ohne** Server-Instanz direkt auf einen gemeinsamen Speicher schreiben sollen |
| Benachrichtigung (E10) | ja, Callback + `PRAGMA data_version` (✔: Fremdprozess 2→3, eigenes Schreiben bleibt 3). Sagt nur *dass*, nicht *was* → kleine Änderungstabelle (Folge-Nr., Namensraum, Key) nötig |
| Teilen/Sync (E1) | ja, Paket/Strom von tb_data, Transport extern |
| große Dateien (LiveSync, FileWidget) | ja, verschlüsselte Dateien auf Platte + Index in SQLite, oder Blobs in Stücken in SQLite; LiveSync verliert presigned URLs → Übertragung über HTTP/tb_com |

### Optionen

| Option | RAM extra (Leerlauf) | Wartung/Reife | CAS (E11) / Notify (E10) | Aufwand TB |
|---|---|---|---|---|
| **O1 nur SQLite** (stdlib) + Dateien | 0, kein Prozess | Python-stdlib | SQLite-Transaktion (✔ 900) / `data_version` (✔) | tb_data kleiner (kein MinIO-Backend, keine Wiederhol-Schleife, kein B6, Tests ohne Server). Rückbau: LiveSync-Speicherteil (`minio_helper` 423 Z., presign im Server), `auth/minio_policy.py` (521), `MinIOManager` (1043), `db_cli_manager`-MinIO-Teil, Manifest `database.minio`, Compose-Profil, Installer (je 7 Treffer), Tauri `installer.rs`, CI `build.yml` |
| O2 MinIO weiter (selbst gebaut) | 127 MiB (✔ hier gemessen) | archiviert, nur Quellcode | ✔ geprüft (mit Header-Trick B6) | wie bisher geplant + Binary-Bau für Installer/Docker selbst pflegen |
| O3 Garage (Rust, AGPL, 1 Binary) | 13–53 MB (Fremd-Benchmark) | aktiv | **unbekannt**: Issue #804 (If-Match bei GET fehlte, 2024); müsste hier gemessen werden | wie O2, anderer Server |
| O4 RustFS (Rust, Apache-2, MinIO-ähnlich) | 82–117 MiB (Fremd-Benchmark) | jung (1.0.x) | unbekannt, müsste gemessen werden | wie O2 |
| O5 SeaweedFS | hoch unter Last (~1,4 GiB, Fremd-Benchmark) | aktiv | unbekannt | wie O2 |
| O6 NATS JetStream KV/Object Store | nicht gefunden | aktiv | CAS + Watch eingebaut (Doku) | Überschneidung mit tb_com, dort zu entscheiden |
| O7 SQLite-Sync-Erweiterungen (cr-sqlite, sqlite-sync) | klein | cr-sqlite Aktivität unklar | CRDT statt CAS | native Erweiterung, deckt sich mit eigenem Paket/Strom (E1) → doppelt |

### Empfehlung

**O1**: tb_data nutzt nur SQLite (+ verschlüsselte Dateien für große Inhalte). Das Backend bleibt eine kleine Schnittstelle, damit ein S3-Backend (O3/O4) später möglich ist, **wenn** ein echter Fall „mehrere Rechner ohne Server-Instanz“ auftaucht. Grund: kein toter Abhängigkeitspfad (MinIO archiviert, Compose schon kaputt), 0 RAM extra, deutlich weniger Code und Testaufbau, alle Anforderungen E1–E11 bleiben erfüllbar. Folge: E3 und E11 werden umformuliert (E11-Test 3 × 300 dann: 3 Instanzen schreiben über die haltende Instanz).

### Mini-Rückfragen

| # | Frage |
|---|---|
| B0-1 | Gibt es den Fall: mehrere Rechner schreiben dieselben Daten **ohne** eine haltende TB-Instanz (Server) dazwischen? |
| B0-2 | Wie groß werden Dateien typisch (LiveSync-Vaults, FileWidget-Uploads)? KB–MB oder GB? |
| B0-3 | O1 (nur SQLite) · O2 (MinIO weiter) · O3/O4 (Alternative, vorher hier messen)? |

Quellen: [pinggy.io](https://pinggy.io/blog/minio_archived_self_hosted_s3_alternatives/), [alexandre-vazquez.com](https://alexandre-vazquez.com/minio-maintenance-mode-s3-open-source-alternatives/), [vonng.com](https://vonng.com/en/db/silo-is-coming/), [stormdevelopments.ca](https://stormdevelopments.ca/blog/minio-s-community-edition-is-archived-what-still-runs-in-2026/), [iamkunal9.in Benchmark](https://iamkunal9.in/blog/minio-alternatives-rustfs-vs-seaweedfs-benchmark), [Benchmark-Gist](https://gist.github.com/komsit37/7029089c05b741931dd21ac49687dd4b), [rilavek.com](https://rilavek.com/resources/self-hosted-s3-compatible-object-storage-2026), [Garage #804](https://git.deuxfleurs.fr/Deuxfleurs/garage/issues/804), [NATS KV](https://docs.nats.io/nats-concepts/jetstream/key-value-store), [cr-sqlite](https://github.com/vlcn-io/cr-sqlite).

## Block B — Speicher (entschieden → E21–E24)

| # | Frage | Kontext | Optionen | Empfehlung |
|---|---|---|---|---|
| B1 | Lokales Backend | → E12 (SQLite), Aufteilung → E21 | – | – |
| B2 | Mehrere Schreiber | → E9 | – | – |
| B3 | ~~MinIO-Bucket~~ | entfällt (E12) | – | – |
| B4 | ~~lokal und MinIO gleichzeitig~~ | entfällt (E12) | – | – |
| B6 | ~~If-Match an MinIO~~ | entfällt (E12); Messung bleibt als Beleg in R2b | – | – |
| B7 | Grenze klein/groß (E14) | → E23 | – | – |
| B8 | Stückgröße für große Dateien | → E24 | – | – |
| B5 | Wertformat | → E22 | – | – |

## Block C — Verschlüsselung und Schlüssel (entschieden → E15–E20)

| # | Frage | Kontext | Optionen | Empfehlung |
|---|---|---|---|---|
| C1 | Verfahren | Fernet, AES-GCM, XOR, keins im Bestand | a) AES-256-GCM je Wert, Nonce vorn, Key-ID + Pfad als AAD (verhindert Vertauschen) · b) Fernet | **a** — vorhandene Primitive `cryp.encrypt_with_key`, LiveSync-Format |
| C2 | Schlüssel-Hierarchie | F12: Device-Key bindet an Gerät; Auftrag: später Account-Key oben drauf | a) Daten-Key (DEK) je Namensraum, gehüllt mit Device-Key; später zusätzlich mit Account-Key gehüllt · b) direkt mit Device-Key | **a** — Account-Key nachrüsten ohne Daten neu zu verschlüsseln; Teilen = DEK für Empfänger hüllen |
| C3 | Device-Key-Schutz | F2 (`TB_R_KEY="randomstring"`), F3 (still neu erzeugt = Datenverlust) | a) OS-Keyring wenn vorhanden, sonst Datei 0600 in `.info/`; nie still neu erzeugen, sondern lauter Fehler · b) wie heute | **a** — Owner klärt: Keyring-Abhängigkeit (`keyring`) ok? |
| C4 | Alter Device-Key (`.info/device.enc`) | alle Altdaten hängen daran | a) übernehmen (lesen mit `TB_R_KEY`), neu ablegen · b) neu anfangen | **a** — sonst Migration unmöglich |
| C5 | Account-Key: wer erzeugt ihn? | F4: Server erzeugt und kennt `user_pass_sync` | a) Gerät erzeugt, Server speichert nur gehüllt (Passwort/Passkey) · b) wie heute · c) erst später entscheiden, nur Hülle vorsehen | **c** jetzt, Ziel **a** — Auftrag sagt „später“; Spec reserviert die Hülle |

## Block D — Teilen / Sync (entschieden → E25–E31)

| # | Frage | Kontext | Optionen | Empfehlung |
|---|---|---|---|---|
| D1 | Paketformat | → E25 | – | – |
| D2 | Voll / teilweise | → E29 | – | – |
| D3 | Konflikte beim Import | → E26 | – | – |
| D4 | Löschungen | → E27 | – | – |
| D5 | Ist das Paket für Fremde lesbar? | → E28 | – | – |
| D6 | LiveSync (Rechte nur dort, E2) | → E30 | – | – |

## Block U — Manifest, Logs, Umstellung (entschieden → E32–E37)

| # | Frage | Kontext | Optionen | Empfehlung |
|---|---|---|---|---|
| U1 | Manifest-Block | → E32 | – | – |
| U2 | Logs | → E33 | – | – |
| U3 | Alt-APIs | → E34, E35 | – | – |
| U4 | Bestandsdaten migrieren | → E36 | – | – |
| U5 | Gefundene Alt-Fehler F10, F11, F14, F15, F17 | → E37 | – | – |

## Reihenfolge

A ✔ → B0 ✔ → C ✔ → B ✔ → D ✔ → U ✔. **Phase 3 abgeschlossen** bis auf die offenen Punkte unten. Block A legt den Schnitt fest, C bestimmt das Format jeder Zeile und damit B und D.

## Offene Punkte zum Abschluss von Phase 3

O1 → E38 · O2 → E39 · O3 → E40. **Keine offenen Punkte. Phase 3 abgeschlossen (E1–E40).**
