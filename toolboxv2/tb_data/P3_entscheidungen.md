# tb_data — Phase 3: Entscheidungen (Vorlage, offen)

Stand: 2026-12-21 · Grundlage: `P1_bestand.md`, `P2_analyse.md`. Wird mit dem Owner Block für Block entschieden. Jede Antwort wird zu einer E-Nummer und geht in Phase 4 nach `specs.md`.
Format je Frage: Kontext (warum es wichtig ist) · Optionen · **Empfehlung** mit Grund.

## Block A — Umfang und Schnitt

| # | Frage | Kontext | Optionen | Empfehlung |
|---|---|---|---|---|
| A1 | Was gehört zu tb_data? | P2 §2: Speicher, Krypto, Schlüssel, Export/Import, Konflikte sind doppelt; HTTP und Transport nicht gefordert | a) nur Store + Krypto · b) + Export/Import + Konfliktregel · c) + Rechte/Scopes + HTTP | **b** — Auftrag nennt Teilen/Sync ausdrücklich; Rechte bleiben CloudM, Transport bleibt draußen |
| A2 | Paketform | wie tb_manifest/tb_logger (Regel 8) | a) `toolboxv2/tb_data/pyproject.toml`, Name `tb-data`, 0.1.29, Workspace-Member, Abhängigkeiten stdlib + `cryptography` + `tb_manifest` + `tb_logger` (+ `minio` optional) · b) Teil von `utils` | **a** |
| A3 | `FileCache`/`MemoryCache` (Cache, nicht permanent) | F15 Bug, aber Funktions-Cache | a) draußen lassen, Bug melden · b) in tb_data | **a** |
| A4 | Redis-Modi LR/RR | Klartext (F1), Nutzung unklar, Manifest kennt sie | a) streichen (Manifest-Werte → Warnung, wie tb_logger E12) · b) als 3. Backend behalten | **a** — Ziel „nur MinIO oder lokal“; vorher bestätigst du, dass niemand Redis produktiv nutzt |
| A5 | Rohfassung `README.MD` (`create_challenge`, `get_token`, `get/set/delete(key, value, token)`) | Token = wer darf auf welchen Namensraum; deckt sich mit Account-Key-Idee | a) genau so · b) `open(namespace, key=…)` gibt Handle, Token/Challenge ist Schicht darüber · c) beides: Handle-API intern, Token-API als Fassade | **b** — einfacher zu testen und zu adaptieren; Challenge/Token kommt mit dem Account-Key (Block C) |

## Block B — Speicher

| # | Frage | Kontext | Optionen | Empfehlung |
|---|---|---|---|---|
| B1 | Lokales Backend | heute JSON-Datei (F8, nur bei Exit), MobileDB, SQLiteCache | a) SQLite (stdlib), eine Datei je Instanz unter `tb_manifest`-Pfad · b) Dateien je Key | **a** — atomar, mehrere Leser, WAL; Schema-Ideen aus MobileDB/LiveSync-Index |
| B2 | Mehrere Schreiber (Worker, Tray, CLI) | Rohfassung: „ein Master-Writer über Queue“; F8 Lost-Update | a) SQLite-WAL + `BEGIN IMMEDIATE`, jeder Prozess schreibt direkt · b) ein Writer-Thread je Prozess + Queue (wie tb_logger), Prozesse via SQLite-Lock · c) ein Master-Prozess, andere über tb_com | **b** — Aufrufer blockiert nicht, kein Fremdprozess nötig; c erst wenn tb_com steht |
| B3 | MinIO-Backend | 5 Clients, 8 Buckets (F16) | a) **ein** Bucket aus Manifest, Namensraum = Prefix · b) Bucket je Scope wie heute | **a** — Rechte sind nicht tb_data (A1); Scope-Buckets bleiben im Adapter, falls nötig |
| B4 | Lokal **und** MinIO gleichzeitig? | BlobStorage: lokal als Offline-Cache + MinIO | a) genau ein Backend je Instanz; Abgleich nur über Export/Import · b) lokal = Cache, MinIO = Wahrheit, automatisch | **a** — eine Regel, ein Ort; Offline-Fall wird zum normalen Sync-Fall |
| B5 | Wertformat | heute `str(dict)`+`eval`, pickle, JSON, Bytes | a) API nimmt `bytes`; Helfer `get_json/set_json` · b) beliebige Python-Objekte | **a** — kein pickle/eval (F5/F6) |

## Block C — Verschlüsselung und Schlüssel

| # | Frage | Kontext | Optionen | Empfehlung |
|---|---|---|---|---|
| C1 | Verfahren | Fernet, AES-GCM, XOR, keins im Bestand | a) AES-256-GCM je Wert, Nonce vorn, Key-ID + Pfad als AAD (verhindert Vertauschen) · b) Fernet | **a** — vorhandene Primitive `cryp.encrypt_with_key`, LiveSync-Format |
| C2 | Schlüssel-Hierarchie | F12: Device-Key bindet an Gerät; Auftrag: später Account-Key oben drauf | a) Daten-Key (DEK) je Namensraum, gehüllt mit Device-Key; später zusätzlich mit Account-Key gehüllt · b) direkt mit Device-Key | **a** — Account-Key nachrüsten ohne Daten neu zu verschlüsseln; Teilen = DEK für Empfänger hüllen |
| C3 | Device-Key-Schutz | F2 (`TB_R_KEY="randomstring"`), F3 (still neu erzeugt = Datenverlust) | a) OS-Keyring wenn vorhanden, sonst Datei 0600 in `.info/`; nie still neu erzeugen, sondern lauter Fehler · b) wie heute | **a** — Owner klärt: Keyring-Abhängigkeit (`keyring`) ok? |
| C4 | Alter Device-Key (`.info/device.enc`) | alle Altdaten hängen daran | a) übernehmen (lesen mit `TB_R_KEY`), neu ablegen · b) neu anfangen | **a** — sonst Migration unmöglich |
| C5 | Account-Key: wer erzeugt ihn? | F4: Server erzeugt und kennt `user_pass_sync` | a) Gerät erzeugt, Server speichert nur gehüllt (Passwort/Passkey) · b) wie heute · c) erst später entscheiden, nur Hülle vorsehen | **c** jetzt, Ziel **a** — Auftrag sagt „später“; Spec reserviert die Hülle |

## Block D — Teilen / Sync

| # | Frage | Kontext | Optionen | Empfehlung |
|---|---|---|---|---|
| D1 | Paketformat | „Stream oder komprimiertes Zip erzeugen und entgegennehmen“ | a) ein Format: Header (JSON, Manifest der Einträge) + Einträge (verschlüsselt, zlib), als Stream lesbar; Zip nur als Hülle für Datei · b) echtes Zip | **a** — streambar über tb_com, gleiche Bytes in Datei |
| D2 | Voll / teilweise | ganze Instanz oder einzelne Namensräume/Keys | a) `export(selector)` mit Namensraum + Key-Prefix + `since=` (inkrementell) · b) nur voll | **a** |
| D3 | Konflikte beim Import | LiveSync-Regel: nie mergen, Kopie behalten | a) neuester gewinnt, Verlierer als `<key>.conflict.<device>.<ts>` · b) Import gewinnt immer | **a** — erprobte Regel aus `conflict.py` |
| D4 | Löschungen | ohne Tombstones kommen gelöschte Keys zurück | a) Tombstones mit Zeitstempel, Aufräumen nach N Tagen (Manifest) · b) keine | **a** |
| D5 | Ist das Paket für Fremde lesbar? | Teilen an anderes Gerät/Konto | a) Paket bleibt verschlüsselt; DEKs für Empfänger-Schlüssel gehüllt · b) Klartext, Transport sichert | **a** — Transport ist nicht tb_data, also darf tb_data ihm nicht vertrauen |
| D6 | LiveSync | eigener Ordner-Sync mit eigenem Format | a) bleibt Transport für Ordner; nutzt später tb_data-Krypto · b) wird in tb_data aufgelöst | **a** — 136 grüne Tests, anderer Zweck (Dateien statt Keys) |

## Block E — Manifest, Logs, Umstellung

| # | Frage | Kontext | Optionen | Empfehlung |
|---|---|---|---|---|
| E1 | Manifest-Block | heute `database.*` + Env `DB_MODE_KEY`, `IS_OFFLINE_DB`, `MINIO_*` (F19) | a) neuer Block `data:` (backend, minio, writer, sync, tombstones); `database.*` lesen + Warnung · b) `database:` umbauen | **a** — wie tb_logger mit `observability` (deprecated lesen) |
| E2 | Logs | F22 | Schreibfehler/Sync → tb_logger; Audit für Export/Import/Teilen/Key-Wechsel; **nie** Werte oder Keys loggen | so übernehmen |
| E3 | Alt-APIs | 87 `TBEF.DB`, 21 `BlobFile`, FileHandler in App + 6 Mods | a) Adapter behalten (API gleich, Innen tb_data), Aufrufer später einzeln umstellen · b) alle Aufrufer jetzt umstellen | **a** in Phase 9, b schrittweise danach |
| E4 | Bestandsdaten migrieren | 5 Formate (P2 §7) | a) einmaliger Import beim ersten Start, Altdatei bleibt liegen + Marker · b) Werkzeug `tb data migrate` manuell · c) beides | **c** — automatisch, aber wiederholbar |
| E5 | Gefundene Alt-Fehler F10, F11, F14, F15, F17 | außerhalb tb_data-Kern | a) nur melden · b) beheben, wenn der Adapter die Stelle ohnehin ersetzt | **b** für F10/F11 (fallen mit Adapter weg), **a** für F14/F15/F17 |

## Reihenfolge

A → C → B → D → E. Block A legt den Schnitt fest, C bestimmt das Format jeder Zeile und damit B und D.
