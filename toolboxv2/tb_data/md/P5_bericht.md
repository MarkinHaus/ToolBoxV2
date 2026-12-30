# tb_data — Phase 5 (Tests): Bericht

Stand 2026-12-21 · Branch `claude/gallant-euler-1sxfj7` · Basis `<base>` = `65f0d7c` (Merge von `claude/confident-gauss-j883pg`, specs.md „freigegeben 2026-12-21“) · Patch `patches/P5_tb_data_tests.patch`

**Ergebnis:** 139 Tests (138 fast/slow + 1 online) in `toolboxv2/tb_data/tests/`. Ohne tb_data: 137 rot aus dem richtigen Grund. Gegen eine Wegwerf-Implementierung: 139/139 grün. 26 eingebaute Fehler, jeder macht ≥ 1 Test rot. Kein Produktcode.

## 1. Gebaut

| Datei | Tests | prüft |
|---|---|---|
| `_helpers.py` | – | `DataCase`: TB_HOME + HOME je Test, §11-Envs geleert, `database:`-Block, Uhr-Double (`time.time`/`time_ns`), `cli()` in-proc, `tb()` = echter Unterprozess `python -m toolboxv2 data …`, `child()` mit nacktem Namensraum-Vorspann, Legacy-Fixtures einspielen |
| `test_store.py` | 25 | §3 API, §4 Schema/Seq/prev/ts, E21 Pfad, Tombstones, Keys ≤ 1024 B, Präfix wörtlich, Namensraum-Regel, JSON ohne eval/pickle, Threads 4×100 |
| `test_concurrency.py` | 2 | §7: 3 echte Prozesse × 300 `update_json` = 900, Gegenprobe get+set < 900; `StoreBusy` nach `busy_timeout_s` |
| `test_crypto.py` | 10 | §5.1: kein Klartext in db/-wal/-shm (auch nach Checkpoint), Device-Key nicht in db, Format/zlib/Nonce, Umkopieren/Flip/Abschneiden → `IntegrityError` ohne Wert in der Meldung |
| `test_blobs.py` | 14 | §5.2: Datei uuid4, Stückformat, Vertauschen/Weglassen/Abschneiden/Flip/fremde Datei → `IntegrityError` (get + `open_reader`), Aufräumen, 32 MiB Streaming mit Peak < 4 MiB |
| `test_keys.py` | 17 | §6 jede Zeile: Datei 0600, scrypt unabhängig nachgerechnet, `.env`, ein Key je TB_HOME, `device.enc` unberührt, Fehler laut mit Fix-Befehl, `rekey`, Audit ohne Key, `wrap_extra`/`unwrap_extra` |
| `test_notify.py` | 10 | §8: lokal sofort im Schreib-Thread, Präfix/Gruppen, Callback-Fehler → tb_logger, Poller über echten 2. Prozess, eigene Seqs übersprungen, Import-Origin |
| `test_package.py` | 23 | §9: Rundreise, tar-Layout, Key nie im tar, falscher Key → nichts geschrieben, Pipes, Auswahl/since/`peer_since`, Regeln §9.3 (Vorspulen trotz Uhr rückwärts, Konfliktkopie beide Richtungen, gleicher ts → größere dev), Tombstone-Aufräumen + `SinceTooOld` |
| `test_migrate.py` | 13 | §12 jede Quelle gegen Fixtures aus dem **echten Altcode**, Marker, dry-run, falscher `TB_R_KEY`, kaputte Quelle, bösartiges pickle, MiniDictDB-Text mit Python-Ausdruck, Start-Hinweis einmal, `--manifest` mit `.bak`, `--from-minio` (online) |
| `test_settings.py` | 9 | §11 Block, alte Keys strict/open mit `tb data migrate --manifest`, Envs wirkungslos, Converter ohne DB_MODE/MINIO |
| `test_cli.py` | 12 | §13 über den echten Eingang: alle Befehle, Exit-Codes, `--app-id`, stdin/stdout |
| `test_isolation.py` | 4 | §2: AST-Scan aller `toolboxv2/tb_*` auf Legacy (+ Selbsttest mit 8 Fehlbeispielen); Unterprozess lädt nur tb_data/tb_manifest/tb_logger/cryptography, minio nie, Import ist faul |
| `fixtures/make_legacy_fixtures.py` + `fixtures/legacy/` | – | gelaufen auf `65f0d7c`, Python 3.13, cryptography 50.0.1; echte Klassen `MiniDictDB`, `BlobDB`, `FileHandlerV2`, `BlobStorage`/`BlobFile`, `cryp.get_or_create_device_key` |
| `conftest.py` (Wurzel) | – | `AREAS["data"]`, `OWN_PROCESS += "data"`, `ONLINE += MinioTest`, `SLOW` (V4) |

## 2. Prüfungen V1–V6

| | Ergebnis | Beleg |
|---|---|---|
| **V1** rot, richtiger Grund | 139 gesammelt; 137 rot, 2 grün | 112× `no attribute 'open_store'`, 13× `cannot import name` (cli/settings/errors), 5× Kindprozess-Traceback derselben Art, 5× tb_manifest-Nachtrag N1–N5 fehlt (neue Keys unbekannt, `mode: LC` im Default, keine Meldung bei alten Keys), 2× Dispatcher `tb data` fehlt (Exit 1 statt 2/0). Grün: `LegacyRuleTest` ×2 — die Regel gilt heute schon, der Selbsttest zeigt, dass der Scanner rot wird |
| **V2** Wegwerf-Impl. | **139/139 grün** (fast+slow 138, online 1 gegen echten MinIO) | im Scratchpad, ~1 350 Zeilen, nie committet, danach gelöscht. Nicht erreichbar: der Windows-Zweig von „nur Besitzer“ (`skipIf win32`/Unix-0600 läuft) |
| **V3** Gegenprobe | 26/26 Fehler rot | Tabelle §3 |
| **V4** < 2 s | fast: 122 Tests in 4,5 s | SLOW: `test_cli.py` (Unterprozesse, 0,9–3,8 s), `test_concurrency.py` (1,5/2,0 s), `test_keys.py::RekeyTest::test_rekey_is_audited_without_key_material` (1,8 s). Schwelle seriell ≥ 1,5 s (Reserve für langsamere Rechner) |
| **V5** Baseline | **neu rot: 0** außerhalb `data` | `tb --test -- -p no:cacheprovider -rfE`, vorher (Worktree auf `65f0d7c`) und nachher: Hauptlauf je 168 failed / 5354 passed / 186 skipped / 13 errors, FAILED/ERROR-Listen identisch (190 IDs); tb_logger 0, kurse 0; `data` 1 (= V1). Ein erster Nachher-Lauf war ungültig: ich hatte während des Laufs den Bericht geschrieben, der Schreibschutz-Wächter hat das gemeldet → wiederholt |
| **V6** Spec → Test | Tabelle §4 | Lücken offen genannt |

## 3. V3: Fehler → roter Test

| eingebauter Fehler | rot (Auswahl) |
|---|---|
| Schreiben ohne `BEGIN IMMEDIATE` | ThreadTest 400, Concurrency 900, BusyTest (3) |
| `fn` außerhalb der Transaktion | ThreadTest, Concurrency (2) |
| alte Blob-Datei bleibt | CleanupTest (1) |
| Callback-Fehler bricht Schreiben | LocalTest callback (1) |
| Poller liefert eigene Seqs | OtherProcess ×2 |
| Tombstones nie aufgeräumt | TombstoneCleanup ×2 |
| `since` ignoriert | Selection, CLI `--since` (2) |
| Tombstones nicht exportiert | Selection, tombstone_is_a_version, Cleanup (3) |
| Paket-Key im tar | key_format_and_never_in_package (1) |
| keine Konfliktkopie | ImportRules ×7 |
| Klartext statt GCM | 30 Tests (Scan, Format, Tamper) |
| AAD ohne ns/key | 51 Tests |
| zlib immer | Format ×2 |
| feste Nonce | same_value_twice (1) |
| Stück-AAD ohne Index | swapped / dropped chunk (2) |
| letztes Stück nicht geprüft | cut_off_end (1) |
| fehlende Key-Datei still neu | FailLoud, CLI status (2) |
| Key im Audit | rekey_audited (1) |
| Namensraum ungeprüft | namespace_name_rule (1) |
| `LIKE` statt wörtlichem Präfix | list_prefix_is_literal (1) |
| Manifest ignoriert | 17 Tests (Blobs, Busy, Settings, Tombstone-Tage) |
| Bedienfehler Exit 1 | usage_error_exit_2 (1) |
| migrate ohne Marker | markers_second_run (1) |
| `pickle.loads` | PickleTest (1) |
| `eval` statt `literal_eval` | EvalTest (1) — erst nach Nachrüsten, s. F3 |
| Legacy-Import in `tb_data/` | LegacyRuleTest (1) |

## 4. V6: Spec → Test, Lücken

| Spec | Test | Lücke |
|---|---|---|
| §2 Paket/Isolation | test_isolation | – |
| §3 API | test_store, test_blobs, test_keys | **`os.register_at_fork`**: ein Test (Eltern+Kind je 200 `update_json`) blieb auch mit geerbter Verbindung grün → nicht aufgenommen. **`atexit`-close** und **„`fn` darf nicht schreiben“** ohne Test (kein beobachtbares Verhalten festgelegt) |
| §4 SQLite | test_store, test_concurrency | – |
| §5.1/5.2 Format | test_crypto, test_blobs | `fsync` nicht prüfbar ohne Stromausfall; `.tmp`-Rest wird geprüft |
| §6 Schlüssel | test_keys, test_cli | Windows-ACL nur unter Windows |
| §7 | test_concurrency | Rechnergrenzen: Phase 9/10 (Spec) |
| §8 | test_notify | – |
| §9 | test_package | Aufräumen **täglich** (nur „beim Start“ getestet) |
| §10 Fehlertypen | alle (Unterklasse `DataError`, Meldung nennt Fix) | – |
| §11 | test_settings | – |
| §12 | test_migrate | `~/.tb_user_files` → CloudM (Spec: später) |
| §13 | test_cli | – |
| §14 | – | Phase 9 |

## 5. Abweichungen von §16

| # | Abweichung | Grund |
|---|---|---|
| A1 | `test_cli.py` zusätzlich (nicht in §16) | §13 sonst ohne Test; Owner-Auftrag nennt ihn |
| A2 | 6 Tests in `test_settings.py` (neuer Block strict, Werte, Default-Manifest, alte Keys strict/open, Converter) hängen am **tb_manifest-Nachtrag N1–N5**, nicht an tb_data | §11 „Nachtrag in tb_manifest/specs.md §12“ — Phase 6 muss tb_manifest mit ändern |
| A3 | `tb data` muss als früher Eingang in `toolboxv2/__main__.py` dispatchen (wie `tb logs`) | heute startet `tb data status` die App (1 s, legt `.config/.data/.info` an), Exit 1 |
| A4 | `toolboxv2/tests/test_core/test_testeingang.py` `ALL_AREAS` += `"data"` | Pflicht-Folge von `AREAS["data"]` (sonst `test_area_names` rot) |

## 6. Präzisierungen (Vorschlag Nachtrag specs.md)

| # | Präzisierung | Quelle |
|---|---|---|
| P1 | MiniDictDB/CB: Key unverändert, Wert = UTF-8-JSON des alten Werts; `AUTH_*`, `USER::`, `User::`, `CLERK_USER::`, `invitation::` → `cloudm.auth`; `CONTAINER*` → `containermanager`; Rest → `legacy.db` | Owner 2026-12-21 |
| P2 | FileHandler: `.config/<Mod>/_main.json` → `fh.<mod klein>.config`, `.data/<Mod>/…` → `fh.<mod klein>.data`; Key aus `_main.json`, Wert JSON | Owner 2026-12-21 |
| P3 | BlobStorage: `blob.<blob_id klein>`, Key = Pfad im Blob (`|` → `/`), Wert = Datei-Bytes | Tests |
| P4 | Jeder CLI-Befehl nimmt `--app-id`; Default = `<data_root()/last-app-prefix.txt>-<platform.node()>` (wie die App) | Owner 2026-12-21 |
| P5 | Exit-Codes: 0 ok · 1 `DataError` (stderr) · 2 Bedienfehler; `migrate` 1, wenn eine Quelle scheiterte | Tests |
| P6 | `export -`: tar → stdout, Paket-Key → stderr; `export <datei>`: Key → stdout | Tests |
| P7 | Marker-Namen `migrated_minidictdb`, `_filehandler`, `_blobstorage`, `_cb_offline`, `_minio`; dry-run legt keine db an und nennt die Quelldateien | Tests |
| P8 | Poller meldet je Key die **letzte** Version seit `last` (Set+Delete im anderen Prozess → ein `delete`) | folgt aus §8 `seq > last` |
| P9 | `close()` beendet den Poll-Thread; `open_store` nach `close()` = neues Objekt; ein Store bleibt an die Pfade beim Öffnen gebunden | Tests |
| P10 | Namensraum ≠ Regel → `ValueError`; Key > 1024 B → `ValueError`; Wert nicht `bytes` → `TypeError` | Tests |
| P11 | `open_writer`: Wert erst nach `close()` sichtbar (eine Transaktion) | Tests |
| P12 | Verpackung mit `TB_DATA_KEY`: `ct = AESGCM(scrypt(TB_DATA_KEY, salt, n, r, p, 32)).encrypt(nonce, device_key, None)`; `TB_DATA_KEY` aus `os.environ`, sonst `TB_HOME/.env` | Tests |
| P13 | Stückformat big-endian; `len` = GCM-Chiffrat inkl. Tag | Tests |
| P14 | `settings.load() -> DataSettings` (wie tb_logger) | Tests |
| P15 | `status()`-Keys: `path, size, seq, namespaces, device_id, key_wrapped, tombstones, conflicts`; `conflicts()` = Liste von Dicts `ns, key, copy_key, ts, dev`; Konfliktkopie trägt `ts` des Verlierers | Tests |
| P16 | `StoreBusy`-Meldung nennt `busy_timeout_s`; `DeviceKeyError` nennt `tb_data.key` bzw. `TB_DATA_KEY` + `tb data rekey --old-key-env` | Tests |
| P17 | Audit-Aktionen enthalten `rekey`, `export`, `import`, `conflict` — nie Key-Material oder Werte | Tests |

## 7. Funde (gemeldet, nicht behoben)

| # | Fund | Wirkung |
|---|---|---|
| F1 | pytest 9 `subTest`: `SUBFAILED` lässt den Eltern-Test **PASSED** | V1 hätte grün gezeigt; Tests nutzen Schleifen statt `subTest`. Repo-weit prüfen |
| F2 | `.gitignore` (`*.data` Z. 118, `*.config` Z. 122) versteckt die Fixtures | mit `git add -f` eingecheckt; Ausnahme `!toolboxv2/tb_data/tests/fixtures/**` vorschlagen |
| F3 | Altcode `mods/DB/local_instance.py:27` liest MiniDictDB mit **`eval`** | Test `EvalTest` nachgerüstet (V3 hatte die Lücke gezeigt) |
| F4 | `pyproject.toml` exclude: `toolboxv2.tb_data.tests*` fehlt | Tests + Fixtures (mit bösartigem pickle) landen sonst im Wheel |
| F5 | `User::Instance::` (§14 UserInstances) fällt per `User::` unter `cloudm.auth` | gewollt? s. Frage O1 |
| F6 | `session.py` nutzt `BlobFile` mit eigenem Key → nicht migrierbar | Phase 8/9 |
| F7 | MinIO-Server ruft beim Start `dl.min.io` (Update-Check) | im Netz geblockt, Test unberührt |

## 8. Blockiert

Nichts. MinIO wurde mit `go install github.com/minio/minio@latest` gebaut; der Online-Test läuft gegen ihn (`TB_TEST_MINIO_BIN` oder `~/go/bin/minio`; fehlt die Binärdatei, schlägt er mit Bauanleitung fehl).

## 9. Offene Fragen

| # | Frage | Empfehlung |
|---|---|---|
| O1 | `User::Instance::` → `cloudm.auth` (heute per Präfix) oder eigener Namensraum `userinstances`? | `userinstances` (§14 nennt UserInstances als eigene Mod) — erfordert Teständerung in `target_ns` |
| O2 | P1–P17 in specs.md übernehmen? | ja, als Nachtrag „Phase 5“ |
| O3 | F2/F4 (`.gitignore`, Wheel-exclude) in Phase 6 mit erledigen? | ja |

## 10. Test-Review mit dem Owner (2026-12-21) — Tests eingefroren

| Prüfung (Review-Session) | Ergebnis |
|---|---|
| Patch im sauberen Worktree auf `f60424b` | `git apply --check` ok, angewendet |
| `tb --test data` (fast+slow) | 138 gesammelt, 136 rot, 2 grün (`LegacyRuleTest`), Gründe wie V1 (112× `open_store`, 12× `cli`/`settings` fehlt, tb_manifest-N1–N5, Dispatcher) |
| Stichprobe Helfer/Concurrency/Migration | keine Doubles außer Uhr und Env, kein `except: pass`, Warten mit Zeitlimit |

| Frage | Entscheidung |
|---|---|
| O1 Namensräume der Migration | **volle Präfix-Tabelle nach §14** (specs §17 P1). `target_ns` umgestellt, Fixtures mit 5 neuen Keys (`User::Instance::`, `CLI::Session::`, `user_instances::`, `Session::`, `verification_`) per `make_legacy_fixtures.py` mit dem echten Altcode neu erzeugt |
| O2 P1–P17 | als specs.md §17 übernommen |
| O3 F2/F4 | jetzt erledigt: `.gitignore`-Ausnahme, `pyproject.toml`-exclude |
| Lücken (§4) | akzeptiert, als Vertrag ohne Test dokumentiert (§17 T3) |
| F1 subTest | eigener Punkt außerhalb tb_data (§17 T4) |

Hinweis: Die Wegwerf-Implementierung aus V2/V3 war gelöscht. Die geänderte `target_ns` ist darum nicht gegen eine Implementierung gelaufen; ihre Gegenprobe ist die alte Zuordnung (`User::Instance::` → `cloudm.auth`), die mit dem neuen Fixture-Key rot wird.
