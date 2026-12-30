# tb_data — Phase 7 (Validierung gemeinsam) und Phase 8 (eigene Validierung): Bericht

Stand 2026-12-21 · Branch `claude/confident-gauss-j883pg` · P6 übernommen als `7ac1c18` · Patch dieser Phasen `patches/P7-8_tb_data_validierung.patch` (gegen `7ac1c18`)

**Ergebnis:** P6 ist korrekt und vollständig. Phase 8 fand eine echte Sicherheitslücke im Paketformat (S1) und einen hässlichen Upgrade-Pfad (U1). Beide sind behoben, jeweils mit Tests, die vorher rot waren. Bereit für Phase 9.

## 1. Phase 7: P6 geprüft

| Prüfung | Ergebnis |
|---|---|
| Patch im sauberen Worktree | `git apply` ok, keine Testdatei unter `tb_data/tests/` geändert |
| `tb --test data` | 138/138 grün, zweimal wiederholt; online 1/1 gegen echten MinIO |
| `manifest`, `tb_logger` | 140 bzw. 106 grün |
| core+mini+clis vorher/nachher | gleich bis auf 2 Tests, die nur parallel flackern (einzeln grün) |
| Code gelesen | Transaktionsklammer, Krypto-Format, Key-Datei (0600, Rennen über `os.link`), Unpickler ohne Klassen: in Ordnung |

Entscheidungen des Owners: specs §18.1 V1–V7 (P6-Vorschläge 1–6 übernommen, E42 bleibt bewusst).

## 2. Phase 8: Funde und Behebung

| # | Fund | Schwere | Beleg vorher | Behebung | Test (rot vorher → grün) |
|---|---|---|---|---|---|
| S1 | Paket-Zeilen und Manifest ungeschützt: Wer das Paket unterwegs ändert, löscht beim Empfänger Daten, erzwingt Konflikte oder tauscht Blobs, ohne den Paket-Key zu kennen | **wichtig** | Angriffsskript: `x/k` vorher `b'wichtig'`, nachher `None` | HMAC über Manifest und jede Zeile, `blob_sha256`, `count` (specs §18 S1) | `SealTest` ×6, `BlobSealTest` |
| S2 | Fremde DEK unter bekannter `key_id` wurde still ignoriert, die Werte danach unlesbar | niedrig | Code (`INSERT OR IGNORE`) | Vergleich, sonst `PackageError` | `DekCollisionTest` |
| S3 | Fehlender Blob vor einer weiteren Blob-Zeile ging still verloren | niedrig | Code; erste Testfassung sah es nicht, nachgeschärft | `PackageError` | `MissingBlobTest` |
| S4 | `tb_data.key` mit fehlenden Feldern → roher `KeyError` | niedrig | Test | `DeviceKeyError` mit Behebung | `KeyFileFieldsTest` |
| U1 | Upgrade: `tb data status` mit altem strict-Manifest → Traceback | mittel | Upgrade-Test | `ManifestError` → Meldung mit `tb data migrate --manifest`, Exit 1 | `OldManifestCliTest` |
| N6 | `tb_manifest.set_values` (aus P6) ohne Test und Spec | – | – | tb_manifest specs §12 N6 | `test_set_values.py` ×7 |

### Gegenprobe am echten Code (je eine Prüfung abgeschaltet)

| abgeschaltet | rot |
|---|---|
| HMAC-Prüfung | 4 |
| DEK-Vergleich | 1 |
| `count`-Prüfung | 1 |
| `blob_sha256`-Prüfung | 1 |
| Pending-Blob-Prüfung | 1 (nach dem Nachschärfen) |
| `set_values` ohne Lock | 1 |
| `set_values` ohne Validierung | 3 |
| `set_values` ohne Cache-Löschen | 0: kein Fehler, `get_manifest` erkennt Änderungen schon über die mtime |

## 3. Realer Upgrade-Test

Altsystem mit dem **alten Code** (Stand `0fe54b2`) über die echte App erzeugt: `DB.set` (LC) für 4 Keys, `BlobFile`, strict-Manifest mit `database.mode: LC`, `device.enc`.

| Schritt (neuer Code) | Ergebnis |
|---|---|
| `tb -v` | startet, meldet die alten Keys mit Befehl, läuft mit Schema-Defaults (V7, bewusst) |
| `tb data status` | vor U1: Traceback; nach U1: Meldung mit Befehl, Exit 1 |
| `tb data migrate --manifest` | alte Keys entfernt, `.bak` angelegt; danach `tb -v` ohne Meldung |
| `tb data migrate --dry-run` / echt / nochmal | 4 + 18 + 1 Werte; Wiederholung „already migrated“ |
| Werte lesen | `cloudm.auth`, `tray_api`, `cloudm.userinstances`, `legacy.db`, `blob.upgrade` korrekt (Tabelle §17 P1) |
| Export → Import in zweites Home | 23 übernommen, Werte und Blob gleich |
| Klartext auf Platte | Werte 0 Treffer; Key-Namen sichtbar (gewollt, §4) |

## 4. Baseline `tb --test` (alle Bereiche, je sauberer Worktree, `-n 4`)

| | vorher (`0fe54b2`) | nachher (HEAD) |
|---|---|---|
| Hauptlauf | 294 failed / 4765 passed / 38 errors | 295 failed / 4772 passed / 38 errors |
| tb_logger · kurse | 106 · 13 | 106 · 13 |
| data | 136 rot (keine Implementierung) | **150 grün** |
| neu rot außerhalb `data` | – | 1: `test_b7_job_create_default_is_not_chat_session`, einzeln vorher und nachher je 3× grün → flackert je nach Reihenfolge (P6 F6) |

Hinweis: Die absoluten Zahlen liegen über denen im P6-Bericht (andere Umgebung, `-n 4`). Verglichen wird nur vorher gegen nachher unter gleichen Bedingungen.

## 5. Funde außerhalb des Auftrags (gemeldet, nicht behoben)

| # | Fund |
|---|---|
| G1 | Ein Testlauf im Repo-Wurzelordner legt `test_cache.db.db` an (P2 F15: `FileCache` shelve im cwd). Fast mitcommittet, entfernt |
| G2 | `tb data migrate` zeigt den Altdaten-Hinweis auch während der Migration selbst (kosmetisch) |
| G3 | `.data/cli_sessions/blobs.db` (`session.py`, eigener BlobFile-Key) wird nicht migriert (P5 F6), Phase 9 |

## 6. Für Phase 9

- Release-Hinweis (V7): Bestehende Installationen führen nach dem Update `tb data migrate --manifest` aus, danach `tb data migrate`.
- Reihenfolge aus `P6_bericht.md` §7 (dort „Phase 8“ = Phase 9): Pilot `user_manager`/`db_cli_manager`, `CodeVerification`, `tray_api`; danach ContainerManager, Dashboard, `auth`; zuletzt die `database.mode`-Leser und das vollständige Entfernen von N2/N5. Namensraum für `tray_api` ist `tray_api` (§17 P1), nicht `tray` wie im P6-Bericht.
