# Start-Prompt: tb_data Phase 5 — Tests schreiben (= TB-Weg OODA 3)

> In eine neue Session kopieren. Ab „---“ ist das der Prompt.

---

Du übernimmst **Phase 5 von `tb_data`: die Tests**. Du bist für diese Phase **voll verantwortlich**: Umsetzung, Abschluss und eigene Verifizierung. Am Ende übergibst du mir ein fertiges, geprüftes Ergebnis (Patch + Bericht), keinen Zwischenstand. Du baust **keinen Produktcode**: Die Implementierung ist die nächste Phase (Phase 6, eigene Session). Nach deiner Übergabe prüfen wir die Tests gemeinsam. Erst nach meiner Freigabe sind sie eingefroren.

Phasenplan der Reihe: 1 Bestand · 2 Analyse · 3 Entscheidungen · 4 Specs (✔ freigegeben) · **5 Tests (diese Session)** · 6 Implementierung · 7 Validierung gemeinsam · 8 eigene Validierung · 9 Umstellung des Bestands · 10 Validierung im Betrieb. Nenne in jeder Nachricht kurz, wo du in dieser Phase stehst.

## 0. Stand holen

Die Grundlagen liegen auf dem Branch `claude/confident-gauss-j883pg` (noch nicht in `main`). Arbeite auf dem Branch, den deine Session vorgibt. Ist dort `toolboxv2/tb_data/specs.md` nicht vorhanden, hole den Stand:

```bash
git fetch origin claude/confident-gauss-j883pg && git merge --no-edit FETCH_HEAD
```

Prüfe danach, dass `toolboxv2/tb_data/specs.md` mit „freigegeben 2026-12-21“ beginnt. Merke dir den Commit **vor** deiner ersten Änderung als `<base>`. Gegen ihn erzeugst du am Ende den Patch.

## 1. Vor der ersten Zeile lesen (Pflicht, in dieser Reihenfolge)

1. `docs/devdocs/tb_way/AGENTS.md` und `README.md`: Ablauf, Gates, Regeln 1–13
2. `docs/devdocs/testing_guide.md`: Testregeln 1–13, Prüfliste §3
3. `docs/devdocs/tb_way/testen/konvention.md`: `tb --test`, Bereiche in der Wurzel-`conftest.py` (`AREAS`, `SLOW`, `ONLINE`, `OWN_PROCESS`), fast/slow/online
4. **`toolboxv2/tb_data/specs.md`**: **Source of Truth**. Jeder Test prüft einen Punkt daraus, und jeder Punkt aus §3–§13 hat mindestens einen Test
5. `toolboxv2/tb_data/P3_entscheidungen.md` (E1–E40) und die Belege R2/R2b: Zähler 3 × 300 (getrennt get/set → ~300, Transaktion → 900), `PRAGMA data_version`
6. `toolboxv2/tb_data/P1_bestand.md`, `P2_analyse.md`: der Altbestand, aus dem die Migrations-Fixtures kommen
7. Vorbild: `toolboxv2/tb_logger/tests/` und `toolboxv2/tb_manifest/tests/` (Aufbau, `_helpers.py`, `test_isolation.py`, eigener Prozess)

Ist etwas unklar oder widersprechen sich Specs und Wirklichkeit: **frag mich** mit Optionen und Empfehlung. Rate nicht und ändere die Specs nicht still.

## 2. Auftrag

Schreibe die Tests aus `specs.md` §16 in `toolboxv2/tb_data/tests/`:

| Datei | prüft (Specs) |
|---|---|
| `_helpers.py` | eigenes `TB_HOME` je Test (Tempordner), Prozess-Starter für echte Subprozesse, keine Doubles außer der Uhr |
| `test_store.py` | §3 API, §4 Schema/Seq, E21 Pfad `data_root()/<app_id>/` wird angelegt, Tombstones, Präfixe, Threads |
| `test_concurrency.py` | §7: 3 **echte Prozesse** × 300 `update_json` = 900. Gegenprobe im selben Test: `get_json` + `set_json` → < 900. `StoreBusy` bei überschrittenem `busy_timeout_s` |
| `test_crypto.py` | §5.1: kein Klartext auf Platte (DB- und WAL-Datei nach einem bekannten Marker durchsuchen), Wert auf anderen Key kopiert → `IntegrityError`, Byte gekippt → `IntegrityError`, zlib nur wenn kleiner |
| `test_blobs.py` | §5.2: > `inline_max` → Datei in `blobs/` mit zufälligem Namen, Stücke `chunk_kb`, Stück vertauscht/weggelassen/abgeschnitten → `IntegrityError`, Streaming (`open_reader`/`open_writer`) ohne alles im RAM (Wert ≫ Stückgröße, RAM-Spitze messen), alte Datei nach Überschreiben weg |
| `test_keys.py` | §6 jede Zeile: Erzeugen nur ohne DB, fehlender Key bei vorhandener DB → `DeviceKeyError`, Rechte 0600, `TB_DATA_KEY` verpackt (scrypt), falscher/fehlender `TB_DATA_KEY` → `DeviceKeyError`, **Meldung nennt den Fix-Befehl** (E20), `rekey`, nie still neu erzeugt, `.info/device.enc` bleibt unberührt (E18), ein Key je `TB_HOME` (E44), `wrap_extra`/`unwrap_extra` (E41) |
| `test_notify.py` | §8: eigener Prozess sofort, anderer Prozess über den Poller innerhalb `notify_poll_ms` + Toleranz, Präfix-Filter (Gruppe/Untergruppe), Import → `origin="import"`, Fehler im Callback bricht das Schreiben nicht |
| `test_package.py` | §9: Rundreise voll / `namespaces` / `key_prefix` / `since`, Paket-Key steht nicht im tar, falscher Key → `PackageError` **bevor** etwas geschrieben wird, `SinceTooOld`, §9.3 jede Tabellenzeile inklusive Vorspulen über `prev` und Konfliktkopie `<key>.conflict.<dev>.<ts>`, `conflicts`/`drop_conflicts`, Tombstones werden übertragen und nach `tombstone_days` aufgeräumt, tar-Strom über eine Pipe (nicht seekbar) |
| `test_migrate.py` | §12 jede Quelle, E42 `--manifest` (alte Keys weg, `.bak` vorhanden, läuft ohne gültiges Manifest), `--dry-run` ändert nichts, Marker verhindert eine Wiederholung, Start-Hinweis genau einmal (E38), bösartiges pickle (`__reduce__` → `os.system`) wird abgelehnt, nicht lesbare Quelle → laute Meldung, die anderen laufen weiter |
| `test_settings.py` | §11 Block `database:` mit Defaults, alte Keys strict → Fehler, open → Warnung, Meldung nennt `tb data migrate --manifest`. Envs `DB_MODE_KEY`, `IS_OFFLINE_DB`, `MINIO_*`, `DEVICE_KEY_DIR` ohne Wirkung |
| `test_cli.py` | §13 jeder Befehl über den echten Eingang (`tb data …` als Subprozess), Exit-Codes, Ausgabe nennt den Paket-Key bei `export` |
| `test_isolation.py` | Import lädt nur `toolboxv2.tb_data*`, `tb_manifest*`, `tb_logger*`, `cryptography` (lazy wie bei tb_manifest P5). **Legacy-Regel E34**: kein Modul unter `toolboxv2/tb_*` importiert `BlobFile`, `BlobStorage`, `FileHandler`, `TBEF.DB`, `mods.DB` (statischer Scan) |

### Migrations-Fixtures (wichtig)

Der Altcode wird in Phase 9 gelöscht. Erzeuge die Fixtures für `test_migrate.py` **jetzt mit dem echten Altcode** und checke sie ein unter `tb_data/tests/fixtures/legacy/`: `MiniDictDB.json` (Mod `DB` LC, alter Device-Key mit bekanntem Test-`TB_R_KEY`), FileHandler `.config`/`.data`, `blobs.db` (BlobStorage/BlobFile, offline), CB-Offline-SQLite. Das Erzeugerskript kommt mit dazu (`fixtures/make_legacy_fixtures.py`, mit Kommentar, auf welchem Commit es lief). Für `--from-minio`: online-Test gegen einen echten lokalen MinIO. Docker Hub hat kein `minio/minio` mehr. MinIO lässt sich aus dem Quellcode bauen (`go install github.com/minio/minio@latest`, Go-Proxy ist erlaubt, ca. 2 Min.). Ist das nicht möglich: Test als online anlegen und im Bericht „blockiert“ mit Grund vermerken.

### Einbindung

- Bereich `data` in der Wurzel-`conftest.py`: `AREAS["data"] = ("toolboxv2/tb_data/tests",)` und `OWN_PROCESS` (Regel 11). Langsame Tests in `SLOW`, MinIO-Test in `ONLINE`. Prüfe, ob `tb --test` einen neuen Bereich ohne weitere Änderung annimmt. Wenn nicht, ist die Erweiterung Teil deines Auftrags (nur Testeingang, kein Produktcode).
- Ausführen nur über `tb --test data` (pytest-Optionen nach `--`).
- Reines unittest, keine pytest-Marker im Testcode. Doubles nur an Prozessgrenzen: Uhr ja. SQLite, Dateisystem, Prozesse und `cryptography` immer echt.

## 3. Verifizierung — deine Pflicht, bevor du übergibst

Tests ohne Implementierung sind rot. Das allein beweist nichts. Du belegst die Qualität so:

| # | Prüfung | Beleg im Bericht |
|---|---|---|
| V1 | **Rot aus dem richtigen Grund**: `tb --test data` sammelt alle Tests ohne Sammelfehler. Jeder Test scheitert am fehlenden `toolboxv2.tb_data`-Code (ImportError/AttributeError), nicht an Fehlern im Testcode | Ausgabe-Auszug, Anzahl Tests |
| V2 | **Machbarkeit**: Baue im Scratchpad (**nicht committen, nicht ins Repo**) eine Wegwerf-Mini-Implementierung, gerade genug, dass die Tests grün werden können. Lass die Tests dagegen laufen (z. B. per `PYTHONPATH`-Overlay) | Anzahl grün; welche Tests sie nicht erreicht und warum |
| V3 | **Gegenprobe je Prüfung (Regel 7)**: Baue in die Wegwerf-Implementierung gezielt Fehler ein (Klartext speichern, AAD weglassen, `update` ohne Transaktion, Key still neu erzeugen, Paket-Key ins tar, Tombstones vergessen, Callback-Fehler durchreichen, Legacy-Import in `tb_*`, …). Der zuständige Test muss jeweils **rot** werden | Tabelle Fehler → roter Test. Kein Fehler darf ohne roten Test bleiben |
| V4 | **Laufzeit**: fast < 2 s je Test, sonst in `SLOW`. Der Wächter meldet nichts | Liste der slow-Tests |
| V5 | **Baseline**: `tb --test` (Default) vor und nach deiner Änderung, „neu rot: 0“ außerhalb von `data` | beide Ergebnisse |
| V6 | **Abdeckung der Specs**: Tabelle Specs-Abschnitt/Zeile → Test. Lücken nennst du ehrlich | Tabelle |

Wirf die Wegwerf-Implementierung danach weg. Die Implementierung in Phase 6 entsteht neu, gegen die eingefrorenen Tests.

## 4. Übergabe (Ende der Session)

1. `toolboxv2/tb_data/P5_bericht.md` (2–6 Minuten lesbar, Tabellen): was gebaut wurde, V1–V6 mit Belegen, Abweichungen von §16, **Präzisierungen**, die die Tests festlegen (wie tb_logger §14: P1, P2 …, als Vorschlag für einen Nachtrag in `specs.md`), Funde, „blockiert“ mit Grund, offene Fragen an mich.
2. Commit(s) auf deinem Branch, push.
3. `patches/P5_tb_data_tests.patch` = `git diff --binary <base> HEAD`. Im sauberen Worktree prüfen: `git apply --check`, der Baum nach dem Anwenden ist identisch mit HEAD, `tb --test data` läuft dort genauso.
4. In deiner letzten Nachricht: Branch, Commit, Patch-Pfad, Ergebnis V1–V6 in je einer Zeile, offene Fragen.

## 5. Regeln (kurz)

- Texte in 2–6 Minuten lesbar, Tabellen statt Prosa, Deutsch.
- Kein `except Exception: pass`, auch nicht in Tests oder Helfern.
- Pfade nur über `tb_manifest` (`TB_HOME`).
- Funde außerhalb des Auftrags melden, nicht beheben.
- Kein Produktcode in `toolboxv2/tb_data/` außer `tests/`, außer ich erlaube es ausdrücklich. Brauchen die Tests z. B. ein `__init__.py` des Pakets, dann frag mich.
- Ändern sich Specs-Inhalte, schlägst du sie im Bericht vor. Du änderst `specs.md` nicht selbst.
- Während eines Testlaufs nicht committen.
