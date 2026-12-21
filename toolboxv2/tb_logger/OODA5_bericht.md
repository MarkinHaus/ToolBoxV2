# OODA 5 — Bericht: Betrieb und Bestandsnutzer

Grundlage: OODA 4 (D1–D9 freigegeben, `0b894f9`). Eingefrorene Tests in `tb_logger/tests` **unverändert**, neue Tests in `tests/test_core/`.
Patches: `patches/OODA5_betrieb__auf_0b894f9.patch` (Schritt) · `patches/tb_logger_kumulativ__auf_master_1645204.patch`.

## 1. Ergebnis

| Prüfung | Ergebnis |
|---|---|
| Wheel bauen (`uv build --wheel`) | 10 Module `tb_logger/*.py` drin; `tb_logger/tests` und die 4 gelöschten Altmodule nicht drin ✓ |
| Wheel in frischer venv, fremder Ordner, `env -i`, `python -I`, eigenes `HOME` | `TB_HOME` = `~/.local/share/toolboxv2`, `logs/*.jsonl` 0600, `.env` 0600 mit Salt, anonymisiert (`u_…`, `~/x`, `[REDACTED]`), fremder Ordner leer ✓ |
| CLI aus dem Wheel | `status`, `show`, `send on`, `cleanup`, `flush` ✓ · Funde F28–F30 → behoben, danach rc 2 bzw. Hinweis ✓ |
| `installer.sh` echt (uv-Modus, lokales Wheel, eigenes `HOME`) | rc 0; Logs in `<install>/logs`, `.env` ohne `TOOLBOX_LOGGING_LEVEL`, mit `TB_LOG_SALT` ✓ · Fund F31 (`.env` 0644) → behoben ✓ |
| Docker: Wheel im Image wie `Dockerfile.toolbox` (User `toolbox` 1000, `TB_HOME=/data`, `VOLUME /data`), Basis Ubuntu noble aus dem offiziellen Spiegel | benanntes Volume: Logs in `/data/logs`, 0600, Owner `toolbox`; 2. Lauf hängt an, gleiches Pseudonym ✓ |
| Docker: Bind-Mount root-eigen (nicht schreibbar) | vorher **Crash** (F32) → jetzt rc 0, 3 laute Zeilen, kein Absturz ✓ |
| Docker: Bind-Mount uid 1000 | `flush True`, rc 0 ✓ |
| Bestandsnutzer (altes Manifest aus `master`, alte `.env`, alte `Logs-*.log` > 30 Tage) | s. §3 ✓ |
| O2 lokal (`tb logs server up`) + echtes Senden | ✓ **Owner-Lauf 2026-12-21** (Windows 11, Docker 29.1.5, echtes `openobserve:v1.2.0`, Stand `f24d676` + F49/F50): `scripts/o2_check.py` **21/21 PASS** — server up 9 s, Token in `.env`, Streams angelegt, je 1 Eintrag, anonymisiert, O2 = Datei, O2 aus: nicht blockiert + 1 laute Zeile + Rückstand genau 50, 2. Installation eigener Token, server down. Hier war das Image gesperrt (§4) |
| O2 über TLS | ✓ im selben Lauf: `connect` über TLS mit eigener CA (4.3), Senden mit Zertifikatsprüfung (4.4), falsche CA → nichts gesendet, laut (4.5). Ein O2 auf einem anderen Rechner wurde nicht geprüft |
| Tauri | nicht ausgeführt: tb_logger ändert nichts an Tauri, der Sidecar nutzt dasselbe Wheel |
| `installer.ps1` | nicht ausgeführt (kein Windows), nicht geändert |
| eingefrorene tb_logger-Tests | 82/82 ✓ (unverändert seit `0b894f9`) |
| Gate (gleiche Suite wie OODA 4, `0b894f9` vs. `90b5a7a`) | vorher 2414: 2349 grün · 21 rot · 44 skip → nachher 2429: 2365 grün · 20 rot · 44 skip · **neu rot: 0**; 15 neue Tests grün; tb_logger getrennt 82/82 |
| Gate auf neuem master (`c7e2ec6` vs. Merge `76e6336`) | vorher 2415: 2351 grün · 20 rot · 44 skip → nachher 2429: 2365 grün · 20 rot · 44 skip · **neu rot: 0**; 8 alte Logger-Tests entfallen (in OODA 4 ersetzt); tb_logger 82/82. Merge-Konflikte: `specs.md`, `tests/_helpers.py` = freigegebene Branch-Fassung (E21/E22, D1); `conftest.py` beide Blöcke; `utils/system/tb_logger.py` bleibt gelöscht |
| Gate-Zwischenstände `66e6e16` / `2bfc078` | 2 bzw. 1 neu rot: eigener D10-Test (lief nicht in eigenem Prozess) und F34 erneut (§2), behoben. Davor `6c13f16`: neu rot 0 |
| Gate-Zwischenstand `ba88eb7` | 2 neu rot → F33 + Tauri-Kopie (§2), behoben. 1. Lauf hing im bekannten isaa-`test_vfs_mount` (`Thread.start`, alt, schon in OODA 4), wiederholt |
| Gate auf `e39e906` (base 2427: 2360 grün · 23 rot · 44 skip) vs. `ff29b43` (F41–F46) | nachher 2443: 2375 grün · 23 rot · 45 skip · **neu rot: 0**; 16 neue Tests grün, 1 skip (echter Windows-Lock-Test); tb_logger 82/82. Lauf davor 1 neu rot: `test_profiler::test_call_chain_integrity` 29 statt 30 Aufrufe (cProfile, kein tb_logger-Code; in 21 Läufen 1× rot, einzeln 5/5 grün) → an Owner |
| Gate auf master `dd19864` (base 2408: 2363 grün · 9 rot · 36 skip, 88 abgewählt durch neues Root-`conftest.py`) vs. Merge + D16 `2b99422` | nachher 2416: 2371 grün · 9 rot · 36 skip · **neu rot: 0**; 8 neue Tests (D13, F41) grün; tb_logger 82/82. Merge-Konflikte `o2_check.py`, `logs.md`, `OODA5_bericht.md`: master-Seite war nur der Inhalt früherer Patches → Branch-Fassung |
| Gate auf master `dd19864` vs. `0ca14d0` (F48) | nachher 2420: 2375 grün · 9 rot · 36 skip · **neu rot: 0**; 4 neue Tests grün; tb_logger 82/82 |
| Gate auf master `dd19864` vs. `f337e40` (F49) | nachher 2422: 2377 grün · 9 rot · 36 skip · **neu rot: 0**; tb_logger 82/82. Davor: 1. Lauf hing im isaa-Deadlock F42 (gleicher Stack, `mount_poll_registry.py:473`); 2. Lauf: eingefrorener `test_isolation` rot durch meinen `tm.schema`-Zugriff (vor dem Commit nur die neuen Tests laufen lassen) → expliziter Import, behoben |
| Gate auf master `f24d676` (base 2422: 2377 grün · 9 rot · 36 skip) vs. Merge `ba32a1f` (F49) | nachher 2424: 2379 grün · 9 rot · 36 skip · **neu rot: 0**; tb_logger 82/82. Merge: 5 Konfliktdateien auf master = F48-Stand → Branch-Fassung; Owner-Änderung `test_openobserve.py` (UTF-8 im Fake-Docker, wie D16) übernommen. 1. Lauf hing in F42 (`test_vfs_pooling.py:407`, 4. Mal) |
| Gate auf master `f24d676` vs. `bec67d1` (F50) | nachher 2427: 2382 grün · 9 rot · 36 skip · **neu rot: 0**; 3 neue Tests grün; tb_logger 82/82 |
| Gate auf master `da7ab8c` (base 2427: 2382 grün · 9 rot · 36 skip) vs. Merge `ced6061` (F42, OODA-5-Abschluss, I1 Installer, F52–F54) | nachher 2443: 2397 grün · 9 rot · 37 skip · **neu rot: 0**; 16 neue Tests grün, 1 skip (pwsh-Dry-Run, im Gate kein pwsh; lokal mit pwsh 7.4 grün); tb_logger 82/82. Merge: `OODA5_bericht.md`/`README.MD` auf master = älterer Stand → Branch-Fassung |
| Gate auf master `f24d676` vs. `9cb41be` (F42) | nachher 2431: 2386 grün · 9 rot · 36 skip · **neu rot: 0**, ohne Hänger; 4 neue Tests grün; tb_logger 82/82 |

## 2. Gefunden und sofort behoben (je mit Gegenprobe)

| # | Fund | Fix | Test / Gegenprobe |
|---|---|---|---|
| F28 | `tb logs send on telemetry`: Fehlermeldung, aber rc 0 (der Runner-Rahmen verwirft Rückgabecodes) | `logs` läuft vor dem App-Start (wie `--sm`), `os._exit(rc)` | `test_logs_runner` 4/4; ohne Fix 3 rot |
| F29 | `tb logs …` startet die ganze App (MinIO-Versuche, `.info/`), langsam und laut | dito, App wird nicht gestartet | dito (kein `.data`/`.info`/`logs` im `TB_HOME`) |
| F30 | altes `tb obs status` landet still in `tb status` (P2P), weil `status` ein Runner ist | `tb obs` → „tb obs was replaced by tb logs“, rc 2 | dito |
| F31 | `installer.sh` legt `.env` mit 0644 an; darin später `TB_JWT_SECRET`, `TB_LOG_SALT` (außerhalb tb_logger, wie F23) | `( umask 077; : > .env )` vor dem Schreiben | `test_installer_env_mode` 2/2; ohne Fix Modus 0644 statt 0600 |
| F32 | `TB_HOME` nicht schreibbar → `ensure_salt` wirft `PermissionError` → **App crasht** (gegen E10) | Salt nur für diesen Prozess, einmal laut; Einträge bleiben im Speicher | `test_tb_logger_unwritable_home`; ohne Fix `IsADirectoryError`. Docker real: vorher rc 1, jetzt rc 0 |

| F33 | Code, der `logger.handlers = [NullHandler()]` für alle Logger setzt (so `tests/a_util.py`), legte tb_logger **still** lahm: Einträge kamen nie in die Queue. Gefunden im Gate (eigener Test im gemeinsamen Lauf rot) | `start()` hängt fehlende Handler wieder an (idempotent, `instance` bleibt) | `test_tb_logger_handlers_restored` 2/2; ohne Fix 2 rot |
| F34 | `get_app()` in einem Test mit temporärem `TB_HOME` startet tb_logger dort; der Test löscht den Ordner, während der Thread schreibt → `OSError: Directory not empty` (zufällig, 1 von 2 Läufen). Folge der OODA-4-Umstellung (Logs jetzt in `TB_HOME`) | zentral in `tests/conftest.py`: vor jedem `rmtree` (auch `TemporaryDirectory`) wird ein tb_logger gestoppt, dessen `logs_dir` im zu löschenden Ordner liegt; Einzelfix in `test_state_dir` zurückgenommen | `test_tb_logger_test_isolation` 2/2; ohne Hook 1 rot (Logger läuft nach dem Löschen weiter); Logger anderswo läuft weiter |
| F35 | Doku-Build (`mkdocs build`, CI `docs.yml`) rot: `docs/reference/toolboxv2.md` verweist auf das entfallene `toolboxv2.setup_logging` (D5). Von mir in OODA 4 übersehen | Block entfernt | Build vorher (`1645204`) rc 0 → mit OODA 4 rc 1 → nach Fix rc 0, ERROR-Zeilen gleich wie vorher (2, alt: griffe) |
| F37 | Owner-Lauf Windows: `tb logs server up` → nur "did not answer within 90s; see docker logs"; das Skript räumte den Container weg, die Ursache war verloren | Meldung nennt den Container-Zustand (`exited (code N)`, `restarts N`, keine Logs: können Secrets enthalten); Skript hängt bei Fehler Zustand + `docker logs --tail 40` (maskiert) als 1.2a an | `test_tb_logger_server_up_state` grün, ohne Fix rot; echtes Docker mit sofort endendem Image: `restarting (code 3), restarts 10`. Dabei eigener Fehler gefunden: `RestartCount` steht oben im inspect-JSON, nicht in `State` (Fake korrigiert) |
| F38 | `tests/a_util.py` schloss Handler des gelöschten alten Loggers (toter Code, Import fiel still durch) | Block entfernt; neuer Logger hat genau einen Thread (P1) | 5 App-Zyklen: 0 übrige `tb-logger`-Threads |
| F39 | Import-Scan über das ganze Repo (AST: jedes `from toolboxv2… import X`), `1645204` vs. heute | neu kaputt durch tb_logger: 0 (nach F38). Fremd: `llm_router/adapters/setup.py` importiert `strata` (fehlte im Repo, Commit `e39e906`) → ImportError beim frischen Clone; **nicht angefasst**, an Owner; von Owner nachgereicht (`6d8b7a7`) | Scan-Ergebnis im Bericht an Owner |
| F36 | `docs/reference/logs.md` | neu geschrieben (D14), nur am Code belegte Aussagen | `mkdocs build` rc 0 |
| D13 | Owner frei 2026-12-17. O2 v1.2.0 (Quelle `src/core/src/ingestion_tokens.rs`) lehnt doppelte Token-Namen ab (400) und kann Tokens nicht löschen. `instance_id` allein reicht nicht: Standard `tbv2_main` haben viele Installationen | Name `tb-logger-<instance_id>-<8 hex HMAC(TB_LOG_SALT)>` (E23); bei "already exists" sagt die Meldung, was zu tun ist | `test_tb_logger_token_name` 3/3; mit altem Namen 2 rot. Skript: 2. und 3. Installation verbinden sich (4.1/4.3 jetzt PASS/FAIL statt INFO) |
| F40 | Owner will den vorhandenen Container `toolbox-openobserve` weiterverwenden | Produkt: `tb logs connect http://localhost:5080` (gab es schon). Skript: `--existing URL`: fasst keinen Container an, Ausfall über lokalen Proxy, kündigt an, was im O2 bleibt, deaktiviert seine Tokens (PATCH; DELETE gibt es nicht). Suche nur ab Laufbeginn (busy O2) | nachgestellt mit Container `toolbox-openobserve` auf :5080: 19/19, Container unverändert (ID, Start, Neustarts), 3/3 Tokens deaktiviert, Passwort nicht im Bericht; Gegenprobe alter Name: 1.3/4.1/4.3 FAIL |
| F41 | **Owner-Review**: `Bearer`/`Basic` nur in exakter Schreibweise geschwärzt; `bearer x`, `Authorization: Token x`, `X-Api-Key: x` blieben stehen (Sicherheitsvorgabe verletzt) | E24: case-insensitiv mit Credential-Form, Header-Form; Prosa ("basic configuration") bleibt | `test_tb_logger_auth_case` 5/5 (17 Unterfälle); ohne Fix 11 rot; eingefrorene 82/82 |
| F42 | Gate hing 2× in `test_vfs_autosync` (setUp → `vfs.mount`). Stack per SIGABRT/faulthandler: neuer Poll-Thread löst beim Start GC aus → `VirtualFileSystemV2.__del__` → `unsubscribe_all` will die Registry-Sperre; die hält der Hauptthread in `subscribe` und wartet in `Thread.start` auf genau diesen Thread → Deadlock (`mount_poll_registry.py:94/117/473`, `vfs_v2.py:3681`). Zufällig (GC-Zeitpunkt), alt (`b6cfd10`) | **Owner frei 2026-12-21, behoben**: `__del__` wartet nie auf eine Sperre (`unsubscribe_all(..., blocking=False)`, auch je Watcher); sicher, weil Abonnenten ein `WeakSet` sind und die Poll-Schleife ohne Abonnenten endet. Explizite Aufrufe bleiben blockierend | `test_vfs_poll_del_no_deadlock` 4/4, ohne Fix 2 rot (`__del__` wartet); VFS-Gruppe 694 grün, 3 Fehler wie auf master (`test_vfs_view` Vision); Belastung `test_vfs_pooling`+`test_vfs_autosync` 15/15 |
| F43 | **Windows-Review**: `PermissionError` in `test_send.py:43`. Sender-Lock sperrte Byte 0 von `.sender.lock`; msvcrt-Sperren sind verbindlich, jedes Lesen der Datei scheitert | E25: Lock auf `LOCK_BYTE = 2**31-2`, auch beim Entsperren | `test_tb_logger_review_win`: Fake-msvcrt prüft Position bei Lock/Unlock; echter Windows-Test (skip außer nt); ohne Fix rot |
| F44 | Windows-Review (Probe `record`): `exc_info` als Exception-Instanz → `TypeError` in `to_entry` → `handleError`, Eintrag verloren | E25: Instanz → Tupel; Formatfehler → `<unformattable …>` | 2 Tests, ohne Fix rot |
| F45 | Windows-Review (Probe `read_batch_beyond`): Tagesdatei von Hand gelöscht und neu angelegt → Offset > Größe → nie gesendet, `pending` = 0, Cleanup durfte löschen | E25: `files.unsent()` überall | 2 Tests (Senden, Cleanup), ohne Fix rot |
| F46 | Beim Prüfen gefunden (`-X warn_default_encoding`): `_docker()` dekodiert mit Plattform-Default (cp1252) → `UnicodeDecodeError` statt Meldung. Gleich in `scripts/o2_check.py` | E25: `encoding=utf-8, errors=replace` | 1 Test (Fake-Docker mit `0x90 0xff`), ohne Fix rot |
| F47 | Windows-Review: `UnicodeDecodeError` 0x90 Pos. 4 in `test_cli.py:47`, `test_openobserve.py:131`. Manifest-Header `═` (UTF-8 `e2 95 90`), eingefrorene Tests lesen ohne `encoding` (cp1252). Insgesamt 10 Stellen in eingefrorenen Tests | D16 (Owner frei 2026-12-17): `encoding="utf-8"` an 10 Stellen in den eingefrorenen Tests + `_helpers.run_python` | Byte lokal nachgewiesen: gleiche Meldung; `-X warn_default_encoding` in `tb_logger/tests`: 10 → 0 |
| F48 | **Owner-Lauf** `o2_check --existing` gegen echtes `toolbox-openobserve`: falscher Login → nacktes `HTTP 401`; richtiger Login → `HTTP 404 Organization not found`, ohne Ausweg. O2 v1.2.0 (`auth/validator.rs` `check_and_create_org`): fehlende Org = 404 vor dem Handler, angelegt nur bei Root-Ingest | E26: Meldung nennt vorhandene Orgs + `--org`-Befehl bzw. Login-Hinweis; nichts wird angelegt. Skript: neuer Punkt 1.1b prüft Login und Org vor jedem Schreiben gegen die echte URL | `test_tb_logger_connect_org` 4/4, ohne Fix 3 rot; Skript gegen Fake: 401 / fehlende Org / vorhandene Org wie erwartet, Passwort nicht im Bericht |
| F49 | **Owner-Lauf**: `toolbox-openobserve` ist **v0.60.0** (altes `openobserve_setup.py`, `:latest` beim Pull). v0.60.0 hat keine Ingestion-Tokens (Router-Quelle). Org `default` gelistet, aber nie angelegt → F48-Hinweis sagte widersprüchlich „gibt es nicht, vorhanden: `default`“. Frisches v1.2.0 legt `default` beim ersten Start an (`jobs/src/job/mod.rs:498–521`), ein aktualisierter Alt-Container nicht. `env-template` beschrieb noch das alte Setup (`:latest`, `toolbox-openobserve`), von mir in OODA 4 übersehen | E27; Owner-Entscheidung: keine v0.60-Unterstützung, lokal neu mit v1.2.0. `env-template`-Block auf tb_logger-Variablen; Doku: Alt-Container stoppen, `tb logs server up` | `test_tb_logger_connect_org` 6/6, ohne Fix rot mit genau der Owner-Meldung; Skript gegen Fake v0.60.0: 1.1a FAIL vor dem Schreiben; v1.2.0: weiter |
| F50 | **Owner-Lauf** `o2_check` (Normalmodus, echtes v1.2.0): `server up` wartete 90 s, Container 10× neu gestartet; `docker logs`: `ZO_ROOT_USER_PASSWORD is too weak` (O2 `jobs/src/job/mod.rs:513`). Ursache: Skript-Passwort `Tb1`+hex ohne Sonderzeichen (mein Fehler; Fake prüfte die Regel nicht). Produkt prüfte das Passwort aus `.env` gar nicht | E28; Skript `Tb1-`+hex | `test_tb_logger_server_up_password` 3/3, ohne Fix 3 rot (Crash-Loop-Test wartet 90 s wie beim Owner) |
| F51 | Owner-Lauf: Kopfzeile „O2-Version: ?“ — `/config` von v1.2.0 hat laut Quelle `version` (`status/mod.rs:150`), Antwort lieferte es nicht. Wirkung: unbekannte Version gilt nie als „zu alt“ (E27), keine Fehlwirkung | **offen**, klein: Owner-Ausgabe von `/config` nötig | — |
| — | Gate: `simple-core/src-tauri/installer.sh` muss identisch zu `installer.sh` sein (`test_tauri_bundle_copy_in_sync`) | Kopie nachgezogen | im Gate grün |

F34 kam im Gate `66e6e16` und `2bfc078` wieder (`test_mini/test_onboarding_auth`: `onboarding_state(app=None)` ruft `get_app()`; fehlt eine App aus Vortests, startet sie im Temp-`TB_HOME`; das Löschen passiert im Test-Rumpf per `with TemporaryDirectory`). Ein erster zentraler Fix über `doCleanups` griff dort nicht. Jetzt: eine Regel an einer Stelle, am Löschen selbst. Hinweis: Python 3.12 `tempfile` bindet `rmtree` beim Import, daher werden beide Stellen gepatcht.

Aus der OODA-4-Freigabe (schon in `0b894f9`): F26 (zweites `flush` hing bei Plattenfehler), F27 (Meldung je Schreiben statt einmal).

## 3. Bestandsnutzer, echt ausgeführt

| Altzustand | Ergebnis |
|---|---|
| `master`-Manifest (alte `dashboard`/`sync`-Keys, ohne `send`/`ingest`) | lädt, Defaults greifen; `send on system` schreibt zurück, alle `${VAR}` roh, kein Secret im Manifest ✓ |
| `.env` mit `TOOLBOX_LOGGING_LEVEL=INFO` | eine Warnzeile je Prozess, ohne Wirkung ✓ |
| `.env` mit `OPENOBSERVE_ENDPOINT/USER/PASSWORD` (altes Senden mit Root-Login) | eine Zeile „no ingest token … (tb logs connect)“, Logs bleiben lokal, kein Crash ✓ |
| alte `Logs-main-…-INFO.log`, `Logs.info` (Okt. 2026) in `logs/` | nach Start + `tb logs cleanup` sha256-gleich, nicht gelöscht ✓ |
| alte Logs neben dem Paket (`<repo>/logs`, `site-packages/../logs`) | werden nicht mehr beschrieben, bleiben liegen (deine Vorgabe) |
| alter O2-Container `toolbox-openobserve`, Daten `./openobserve-data`, Port 5080 | nicht real geprüft (kein Image); belegt denselben Port wie `tb-openobserve` → in `03_verwendung` §5 dokumentiert |

## 4. Blockiert

**O2 v1.2.0 lässt sich hier nicht laden.**

| Quelle | Ergebnis |
|---|---|
| `public.ecr.aws/zinclabs/openobserve:v1.2.0` | Manifest ok, Layer liegen auf `d2glxqk2uabbnd.cloudfront.net` → vom Netz dieser Session gesperrt (403) |
| `openobserve/openobserve:v1.2.0` (Docker Hub, offiziell) | `429 Too Many Requests` (anonymes Limit), auch nach Pause |
| GitHub-Release-Binary | nur Git-Lesezugriff auf fremde Repos, keine Release-Dateien |

Damit fehlen: `server up` echt, Stream-Autoanlage, Token-Namenskollision, echtes Senden lokal und remote über TLS. Die Sender-Logik ist gegen einen echten lokalen HTTPS-Server (`FakeO2`, eigene CA) getestet, nicht gegen O2 selbst. → D12.

## 5. Alte Fehler, nicht behoben (außerhalb tb_logger, gleich in `master`)

1. `toolboxv2/__init__.py:129` legt `dist/` **im Paketordner** an → `PermissionError` beim Import, wenn der Nutzer den Installationsordner nicht schreiben darf (System-pip, read-only Image). `Dockerfile.toolbox` umgeht das nur, weil `/app` dem User gehört.
2. `installer.sh` Netzprüfung `curl https://1.1.1.1 || https://github.com`: Hinter einem Proxy, der beides ablehnt, bricht die Installation ab („No network“), obwohl PyPI erreichbar ist. Hier mit einem `curl`-Shim nur für diese Prüfung umgangen.
3. `installer.sh`: Mit `features:` + `[core]` in der Config wurden alle Extras gewählt (`cli,web,desktop,isaa,exotic`), erst `tb_features: core` wirkte. Ursache nicht untersucht.
4. Alle anderen Runner verwerfen weiterhin ihren Rückgabecode (wie F28, nur für `logs` behoben).

## 6. Entschieden 2026-12-16: D10 b, D11 b, D12 d

| # | Umsetzung | Test / Gegenprobe |
|---|---|---|
| D10 b → E21 | `_Terminal.format` → `Anonymizer.secrets()`; `start` gibt die Engine-Instanz (mit `.env`-Werten) weiter | `test_tb_logger_d10_d11` Terminal 2/2; ohne Fix 2 rot |
| D11 b → E22 | `settings._owner_only()` am Anfang von `ensure_salt` | dito `.env` 2/2; ohne Fix 1 rot (der zweite prüft, dass 0600 unberührt bleibt) |
| D12 d | Prüfskript für deinen Rechner: `scripts/o2_check.py` (§7) | — |

## 6a. Ursprüngliche Fragen

| # | Frage | Optionen | Empfehlung |
|---|---|---|---|
| D10 | Das **Terminal** zeigt Einträge roh (Token, E-Mail), die Datei anonymisiert (E7 gilt nur fürs Schreiben). Terminal-Ausgaben landen oft in Issues/Chats | a) so lassen · b) Secrets auch im Terminal schwärzen, Pseudonyme/IP nicht · c) Terminal wie Datei | **b** |
| D11 | Bestehende `.env` mit 0644 (alte Installer, F31) behalten ihren Modus, darin JWT-Secret und jetzt der Salt | a) so lassen, in Doku nennen · b) `tb_logger` setzt beim Schreiben des Salts 0600 und sagt es einmal | **b** |
| D12 | O2 echt prüfen (§4) | a) Host `d2glxqk2uabbnd.cloudfront.net` für diese Umgebung freigeben · b) Docker-Hub-Zugang als Secret · c) du gibst mir ein O2 (URL + Ingest-Token) · d) du führst ein Prüfskript lokal aus | **a** (dann lokal + remote mit eigener CA hier) |

## 7. Prüfskript `scripts/o2_check.py` (D12 d)

```bash
uv run python scripts/o2_check.py
```

| Punkt | Inhalt |
|---|---|
| Voraussetzung | Checkout dieses Branches, Docker läuft, Python 3.10+. Option `--image openobserve/openobserve:v1.2.0`, falls ECR langsam ist |
| Sicherheit | eigenes temporäres `TB_HOME`, freie Ports; bricht ab, wenn `tb-openobserve` schon existiert (wird nicht angefasst); räumt Container und Ordner weg (`--keep` lässt sie stehen) |
| Prüfungen (20) | 1 `server up` / Token / `status` · 2 Senden + Rücklesen per Search-API: Streams angelegt, genau einmal, anonymisiert, gleich der Datei · 3 O2 aus → kein Blockieren, einmal laut, Rückstand genau einmal · 4 `connect` erneut (Token-Name belegt), TLS mit eigener CA, falsche CA abgelehnt · 5 `server down` |
| Ergebnis | `o2_check_report.md`, ohne Passwort/Token (***), Home-Pfad als `~`. Bitte an mich zurück |
| Probelauf hier | gegen ein Fake-O2-Image (nachgebaut nach den O2-v1.2.0-Quellen: Ingest-Status, Token-API, Search, Streams): 20/20. Gegenprobe (Fake speichert doppelt + Anonymisierung abgeschaltet): 2.3, 2.4, 3.4, 4.4 FAIL ✓. Das prüft das Skript, nicht O2 |

**D13 (erledigt, s. §2):** Lehnt das echte O2 einen zweiten Token namens `tb-logger` ab (Fake: 400), kann sich eine **zweite Installation** nicht per `tb logs connect` an dasselbe O2 hängen. Dann Vorschlag: Token-Name je Installation (`tb-logger-<instance_id>`). Punkt 4.1 im Bericht zeigt es.

## Abschluss (Owner-Freigabe 2026-12-21)

| Punkt | Stand |
|---|---|
| Freigabe | OODA 5 vom Owner freigegeben nach F42 (2026-12-21) |
| Pflichtvorgaben (Start-Prompt) | TLS mit Zertifikatsprüfung ✓ (4.3–4.5 echt) · Zugangsdaten nur `.env` ✓ (1.3/1.4) · Anonymisierung vor dem Verlassen ✓ (2.4 echt, F41) · Senden je Kategorie schaltbar ✓ · O2 weg: kein Blockieren, einmal laut, Puffer auf Platte, nichts verworfen ✓ (3.1–3.4 echt) · lokal nachvollziehbar ✓ (2.5 O2 = Datei) |
| O2 echt | Owner-Rechner, Windows 11, `openobserve:v1.2.0`: `scripts/o2_check.py` 21/21 |
| Gates | jede Änderung: gleiche Suite, gleicher Befehl, neu rot 0 (Tabelle §1) |
| Eingefrorene Tests | 82/82; geändert nur mit Owner-OK: D16 (UTF-8) und Owner-Änderung im Fake-Docker |
| Außerhalb gefunden | F39 `strata.py` (vom Owner nachgereicht) · F42 isaa-Deadlock (Owner frei, behoben) · Profiler-Test `test_call_chain_integrity` 1× in 21 Läufen rot (offen, Owner) |

### Nachträge vom Owner-Rechner (nach Freigabe, Ergebnis wird hier ergänzt)

| Punkt | Stand |
|---|---|
| `installer.ps1 -Mode uv` mit lokalem Wheel (`TB_WHEEL`) | Owner: läuft durch; zu viele Fragen → I1 |
| I1 Installer-Fragen (Owner 2026-12-21) | beide Installer + Tauri-Kopien: Docker-Image-Liste raus (PS listete wegen `Out-String` alle Images); eine Frage `Use defaults? [Y/n]` vor Phase 0; Defaults: native, Module ohne exotic, `TB_ENV=production` nie gefragt (Config `environment:` gewinnt), Default-Pfad, bestehende Installation wird aktualisiert. `test_installer_defaults` 12/12, ohne Fix 11 rot |
| F52 | `installer.sh --yes` ohne Config: `tb_features_cfg: unbound variable` (bekannt seit WP3 §8.1, nie behoben). Default-Init oben. In I1 |
| F53 | `installer.sh` fehlte R9-BUG2 (expliziter `--path` gewinnt bei assume=yes), `installer.ps1` hatte ihn. Mit „Use defaults“ wäre `--path` still auf eine gefundene Installation umgebogen. Nachgezogen. In I1 |
| F54 | Discovery zählte ein `tb` aus Dev-venv/Source-Baum als Installation; mit Defaults = Update → `Fail: No install.manifest`. Jetzt nur Ordner mit `install.manifest`. In I1 |
| Windows: `python -m pytest toolboxv2/tb_logger/tests` | läuft beim Owner |
| F51 `/config`-Version | offen, klein |
