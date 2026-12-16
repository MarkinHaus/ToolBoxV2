# tb_logger — Specs (OODA 2, freigegeben 2026-12-16)

Grundlage: `OODA1_analyse.md`. Diese Datei ist die Source of Truth. OODA 3 prüft genau diese Punkte. Die Wahlpunkte aus §12 hat der Owner am 2026-12-16 entschieden (E13–E20).

## 1. Entscheidungen

| # | Entscheidung | Quelle |
|---|---|---|
| E1 | Umfang: System-Log, Audit-Log, lokale Dateien + Rotation + Aufräumen, Anonymisierung, Senden an OpenObserve (O2), O2 lokal aufsetzen und remote anbinden, CLI `tb logs`. **Nicht**: DB, MinIO-Sync (→ tb_data), Abfragen (o2_intel), OTel, SocketHandler, HTTP-Server. | Prompt, OODA1 §6 1/9/11 |
| E2 | Paket wie tb_manifest: `toolboxv2/tb_logger/pyproject.toml`, Name `tb-logger`, Version 0.1.29, Import `toolboxv2.tb_logger`, uv-Workspace-Member, im Wheel. | Prompt |
| E3 | Abhängigkeiten: stdlib + `toolboxv2.tb_manifest`. Sonst kein Import aus toolboxv2. | 4 |
| E4 | **Ein** Hintergrund-Thread `tb-logger` mit eigener asyncio-Schleife schreibt **und** sendet. Der Aufrufer blockiert nie: `emit` = `SimpleQueue.put`. | 3 |
| E5 | **Nie verwerfen.** Die Queue hat keine Grenze. Die Logdatei ist der Sendepuffer, der Fortschritt steht als Byte-Offset. Ist das Netz weg, wächst nur die Datei. | 14 |
| E6 | Kategorien: `audit` (Eintrag hat `audit_action`), sonst `error` (Level ≥ ERROR), sonst `system`. Jeder Eintrag gehört zu genau einer, bestimmt **je Eintrag** (behebt C). Senden: `error` an, `system` und `audit` aus; jede Kategorie einzeln schaltbar. Lokal wird alles geschrieben. | 5 |
| E7 | Anonymisierung (§5) läuft **vor dem Schreiben**, also lokal und beim Senden gleich. Gesendet wird byte-genau, was in der Datei steht. | 2 |
| E8 | Remote nur `https://` mit Zertifikatsprüfung (`ssl.create_default_context()`, optional `ca_file`). Ohne TLS nur Loopback und `allow_http_hosts` (E14). | Prompt |
| E9 | Zugangsdaten nur aus `.env` über `${VAR}`. Senden nutzt ein O2-**Ingestion-Token** (`o2oi_…`, Basic `name:token`; O2 prüft nur den Token-Wert), das nur auf Ingest-Routen gilt. Das Root-Passwort braucht nur das Server-Setup. | 6, Beleg O2 v1.2.0 `src/api/common/src/auth/validator.rs:442` |
| E10 | Fehler sind laut: je Ursache **einmal** eine Zeile auf stderr, bei Erholung einmal „wieder ok“. Nie `except: pass`. Der Logger crasht die App nie. | Prompt |
| E11 | Die Audit-API bleibt gleich: `app.audit_logger.log_action(user_id, action, resource, status="SUCCESS", details=None, **kw)` (47 Aufrufe). `toolboxv2.get_logger()` bleibt. | 13 |
| E12 | Alte Logdateien und `Logs.info`: nichts tun, liegen lassen. Kein Code dafür. | 12 |

## 2. Paketaufbau

| Datei | Inhalt |
|---|---|
| `__init__.py` | Public API (§3), lädt lazy |
| `settings.py` | Manifest-Block (§8) → `LogSettings` (Dataclass), Salt |
| `record.py` | `LogRecord` → dict (§4), Kategorie |
| `anonymize.py` | Regeln §5 |
| `engine.py` | Thread, Queue, asyncio-Schleife, Batches (§6) |
| `files.py` | Dateinamen, Offsets, Rotation, Aufräumen, Sender-Lock |
| `sender.py` | HTTP/1.1-POST über `asyncio.open_connection(ssl=…)` (§7) |
| `audit.py` | `AuditLogger.log_action` |
| `openobserve.py` | O2 lokal per Docker, remote anbinden, Token anlegen (§9) |
| `cli.py` | `tb logs …` (§10) |
| `pyproject.toml`, `README.MD`, `specs.md`, `tests/` | |

## 3. Public API

| Funktion | Verhalten |
|---|---|
| `start(manifest=None, *, debug=False) -> logging.Logger` | idempotent. Richtet den Logger `toolboxV2` ein (fester Name, behebt B), startet den Thread. Ohne Argument: `tb_manifest.get_manifest()` |
| `get_logger() -> logging.Logger` | immer `logging.getLogger("toolboxV2")`. Vor `start` → nur Terminal-Handler, Einträge gehen trotzdem in die Queue |
| `flush(timeout=None) -> bool` | Queue komplett auf Platte; Senden bis Timeout. `True` = nichts mehr offen |
| `shutdown(timeout=None)` | `flush`, Thread beenden. Per `atexit` registriert. Was nicht gesendet ist, geht beim nächsten Start raus |
| Timeout `None` | 3 s, im Debug-Modus (`start(debug=True)`) 30 s (Owner, 2026-12-16) |
| `status() -> dict` | je Kategorie: Datei, Größe, gesendeter Offset, offen (Bytes), letzter Fehler, Senden an/aus |
| `AuditLogger(logger).log_action(...)` | E11; Daten unter `audit`, Kategorie `audit` |
| `LOGGER_NAME = "toolboxV2"` | ersetzt `loggerNameOfToolboxv2` |

Nach `os.fork` startet das Kind den Thread neu (`os.register_at_fork`).

## 4. Format (eine JSON-Zeile je Eintrag, UTF-8)

```json
{"_timestamp": 1765900000123456, "ts": "2026-12-16T10:00:00.123Z", "level": "ERROR", "cat": "error",
 "logger": "toolboxV2.mods.x", "msg": "...", "module": "x", "func": "f", "line": 12,
 "pid": 4711, "instance": "tbv2_main", "exc": "Traceback ...", "extra": {...},
 "audit": {"action": "LOGIN", "user": "u_3f2a…", "resource": "/auth", "status": "SUCCESS", "details": {}}}
```

- `_timestamp` in µs, damit O2 den Zeitpunkt übernimmt statt der Ankunftszeit.
- Kein Hostname. `instance` kommt aus `app.instance_id`.
- Nicht serialisierbare Werte werden zu `str()`.

## 5. Anonymisierung (lokal und beim Senden)

| Regel | Treffer | Ergebnis |
|---|---|---|
| Nutzer-ID | Keys `user_id`, `uid`, `user`, `username`, `email`, `sub`, `audit.user`; E-Mail-Muster in jedem Text | `u_` + HMAC-SHA256(salt, Wert)[:16 hex] (stabil je Installation) |
| IP | jedes gültige IPv4/IPv6 in Werten und Text (`ipaddress` prüft) | IPv4 → /24 (`192.168.1.0`), IPv6 → /48 (`2001:db8:1::`) |
| Home-Pfad | `Path.home()`, `/home/<n>`, `/Users/<n>`, `C:\Users\<n>` (auch mit `/`) | `~` |
| Secret nach Key | Key enthält (ohne Groß/klein) `password`, `passwd`, `pwd`, `secret`, `token`, `api_key`, `apikey`, `authorization`, `cookie`, `session`, `private_key`, `access_key`, `credential` | `[REDACTED]` |
| Secret nach Muster | `Bearer …`, `Basic …`, JWT `eyJ….….…`, `o2oi_…`, `sk-…`/`ghp_…`/`xox?-…`, URL `://user:pass@`, `key=value` mit Secret-Key im Text | Wert → `[REDACTED]` |
| Secret nach Wert | Werte aus der `.env` mit ≥ 8 Zeichen (E18) | `[REDACTED]` |

- Die Regeln gelten rekursiv für `msg`, `exc`, `extra`, `audit`.
- **Salt**: `TB_LOG_SALT` (32 Byte hex), pro Installation. Fehlt er beim Start, wird er erzeugt und mit `converter.append_env_vars` in `env_file()` geschrieben. Im Manifest steht nur `${TB_LOG_SALT:}`.

## 6. Hintergrund (Thread `tb-logger`)

| Schritt | Regel |
|---|---|
| Aufrufer | `Handler.emit`: Nachricht und Traceback rendern, `SimpleQueue.put`. Kein IO, kein Lock |
| Schreiben | Takt `flush_interval_ms` (200) oder 500 Einträge → anonymisieren → **ein** `write` je Datei und Batch (`O_APPEND`, ganze Zeilen). Das läuft synchron im Logger-Thread: Ein langsamer Datenträger verzögert nur den Thread, nie den Aufrufer |
| Datei | `logs_dir/<cat>-YYYY-MM-DD.jsonl` (UTC-Tag). Mehrere Prozesse hängen an dieselbe Datei an |
| Offset | `logs_dir/.send-state.json` `{datei: offset}`, atomar ersetzt nach jedem 2xx |
| Senden | nur ein Prozess sendet: der Halter von `logs_dir/.sender.lock` (Try-Lock, sonst nur schreiben). Je Kategorie mit Senden an: ab Offset ganze Zeilen bis `batch_max_kb` (1024) → **ein** POST. Ältere Tagesdateien zuerst |
| Antwort | 200 → Offset weiter. Steht `failed > 0` in der Antwort: einmal stderr, kein Retry (O2 schreibt Teile, Retry = Duplikate; Beleg O2 v1.2.0 `src/api/ingest/src/request/logs/ingest.rs:87`). 5xx/429/Netz → Backoff 1 s … 60 s, derselbe Batch. 401/403 → einmal stderr, Pause 5 min. 400 → Batch nach `logs_dir/rejected/<cat>-<tag>.jsonl`, einmal stderr, Offset weiter (E20) |
| Aufräumen | täglich und beim Start: Dateien älter als `max_age_days` oder über `max_size_mb` (älteste zuerst) löschen, **nie** ungesendete Teile, `audit` nur wenn `keep_audit: false` |
| Ende | `shutdown`: Queue immer komplett auf Platte (ohne Zeitgrenze). Senden höchstens 3 s, im Debug-Modus 30 s |

## 7. Sender (Option a)

`asyncio.open_connection(host, port, ssl=ctx, server_hostname=host)`. Danach `POST /api/{org}/{stream}/_json HTTP/1.1` mit `Host`, `Authorization: Basic`, `Content-Type: application/json`, `Content-Length`, `Connection: keep-alive`. Die Antwort wird nach Statuszeile, Headern und `Content-Length` bzw. `chunked` gelesen. Timeout je Request 10 s. Keine Weiterleitungen.

## 8. Manifest-Block (Änderung im tb_manifest-Schema)

```yaml
observability:
  terminal_level: WARNING          # Datei-Level = app.log_level (E15)
  salt: "${TB_LOG_SALT:}"
  send: {system: false, audit: false, error: true}
  ingest:
    endpoint: "${OPENOBSERVE_ENDPOINT:}"   # leer = nicht senden
    org: default
    user: "${OPENOBSERVE_INGEST_USER:}"
    token: "${OPENOBSERVE_INGEST_TOKEN:}"
    streams: {system: system_logs, audit: audit_logs, error: error_logs}   # Ziel-Stream in O2 je Kategorie (§8.1)
    verify_ssl: true
    ca_file: ""
    allow_http_hosts: []           # E14
    flush_interval_ms: 200
    batch_max_kb: 1024
  server:                          # nur für "tb logs server …"
    image: public.ecr.aws/zinclabs/openobserve:<gepinnt>
    port: 5080
    bind: 127.0.0.1
    data_dir: .data/openobserve
    root_email: "${OPENOBSERVE_ROOT_EMAIL:root@example.com}"
    root_password: "${OPENOBSERVE_ROOT_PASSWORD:}"
  cleanup: {max_age_days: 30, max_size_mb: 500, keep_audit: true}
  sync: …                          # unverändert, gehört tb_data
```

### 8.1 `streams`

Ein O2-Stream ist ein benannter Behälter für Logs in einer Organisation, etwa eine Tabelle (Beleg: O2-Doku `streams-in-openobserve.md`). Je Kategorie sendet tb_logger in einen eigenen Stream: `POST /api/{org}/{stream}/_json`. Getrennte Streams erlauben je Kategorie eine eigene Aufbewahrung (Retention), getrennte Suche und Rechte. Die Namen sind einstellbar, damit z. B. zwei Installationen getrennt oder bewusst gemeinsam schreiben. `system_logs`/`audit_logs` sind die bisherigen Namen.

Entfällt: `dashboard.flush_interval`, `slow_on_init`, `cleanup.enabled`, `cleanup.keep_levels`. `dashboard` siehe E13.

## 9. OpenObserve

| Befehl / Funktion | Verhalten |
|---|---|
| `server_up()` | `docker run` mit dem gepinnten Image, Port nur auf `bind`, Daten unter `resolve(data_dir)`. Root-Daten per `--env-file` (Datei 0600, danach gelöscht), nie als `-e` (sonst sichtbar in `ps`). Wartet auf `/healthz`. Legt ein Ingestion-Token an (`POST /api/{org}/ingestion-tokens`) und schreibt `OPENOBSERVE_INGEST_USER/TOKEN` in die `.env` |
| `server_down()`, `server_status()` | Container stoppen bzw. Status + Health |
| `connect(endpoint, org)` | Remote-O2: Admin-Daten per `getpass`, nie gespeichert; Token anlegen, in die `.env` schreiben, Endpoint ins Manifest |
| Remote-Empfang | Ein O2 auf einem Server = `server_up` dort, erreichbar über einen TLS-Reverse-Proxy (gehört tb_web/nginx). tb_logger terminiert kein TLS |

## 10. CLI `tb logs` (ersetzt `tb obs`, `--lm`, `--remove-logs`)

`status` · `tail [cat] [-n]` · `show [cat] [--since]` · `send on|off <cat>` · `flush` · `cleanup` · `server up|down|status` · `connect <endpoint>`

## 11. Migration (OODA 4)

| Weg damit | Ersatz |
|---|---|
| `utils/system/tb_logger.py`, `observability_adapter.py`, `openobserve_setup.py`, `clis/observability_helper.py` | `tb_logger` |
| `App.set_logger` (Prefix-Heuristik), `_setup_observability`, `observability_health_check_and_anabel`, `_schedule_log_cleanup`, `setup_log_sync`, `log_db` (E17) | `tb_logger.start()` in `App.__init__`, `shutdown` beim Exit |
| `toolboxv2/__init__.py`, `utils/__init__.py`, `utils/system/__init__.py`, `types.py` + 9 Direktimporte | Import aus `toolboxv2.tb_logger` |
| `features/*.yaml`, `atomic_icli.json` | Dateilisten |
| `test_logger.py`, `test_auth_*` (`MagicMock` als audit_logger) | anpassen |
| Root-`pyproject.toml` | Member + `[tool.uv.sources]` + Test-Exclude |

## 12. Entschieden aus den Wahlpunkten (Owner, 2026-12-16: Empfehlungen angenommen)

| # | Entscheidung |
|---|---|
| E13 (V1) | `observability.dashboard` bleibt nur für Lese-Tools (o2_intel, Web-UI, ContainerManager); `verify_ssl` Default `true`. Senden nutzt nur `ingest` |
| E14 (V2) | http ohne TLS nur für Loopback und für Hosts in `ingest.allow_http_hosts`; ContainerManager trägt das Container-Netz ein (z. B. `o2`) |
| E15 (V3) | Level: Datei = `app.log_level`, Terminal = `terminal_level`, `--debug` → DEBUG. `TOOLBOX_LOGGING_LEVEL` → einmal Warnung, ohne Wirkung. Die Prefix-Heuristik entfällt |
| E16 (V4) | `--lm`, `--remove-logs`, `edit_log_files`, `unstyle_log_files` werden gelöscht, Ersatz `tb logs` |
| E17 (V5) | `App.log_db` wird nicht mehr angelegt |
| E18 (V6) | Werte aus der `.env` mit ≥ 8 Zeichen werden zusätzlich wörtlich geschwärzt |
| E19 (V7) | Mehrere Prozesse: gemeinsame Tagesdatei, genau ein Sender per `.sender.lock` |
| E20 (V8) | Von O2 mit 400 abgelehnter Batch → `rejected/`, einmal laut, weiter |

## 13. Tests (OODA 3, `tb_logger/tests/`, unittest)

| Datei | prüft |
|---|---|
| `test_record.py` | Format §4, Kategorie je Eintrag (C), fester Name (B) |
| `test_anonymize.py` | jede Zeile §5 mit echten Beispieldaten **und** Gegenprobe (ähnliche Werte bleiben unverändert) |
| `test_engine.py` | `emit` blockiert nicht (Platte und Netz langsam), Batches, `flush`/`shutdown`, nie verwerfen, Fork |
| `test_files.py` | Pfad `TB_HOME/logs`, Offsets, Rotation, Aufräumen ohne Verlust ungesendeter Teile, Lock (2 Prozesse) |
| `test_send.py` | echter lokaler HTTPS-Server (eigene CA): 200/Teilfehler/5xx/401/400, Backoff, stderr genau einmal, Offset; Zertifikat falsch → kein Senden |
| `test_settings.py` | Manifest-Block, `${VAR}`, Salt erzeugen, keine Secrets im Manifest |
| `test_audit.py` | `log_action`-Signatur, Pseudonym |
| `test_openobserve.py` | `docker` als Programmgrenze (Fake-Executable im PATH): Argumente ohne Passwort, `--env-file` 0600 und danach gelöscht; Token-API gegen lokalen Server |
| `test_isolation.py` | lädt nur `tb_logger*` + `tb_manifest*` |

Doubles nur an Prozessgrenzen (Uhr, Netz über einen echten Server, `docker`). Ab Ende OODA 3 eingefroren.

## 14. Präzisierungen aus OODA 3 (von den Tests festgelegt)

| # | Festlegung |
|---|---|
| P1 | `start()` liest `get_manifest()`: `app.log_level`, `app.instance_id`, `paths.logs_dir`, `observability.*`. Danach `start()` ohne Wirkung bis `shutdown()`; nach `shutdown()` startet `start()` neu |
| P2 | Ein Handler hängt schon beim Import an `toolboxV2`: Einträge vor `start()` werden gepuffert und beim Start geschrieben |
| P3 | Datei = `<logs_dir>/<cat>-YYYY-MM-DD.jsonl`, Tag = UTC-Tag von `record.created`. Ablehnungen: `<logs_dir>/rejected/<cat>-YYYY-MM-DD.jsonl` |
| P4 | `anonymize.Anonymizer(salt, secret_values=()).apply(obj)` gibt eine Kopie zurück, ändert die Eingabe nicht. `.pseudonym(v)` = `"u_" + hmac_sha256(salt, str(v)).hexdigest()[:16]`. Reihenfolge: Secrets (Key, Muster, Wert) → Home-Pfade → E-Mail → IP |
| P5 | Secret-Key = Key in Wortteile zerlegt (`_`, `-`, `.`, camelCase, klein): ein Teil ∈ {password, passwd, pwd, secret, secrets, credential, credentials, authorization, cookie, cookies}; oder Paar/Wort apikey, privatekey, accesskey, secretkey (`api_key`, `apiKey`, `aws_access_key_id`); oder **letzter** Teil ∈ {token, session, sessionid}. Also nicht: `max_tokens`, `session_count`, `secretary` |
| P6 | Muster-Mindestlängen: Bearer/Basic ≥ 8, `o2oi_` ≥ 8, `sk-` ≥ 20, `ghp_` ≥ 20, `xox?-` ≥ 10 Zeichen. IPs nur als ganzes Token mit gültigen Oktetten (`ipaddress`). Home-Pfad nur am Pfadanfang (`/home/x`, nicht `/var/home/x`) |
| P7 | Secret-Werte (E18) = Werte aus `env_file()` mit ≥ 8 Zeichen + aufgelöste `${VAR}`-Werte aus `observability` (`ingest.token`, `ingest.user`, `salt`) |
| P8 | Salt fehlt → `secrets.token_hex(32)` per `append_env_vars` in `env_file()` und in `os.environ` |
| P9 | stderr-Zeilen beginnen mit `[tb_logger] `. Je Ursache und Kategorie eine Zeile, je Erholung eine. Die Warnung zu `TOOLBOX_LOGGING_LEVEL` kommt einmal je Prozess |
| P10 | `status()[cat]` = `{file, size, sent, pending, failures, last_error, send}`; `last_error` ist `""` nach Erfolg |
| P11 | Zeitsteuerung des Threads nur über `time.monotonic`; `time.time` nur für Zeitstempel |
| P12 | Wer den Sender-Lock nicht hält, versucht ihn jede Sekunde neu (übernimmt, wenn der Halter endet) |
| P13 | `openobserve`: `server_up() -> {running, healthy, endpoint}`, `server_down()`, `server_status() -> {running, healthy}`, `connect(endpoint, org, *, admin_user, admin_password)`, Fehler `ServerSetupError`. Container `tb-openobserve`; `server_status` nutzt `docker inspect tb-openobserve` (JSON). `--env-file` mit `KEY=wert` ohne Quotes. Token-Name `tb-logger`. `server_up` setzt ein leeres `ingest.endpoint` auf `http://127.0.0.1:<port>`; `connect` lehnt http für Nicht-Loopback ab |
| P14 | `cli.main(argv) -> int` bekommt argv nach `tb logs`. `send on <cat>` / `send off <cat>` speichert per `save_manifest` (P9 tb_manifest: `${VAR}` bleibt) |
| P15 | Feste Test-Zertifikate `tests/certs/` (eigene CA, 100 Jahre, Schlüssel der CA verworfen) |

## 14. Präzisierungen aus OODA 3 (von den Tests festgelegt)

| # | Festlegung |
|---|---|
| P1 | `start()` liest `get_manifest()`: `app.log_level`, `app.instance_id`, `paths.logs_dir`, `observability.*`. Danach `start()` ohne Wirkung bis `shutdown()`; nach `shutdown()` startet `start()` neu |
| P2 | Ein Handler hängt schon beim Import an `toolboxV2`: Einträge vor `start()` werden gepuffert und beim Start geschrieben |
| P3 | Datei = `<logs_dir>/<cat>-YYYY-MM-DD.jsonl`, Tag = UTC-Tag von `record.created`. Ablehnungen: `<logs_dir>/rejected/<cat>-YYYY-MM-DD.jsonl` |
| P4 | `anonymize.Anonymizer(salt, secret_values=()).apply(obj)` gibt eine Kopie zurück, ändert die Eingabe nicht. `.pseudonym(v)` = `"u_" + hmac_sha256(salt, str(v)).hexdigest()[:16]`. Reihenfolge: Secrets (Key, Muster, Wert) → Home-Pfade → E-Mail → IP |
| P5 | Secret-Key = Key in Wortteile zerlegt (`_`, `-`, `.`, camelCase, klein): ein Teil ∈ {password, passwd, pwd, secret, secrets, credential, credentials, authorization, cookie, cookies}; oder Paar/Wort apikey, privatekey, accesskey, secretkey (`api_key`, `apiKey`, `aws_access_key_id`); oder **letzter** Teil ∈ {token, session, sessionid}. Also nicht: `max_tokens`, `session_count`, `secretary` |
| P6 | Muster-Mindestlängen: Bearer/Basic ≥ 8, `o2oi_` ≥ 8, `sk-` ≥ 20, `ghp_` ≥ 20, `xox?-` ≥ 10 Zeichen. IPs nur als ganzes Token mit gültigen Oktetten (`ipaddress`). Home-Pfad nur am Pfadanfang (`/home/x`, nicht `/var/home/x`) |
| P7 | Secret-Werte (E18) = Werte aus `env_file()` mit ≥ 8 Zeichen + aufgelöste `${VAR}`-Werte aus `observability` (`ingest.token`, `ingest.user`, `salt`) |
| P8 | Salt fehlt → `secrets.token_hex(32)` per `append_env_vars` in `env_file()` und in `os.environ` |
| P9 | stderr-Zeilen beginnen mit `[tb_logger] `. Je Ursache und Kategorie eine Zeile, je Erholung eine. Die Warnung zu `TOOLBOX_LOGGING_LEVEL` kommt einmal je Prozess |
| P10 | `status()[cat]` = `{file, size, sent, pending, failures, last_error, send}`; `last_error` ist `""` nach Erfolg |
| P11 | Zeitsteuerung des Threads nur über `time.monotonic`; `time.time` nur für Zeitstempel |
| P12 | Wer den Sender-Lock nicht hält, versucht ihn jede Sekunde neu (übernimmt, wenn der Halter endet) |
| P13 | `openobserve`: `server_up() -> {running, healthy, endpoint}`, `server_down()`, `server_status() -> {running, healthy}`, `connect(endpoint, org, *, admin_user, admin_password)`, Fehler `ServerSetupError`. Container `tb-openobserve`; `server_status` nutzt `docker inspect tb-openobserve` (JSON). `--env-file` mit `KEY=wert` ohne Quotes. Token-Name `tb-logger`. `server_up` setzt ein leeres `ingest.endpoint` auf `http://127.0.0.1:<port>`; `connect` lehnt http für Nicht-Loopback ab |
| P14 | `cli.main(argv) -> int` bekommt argv nach `tb logs`. `send on <cat>` / `send off <cat>` speichert per `save_manifest` (P9 tb_manifest: `${VAR}` bleibt) |
| P15 | Feste Test-Zertifikate `tests/certs/` (eigene CA, 100 Jahre, Schlüssel der CA verworfen) |
