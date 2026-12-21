# Logging (`tb_logger`)

ToolBoxV2 loggt über **ein** Paket: `toolboxv2.tb_logger`. Es schreibt lokal in `TB_HOME/logs`,
anonymisiert vor dem Schreiben und sendet auf Wunsch je Kategorie an OpenObserve (O2).
Die App blockiert dabei nie: Ein Hintergrund-Thread `tb-logger` schreibt und sendet.

Entwickler-Doku (Aufbau, Regeln, Tests): `docs/devdocs/tb_way/tb_logger/`. Verbindlich: `toolboxv2/tb_logger/specs.md`.

## Kurz

```python
from toolboxv2 import tb_logger

log = tb_logger.get_logger()          # Logger "toolboxV2"; Untermodule: logging.getLogger("toolboxV2.<modul>")
log.info("Nutzer %s angemeldet", user_id)
log.error("Upload fehlgeschlagen", exc_info=True)

tb_logger.AuditLogger(log).log_action(user_id, "LOGIN", "/auth/login", "SUCCESS", {"ip": ip})
```

In der App startet `App.__init__` den Logger, `App.exit` beendet ihn. Skripte und Worker ohne App rufen
`tb_logger.start()` selbst auf; `shutdown()` läuft zusätzlich per `atexit`.

## API

| Aufruf | Wirkung |
|---|---|
| `get_logger()` | Logger `toolboxV2`. Schon vor `start()` nutzbar: Einträge gehen ins Terminal und werden gepuffert |
| `start(manifest=None, *, debug=False)` | liest das Manifest, setzt Level, räumt auf, startet den Thread. Mehrfach aufrufen ist ohne Wirkung |
| `flush(timeout=None) -> bool` | schreibt alles und sendet Offenes; `True` = nichts mehr offen |
| `shutdown(timeout=None)` | Queue immer ganz auf Platte; Senden bis 3 s (Debug 30 s). Ungesendetes geht beim nächsten Start raus |
| `status() -> dict` | je Kategorie `file, size, sent, pending, failures, last_error, send` |
| `AuditLogger(log).log_action(user_id, action, resource, status="SUCCESS", details=None)` | Audit-Eintrag (Kategorie `audit`) |

## Kategorien und Dateien

| Kategorie | Was | Datei |
|---|---|---|
| `system` | alles unter ERROR | `TB_HOME/logs/system-YYYY-MM-DD.jsonl` |
| `error` | ab ERROR (mit Traceback) | `TB_HOME/logs/error-YYYY-MM-DD.jsonl` |
| `audit` | `AuditLogger.log_action` | `TB_HOME/logs/audit-YYYY-MM-DD.jsonl` |

Eine Zeile = ein JSON-Objekt: `_timestamp` (µs, UTC), `level`, `logger`, `msg`, `instance`, …;
Audit zusätzlich `audit: {action, user, resource, status, details}`. Tag = UTC-Tag. Dateien 0600.
Von O2 abgelehnte Batches landen in `logs/rejected/`. Die Logdatei ist zugleich der Sendepuffer:
Bei Ausfall des Ziels geht nichts verloren, es wird nachgesendet.

## Anonymisierung (vor dem Schreiben, also lokal **und** beim Senden)

| Was | Wird zu |
|---|---|
| Secrets nach Key (`password`, `token`, `api_key`, …) und nach Muster (`Bearer …`, `sk-…`, `ghp_…`, …), Werte aus `.env` ab 8 Zeichen | `[REDACTED]` |
| Nutzer-IDs, E-Mails | Pseudonym `u_<hmac>` (Salt `TB_LOG_SALT` in `.env`, wird beim ersten Start angelegt) |
| IPv4 | auf /24 gekürzt |
| Home-Pfade | `~` |

Das Terminal zeigt Einträge ohne Secrets; E-Mails und IPs bleiben dort lesbar.

## Konfiguration (`tb-manifest.yaml`)

```yaml
app:
  log_level: INFO                 # Level der Datei
observability:
  terminal_level: WARNING
  salt: "${TB_LOG_SALT:}"
  send: {system: false, audit: false, error: true}   # nur wirksam mit ingest.endpoint
  ingest:
    endpoint: "${OPENOBSERVE_ENDPOINT:}"             # leer = nichts senden
    org: default
    user: "${OPENOBSERVE_INGEST_USER:}"
    token: "${OPENOBSERVE_INGEST_TOKEN:}"
    streams: {system: system_logs, audit: audit_logs, error: error_logs}
    verify_ssl: true
    ca_file: ""                   # eigene CA (PEM)
    allow_http_hosts: []          # http ohne TLS nur Loopback oder diese Hosts
  server:                         # nur für `tb logs server`
    image: <gepinnte Version>
    port: 5080
    bind: 127.0.0.1
    data_dir: .data/openobserve
    root_email: "${OPENOBSERVE_ROOT_EMAIL:root@example.com}"
    root_password: "${OPENOBSERVE_ROOT_PASSWORD:}"
  cleanup: {max_age_days: 30, max_size_mb: 500, keep_audit: true}
```

Zugangsdaten stehen nur in `.env` (im Manifest als `${VAR}`). `--debug` setzt Datei und Terminal auf DEBUG.
`observability.sync` gehört zu tb_data, `observability.dashboard` nutzt nur `o2_intel`; tb_logger liest beide nicht.

## CLI `tb logs`

| Befehl | Wirkung |
|---|---|
| `tb logs status` | je Kategorie: Senden an/aus, Größe, gesendet, offen, Fehler |
| `tb logs tail [system\|audit\|error] [-n 20]` | letzte Einträge |
| `tb logs show [cat] [--since 1h\|30m\|2d\|ISO] [--json]` | Einträge seit einem Zeitpunkt |
| `tb logs send on\|off <cat>` | Senden schalten (speichert ins Manifest) |
| `tb logs flush` | jetzt schreiben und senden (bis 30 s) |
| `tb logs cleanup` | sofort aufräumen: nie Ungesendetes, `audit` nur bei `keep_audit: false` |
| `tb logs server up\|down\|status` | lokales O2 in Docker (Container `tb-openobserve`) |
| `tb logs connect <url> [--org default]` | an ein vorhandenes O2 anbinden: legt mit dem Admin-Login einmal ein Ingestion-Token `tb-logger-<instance_id>-<8 hex>` an (eigener Name je Installation; nur das Token wird gespeichert, in `.env`). `--org` ist der *Identifier* einer vorhandenen Organisation; gibt es sie nicht, nennt die Meldung die vorhandenen |

## OpenObserve

| Fall | Schritte |
|---|---|
| neu, lokal | `OPENOBSERVE_ROOT_PASSWORD=…` in `.env` → `tb logs server up` → Endpoint und Token werden gesetzt → `tb logs send on system` |
| vorhandenes O2 ab v1.2.0 weiterverwenden | `tb logs connect <url>` (Admin-Login des O2) → `tb logs send on …`. Kein zweiter Container nötig |
| alter Container `toolbox-openobserve` (früher `:latest`, z. B. v0.60.0) | zu alt (keine Ingestion-Tokens): `docker stop toolbox-openobserve` (Daten bleiben im Volume), dann `tb logs server up` (installiert v1.2.0) |
| remote | `tb logs connect https://o2.example.org`; eigene CA in `ingest.ca_file` |
| Ziel nicht erreichbar | App läuft weiter, **eine** Meldung auf stderr, Einträge bleiben in der Datei und gehen später raus |

## Umstellung vom alten Logging

| Alt | Neu |
|---|---|
| `setup_logging(...)`, `toolboxv2.setup_logging` | entfällt; `tb_logger.start()` (die App macht das) |
| `toolboxv2.utils.system.tb_logger` (Handler, MobileDB, `LogSyncManager`) | `toolboxv2.tb_logger`; DB- und MinIO-Teile entfallen |
| `edit_log_files`, `unstyle_log_files`, `tb --lm`, `--remove-logs` | `tb logs show/tail/cleanup` |
| `tb obs …`, `observability_helper`, `openobserve_setup`, `observability_adapter` | `tb logs server …` / `tb logs connect …` |
| `TOOLBOX_LOGGING_LEVEL` | `app.log_level` im Manifest (die alte Variable warnt einmal, ohne Wirkung) |
| `OPENOBSERVE_ENDPOINT/USER/PASSWORD` als Sende-Login | Ingestion-Token per `tb logs connect` |
| alte Dateien `Logs-*.log` | bleiben liegen, werden weder gelesen noch gelöscht |
