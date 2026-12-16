# tb_logger — Aufbau und Zweck

> Source of Truth: `toolboxv2/tb_logger/specs.md`. Diese Seite erklärt sie, sie ersetzt sie nicht.

## Zweck

`tb_logger` ist das System- und Audit-Log der ganzen ToolBox:

1. **Lokal**: jeder Eintrag als JSON-Zeile in `TB_HOME/logs` (über `tb_manifest`), anonymisiert, rotiert und aufgeräumt.
2. **Remote**: optional an OpenObserve (O2), je Kategorie schaltbar, nur über TLS mit Zertifikatsprüfung.

Nicht drin: DB-Logging, MinIO-Sync (→ tb_data), Abfragen (o2_intel), OTel, HTTP-Server.

## Paketform

- Ordner `toolboxv2/tb_logger/` mit eigener `pyproject.toml` (`tb-logger`, Version wie toolboxv2), uv-Workspace-Member, im toolboxv2-Wheel. Tests sind nicht im Wheel.
- Import: `from toolboxv2 import tb_logger`.
- Abhängigkeiten: nur stdlib und `tb_manifest`. Eigener HTTP/1.1-Client (asyncio + `ssl`).

## Module

| Datei | Aufgabe |
|---|---|
| `__init__.py` | Public API: `start`, `get_logger`, `flush`, `shutdown`, `status`, `AuditLogger`; `atexit`, Neustart nach `fork` |
| `engine.py` | Thread `tb-logger` mit asyncio-Loop: Schreiber + Sender; Backoff, Pausen, „einmal laut“ |
| `record.py` | `LogRecord` → Eintrag (Format §4), Kategorie je Eintrag |
| `anonymize.py` | Pseudonyme (HMAC + Salt), IP kürzen, Home-Pfade → `~`, Secrets nach Key/Muster/Wert |
| `files.py` | Tagesdateien, `O_APPEND` 0600, Offsets `.send-state.json`, Aufräumen, `.sender.lock` |
| `sender.py` | Endpunkt prüfen (https, CA), HTTP-Client mit Keep-Alive |
| `settings.py` | Manifest-Block `observability` lesen, Salt sicherstellen, `say()` für stderr |
| `audit.py` | `AuditLogger` (alte Signatur bleibt) |
| `openobserve.py` | `tb logs server up/down/status` (Docker), `tb logs connect` (Token anlegen) |
| `cli.py` | `tb logs …` |

## Datenfluss

```
logger.error(...)  ── emit: rendern + SimpleQueue.put (kein IO) ──▶ Queue
Thread tb-logger:
  Schreiber (alle 200 ms / 500 Einträge): ANSI weg → anonymisieren → 1 append je Datei
  Sender (nur Halter von .sender.lock): ab Offset ganze Zeilen → POST /api/{org}/{stream}/_json
                                          → 2xx: Offset weiter   → Fehler: Backoff, Datei bleibt Puffer
```

Die Logdatei **ist** der Sendepuffer. Nichts wird verworfen; was nicht gesendet ist, geht beim nächsten Start raus.

## Kategorien und Dateien

| Kategorie | Wann | Senden (Default) | Datei |
|---|---|---|---|
| `audit` | `AuditLogger.log_action`; immer geschrieben, auch unter `app.log_level` | aus | `logs/audit-YYYY-MM-DD.jsonl` |
| `error` | Level ≥ ERROR | **an** | `logs/error-YYYY-MM-DD.jsonl` |
| `system` | alles andere ≥ `app.log_level` | aus | `logs/system-YYYY-MM-DD.jsonl` |

Daneben in `logs/`: `.send-state.json`, `.sender.lock`, `rejected/` (von O2 mit 400 abgelehnte Batches).

## Fehler sind laut

Je Ursache **eine** Zeile `[tb_logger] …` auf stderr, bei Erholung eine „works again“. Der Logger crasht die App nie: Platte voll, `TB_HOME` nicht schreibbar, O2 weg → Meldung + definierter Rückfall.
