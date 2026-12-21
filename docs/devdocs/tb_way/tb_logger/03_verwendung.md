# tb_logger — Verwendung

```python
from toolboxv2 import tb_logger
```

## 1. Grundregeln

| Tu das | Nicht das |
|---|---|
| `tb_logger.get_logger()` oder `logging.getLogger("toolboxV2.<modul>")` | eigene Handler, `basicConfig`, eigene Logdateien |
| `log.error("x %s", wert)` (Formatierung im Logger) | f-Strings mit großen Objekten; Secrets bewusst loggen |
| Audit: `tb_logger.AuditLogger(log).log_action(user_id, action, resource, status, details)` | Audit als normale INFO-Zeile |
| Level im Manifest: `app.log_level` (Datei), `observability.terminal_level`, `--debug` | `TOOLBOX_LOGGING_LEVEL` (ohne Wirkung, warnt) |
| Zugangsdaten nur in `.env` (`${VAR}` im Manifest) | Token/Passwort ins Manifest schreiben |
| fremde Handler an eigene Logger hängen | Handler von `toolboxV2` ersetzen/entfernen (`handlers = […]`): legt das Schreiben bis zum nächsten `start()` still (F33) |
| Tests mit eigenem `TB_HOME`, die die App starten: nichts tun, `tests/conftest.py` stoppt tb_logger vor jedem `rmtree` des Ordners mit seinen Logs (F34). Für Tests außerhalb von `toolboxv2/tests`: `tb_logger.shutdown(1.0)` vor dem Löschen | den Ordner löschen, während der Logger-Thread hineinschreibt |

## 2. Lebenszyklus

| Phase | Aufruf | Wo heute |
|---|---|---|
| Start | `tb_logger.start(debug=...)` einmal; idempotent | `App.__init__` (`utils/toolbox.py`) |
| Betrieb | `get_logger()`; nach `fork` startet der Thread im Kind neu | überall |
| Vor wichtigen Schritten | `tb_logger.flush(timeout)` → `True` = nichts offen | optional |
| Ende | `tb_logger.shutdown()`: Queue immer ganz auf Platte, Senden ≤ 3 s (Debug 30 s). Auch per `atexit` | `App.exit` |

Wer tb_logger ohne App nutzt (Skript, Worker), ruft `start()` selbst auf. Vor `start` gehen Einträge nur ins Terminal und in die Queue.

## 3. CLI

| Befehl | Wirkung |
|---|---|
| `tb logs status` | je Kategorie: Senden an/aus, Größe, gesendet, offen, Fehler |
| `tb logs tail [cat] -n 50` / `tb logs show [cat] --since 1h [--json]` | lokale Einträge lesen |
| `tb logs send on\|off <system\|audit\|error>` | Senden schalten (ab dem nächsten Start). Einschalten schickt auch die lokale Historie (D6) |
| `tb logs flush` | jetzt senden, bis 30 s |
| `tb logs cleanup` | sofort aufräumen (nie Ungesendetes, `audit` nur bei `keep_audit: false`) |
| `tb logs server up\|down\|status` | O2 lokal per Docker (Image gepinnt, Daten `.data/openobserve`) |
| `tb logs connect <https://…> [--org]` | an ein O2 anbinden: legt das Ingestion-Token an, schreibt es in `.env` |

`tb logs` startet ohne App; der Rückgabecode ist 0 oder ≠ 0. `tb obs` gibt es nicht mehr (Hinweis, rc 2).

## 4. OpenObserve

| Fall | Schritte |
|---|---|
| lokal | `OPENOBSERVE_ROOT_PASSWORD=…` in `.env` → `tb logs server up` → Endpoint `http://127.0.0.1:5080` und Token werden gesetzt |
| remote | `tb logs connect https://o2.example.org` (fragt Admin-Login einmal, speichert nur das Ingestion-Token); eigene CA: `observability.ingest.ca_file` |
| http ohne TLS | nur Loopback oder Hosts in `ingest.allow_http_hosts` (z. B. Docker-Netz) |
| Container (ContainerManager) | O2-Modus setzt `ingest.endpoint` und `allow_http_hosts` selbst (`docker`/`host`/`external`) |

## 5. Betrieb und Bestandsnutzer

| Situation | Verhalten |
|---|---|
| `TB_HOME/logs` | Dev-Checkout `toolboxv2/logs`, Installer `<install>/logs`, Docker `/data/logs`; Dateien 0600 |
| `TB_HOME` nicht schreibbar (root-eigener Bind-Mount) | laut auf stderr, Einträge bleiben im Speicher, Salt nur für diesen Prozess; kein Crash. Fix: Mount dem Container-User geben (`chown 1000`) |
| alte Logs (`Logs-*.log`, `Logs.info`) | bleiben liegen, werden nicht gelesen, nicht gelöscht |
| alte `.env` mit `OPENOBSERVE_ENDPOINT/USER/PASSWORD` | Senden braucht jetzt ein Ingestion-Token: einmal `tb logs connect` (Meldung sagt es) |
| alter O2-Container `toolbox-openobserve` (vom entfernten `openobserve_setup.py`, Image `:latest` zum Zeitpunkt des Pulls, z. B. v0.60.0) | **nicht weiterverwenden**: vor v1.2.0 gibt es keine Ingestion-Tokens, `connect` bricht mit Versionshinweis ab (F49). Alten stoppen (`docker stop toolbox-openobserve`, Daten bleiben in seinem Volume), dann `tb logs server up` (frisches v1.2.0, legt Org `default` und Token an). Ein O2 ab v1.2.0 lässt sich mit `tb logs connect <url>` anbinden |
| `TOOLBOX_LOGGING_LEVEL` | einmal je Prozess Warnung, ohne Wirkung → Zeile aus `.env` löschen |
| `.env` für andere lesbar (alte Installer) | `start` setzt 0600 und sagt es einmal (E22) |
| Terminal | zeigt Einträge ohne Secrets (Key, Muster, `.env`-Werte); E-Mails/IPs bleiben lesbar (E21). Die Datei ist voll anonymisiert |
