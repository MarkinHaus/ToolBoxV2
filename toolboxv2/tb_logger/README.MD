# tb_logger

System- und Audit-Log der ToolBox: lokal in `TB_HOME/logs`, anonymisiert, optional an OpenObserve (O2).

## Aufgabengebiet

- **Logger** `toolboxV2` (fester Name), ein Hintergrund-Thread `tb-logger`. Der Aufrufer blockiert nie.
- **Dateien**: `logs_dir/<cat>-YYYY-MM-DD.jsonl` (UTC-Tag), Kategorien `system`, `audit`, `error`. Aufräumen beim Start und täglich, nie Ungesendetes.
- **Anonymisierung vor dem Schreiben**: Nutzer-IDs gehasht mit Salt, IPs gekürzt, Home-Pfade → `~`, Secrets geschwärzt (Key, Muster, `.env`-Werte).
- **Senden** je Kategorie schaltbar (Default: nur `error`), nur https mit Zertifikatsprüfung (http nur Loopback/`allow_http_hosts`), O2-Ingestion-Token aus `.env`.
- **O2 aufsetzen**: lokal per Docker (`tb logs server up`), remote anbinden (`tb logs connect`).

Nicht hier: DB, MinIO-Sync (tb_data), Abfragen (o2_intel), HTTP-Server.

## Public API (Kurzform)

```python
from toolboxv2 import tb_logger
log = tb_logger.start()                 # liest das Manifest; idempotent
tb_logger.get_logger().error("x")       # = logging.getLogger("toolboxV2")
tb_logger.AuditLogger(log).log_action("user_42", "LOGIN", "/auth")
tb_logger.flush(); tb_logger.status(); tb_logger.shutdown()
```

CLI: `tb logs status | tail [cat] [-n] | show [cat] [--since] | send on|off <cat> | flush | cleanup | server up|down|status | connect <endpoint>`

## Status

- [x] OODA 1 Analyse — [OODA1_analyse.md](OODA1_analyse.md)
- [x] OODA 2 Specs — [specs.md](specs.md)
- [x] OODA 3 Tests — `tests/` (eingefroren, Änderungen nur mit OK)
  `python -m unittest discover -s toolboxv2/tb_logger/tests -t .`
- [x] OODA 4 Implementierung + Migration — [OODA4_bericht.md](OODA4_bericht.md) (D1–D9 freigegeben)
- [ ] OODA 5 Betrieb — [OODA5_bericht.md](OODA5_bericht.md) (D10–D16 erledigt; O2 echt 21/21 auf dem Owner-Rechner; offen: `installer.ps1`, Windows-Suite, Freigabe) · Doku: `docs/devdocs/tb_way/tb_logger/`
