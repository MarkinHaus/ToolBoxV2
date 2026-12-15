# Start-Prompt: tb_logger

> In eine neue Session kopieren. Ab „---“ ist das der Prompt.

---

Wir bauen `tb_logger` als internes Paket der ToolBox, nach dem TB-Weg. Bevor du eine Zeile Code schreibst oder kopierst, lies:

1. `docs/devdocs/tb_way/AGENTS.md` und `README.md`: Ablauf, Gates, Regeln
2. `docs/devdocs/testing_guide.md`
3. `docs/devdocs/tb_way/tb_manifest/*`: Pfade, Manifest, Lebenszyklus (tb_logger nutzt tb_manifest)

Führe mich erst durch die Entwicklung, bevor gebaut wird. Aufgabenbereiche, Funktionen und Vorgehen werden genau festgehalten, in einer Source of Truth (`tb_logger/specs.md`).

## Ziel

`tb_logger` ist ein eigenes uv-Paket in `toolboxv2/tb_logger/`, aufgebaut wie `tb_manifest`:
- eigene `pyproject.toml`, gleiche Version wie toolboxv2
- uv-Workspace-Member, im toolboxv2-Wheel enthalten
- Import `toolboxv2.tb_logger`
- Tests in `tb_logger/tests/`

`tb_logger` ersetzt die Logging-Teile, die heute verstreut sind.

## Aufgabenbereich

| Gehört zu tb_logger | Gehört **nicht** zu tb_logger |
|---|---|
| System-Logging (Logger, Formate, Level, Dateien) | alles DB-Spezifische: `MobileDBLogHandler`, `set_log_db`/`get_log_db`, `LogSyncManager` (MinIO), Blob-Listen |
| Audit-Logging (wer hat was wann getan) | Speicherung in einer Datenbank |
| Lokale Persistenz im `logs`-Ordner unter `TB_HOME` (über `tb_manifest`), **unabhängig von jeder Datenbank**; Rotation und Aufräumen (`LogCleanupConfig`) | HTTP-Server, Worker (tb_web), Kommunikation (tb_com) |
| OpenObserve aufsetzen (lokal) oder anbinden (remote) | |
| Senden von Logs, Audit, Fehlern und Telemetrie an OpenObserve, lokal oder remote | |

## Pflicht: Senden muss sauber, sicher und anonymisierbar sein

Jeder Punkt wird in OODA 2 entschieden und in OODA 3 getestet:

- Remote nur über TLS mit Zertifikatsprüfung. Zugangsdaten kommen aus `.env`/Secrets, nie im Klartext aus dem Manifest oder aus Logs.
- Vor dem Verlassen des Geräts wird anonymisiert bzw. pseudonymisiert:
  - Nutzer-IDs gehasht mit Salt
  - IPs gekürzt
  - Home-Pfade ersetzt
  - Secrets und Tokens geschwärzt, nach Key **und** nach Muster
- Senden ist je Kategorie (system, audit, error, telemetry) einzeln ein- und ausschaltbar. Default klären.
- Ist das Ziel nicht erreichbar, blockiert oder crasht die App nicht. Es gibt einen begrenzten lokalen Puffer, die Meldung kommt **einmal** laut auf stderr, nie still.
- Was gesendet wird, ist lokal nachvollziehbar.

## Bestand, den OODA 1 vollständig lesen muss

- `utils/system/tb_logger.py` (≈1300 Zeilen: Formatter, Handler, `AuditLogger`, `setup_logging`, Live-Observability)
- `utils/system/observability_adapter.py`, `utils/system/openobserve_setup.py`, `utils/clis/observability_helper.py`
- `flows/exotic/o2_intel.py`, OpenObserve-Teile in `mods/ContainerManager/`
- `utils/toolbox.py` (`_setup_observability`), `__main__.py`
- Schema `tb_manifest/schema.py`: `ObservabilityConfig`, `ObservabilitySyncConfig`, `ObservabilityDashboardConfig`, `LogCleanupConfig`
- `toolboxv2/tb_logger/README.MD` (Stub)
- Hinweis zum Prüfen: Im Checkout liegen Logdateien unter `<repo>/logs/` statt unter `TB_HOME`. Das deutet auf Pfade relativ zu `cwd` hin.

## Ablauf (OODA, jeder Schritt mit meiner Freigabe)

1. **OODA 1 – Analyse:** Ist-Zustand, alle Aufrufer (`git grep`), Pfade, Envs, Brüche, DB-Abhängigkeiten. Fragen an mich mit Optionen und Empfehlung. Mindestens diese:
   - Wohin wandern die DB-Teile (tb_data oder weg)?
   - Wird auch lokal anonymisiert?
   - Gibt es einen Hintergrund-Flusher (Thread) oder bleibt das Paket passiv?
   - Welche Abhängigkeiten sind erlaubt?
2. **OODA 2 – Specs:** Wir entscheiden zusammen; du bringst Optionen, ich bringe mein Wissen über die TB. Ergebnis: `specs.md` mit Entscheidungen, API, Lebenszyklus (Start → Flush → Shutdown), Datenschutzregeln.
3. **OODA 3 – Tests** nach Testing-Guide, im Ordner `tb_logger/tests/`:
   - Ideen der besten bestehenden Tests übernehmen, **nicht abschreiben**.
   - Netz über einen echten lokalen HTTP-Server, nicht über Mocks.
   - Die Anonymisierung wird mit echten Beispieldaten geprüft, jeweils mit Gegenprobe.
   - Nach meiner Freigabe sind die Tests eingefroren. Ändern nur mit meinem ausdrücklichen OK.
4. **OODA 4 – Implementierung:** bis die Tests grün sind. Alle Aufrufer umstellen, alte Teile löschen, betroffene alte Tests anpassen. Baseline-Vergleich: neu rot = 0.
5. **OODA 5 – Betrieb:**
   - Wheel, Installer, Docker
   - OpenObserve lokal und remote, mit echtem Senden
   - Bestandsnutzer (alte Logdateien, alte Envs)
   - Zum Schluss die tb_way-Doku für tb_logger (Aufbau, Entwickeln & Testen, Verwendung + Lebenszyklus) und Eintrag in `tb_way/README.md` + `AGENTS.md`.

## Arbeitsregeln

- Jeder Text, den ich prüfe (Specs, Berichte, README), ist in 2–6 Minuten lesbar, auf den Punkt, ohne Ausschweifungen.
- Nach jedem OODA-Schritt bekomme ich eine anwendbare `.patch`-Datei. Prüfe sie vorher im sauberen Worktree: anwendbar, Baum identisch, Tests laufen. Ich wende sie an und lese den Code.
- Validiere an jedem Zwischenpunkt, ohne Abkürzungen. Jede Prüfung bekommt eine Gegenprobe.
- Frag mich bei Unklarheiten, statt zu raten.
- Funde außerhalb des Auftrags meldest du, statt sie still zu beheben.
