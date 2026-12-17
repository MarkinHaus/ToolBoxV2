# tb_logger — Entwickeln und Testen

## Regeln

- `specs.md` entscheidet. Eingefrorene Tests in `toolboxv2/tb_logger/tests/` nur mit OK des Owners ändern. Neue Tests kommen nach `toolboxv2/tests/test_core/test_tb_logger_*.py` oder in eine neue Datei mit Freigabe.
- Kein IO und kein Lock im Aufrufer (`emit`). Alles andere läuft im Thread `tb-logger`.
- Jede neue Meldung über `settings.say()` und je Ursache einmal (`_loud_write`, `_fail`). **Keine Zähler im Text**: Ein neuer Text gilt als neue Ursache (F27).
- Zeit nur mit `time.monotonic()`.
- Neue Datenfelder → in `anonymize` prüfen: Schreiben ohne Anonymisierung gibt es nicht.

## Tests ausführen

```bash
tb --test tb_logger
```

`tb --test` startet `tb_logger` immer **im eigenen pytest-Prozess** (`OWN_PROCESS` in der Wurzel-`conftest.py`), nicht zusammen mit Tests, die die App starten. Grund: Der App-Singleton startet tb_logger, und dieser Zustand bleibt im Prozess. `LoggerCase.setUp` beendet einen fremd gestarteten Logger (D1).

## Testwerkzeuge (`tests/_helpers.py`)

| Werkzeug | Zweck |
|---|---|
| `LoggerCase` | eigenes `TB_HOME`, Env ohne Alt-/O2-Variablen, stderr abgefangen, Logger nach dem Test beendet |
| `FakeO2` | echter lokaler HTTPS-Server (eigene CA in `tests/certs`), spielt 200/Teilfehler/5xx/401/400 |
| `manifest_yaml(...)` | Manifest für den Test; `extra`/`extra_ingest` gibt der Aufrufer **eingerückt** |
| `run_python(code)` | frischer Interpreter (`-I`) für Prozessgrenzen (fork, Rechte, Exit) |

Doubles nur an Prozessgrenzen: Netz = echter Server, `docker` = Fake-Programm im `PATH`, Rechte = Kindprozess. Als root greifen Dateirechte nicht: Einen Ordner statt einer Datei anlegen, das scheitert auch als root (Beispiel `test_tb_logger_unwritable_home.py`).

## Gegenprobe

Zu jedem neuen Test den Code kurz brechen (`git stash` oder eine Zeile ändern), Test rot, zurück, grün. Bei Hängern: `-X faulthandler` + `faulthandler.dump_traceback_later(15, exit=True)` zeigt die Stelle (so wurde F26 gefunden).

## Vor dem Abschluss (wie OODA 5)

| Prüfung | Vorgehen |
|---|---|
| Wheel | `uv build --wheel`; `tb_logger/*.py` drin, `tb_logger/tests` nicht |
| installiert | frische venv, Wheel, fremder Ordner, `env -i HOME=<tmp> python -I -c "import toolboxv2.tb_logger as t; t.start()…"` |
| CLI | `python -m toolboxv2 logs status` startet **ohne** App (kein `.info/` im `TB_HOME`), Rückgabecode bleibt |
| Installer | `TB_WHEEL=<wheel> bash installer.sh --config <yaml> --yes` mit eigenem `HOME`; `.env` ist 0600 |
| Docker | Image wie `Dockerfile.toolbox` (User `toolbox`, `TB_HOME=/data`, Volume): benanntes Volume, Bind-Mount root-eigen (nicht schreibbar → laut, kein Crash), Neustart |
| Bestandsnutzer | altes Manifest aus `master`, alte `.env` (`TOOLBOX_LOGGING_LEVEL`, `OPENOBSERVE_*`), alte `Logs-*.log` → unverändert |
| Regression | Baseline-Worktree vs. Stand, gleiche Suite, „neu rot: 0“; tb_logger-Tests getrennt |
| O2 echt | `uv run python scripts/o2_check.py` (Docker); Bericht `o2_check_report.md` |
