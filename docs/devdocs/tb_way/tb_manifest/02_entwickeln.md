# tb_manifest — Erweitern, bearbeiten, testen

## 1. Bevor du etwas änderst

1. Lies `toolboxv2/tb_manifest/specs.md`. Weicht deine Änderung davon ab, **erst die Spec ändern und freigeben lassen**.
2. `tb_manifest/tests/` ist **eingefroren** (seit OODA 3). Diese Tests änderst du nur mit ausdrücklichem OK des Owners. Neue Tests kommen in eine neue Datei.
3. Grenzen, die nicht verhandelbar sind:

| Regel | Warum |
|---|---|
| `paths.py` nur stdlib, keine relativen Imports | läuft vor allem anderen in `toolboxv2/__init__.py` und wird im Test als Einzeldatei geladen |
| kein Import aus `toolboxv2` (E5) | Paket bleibt eigenständig; `test_isolation` misst den Import-Graph |
| keine Threads, kein `get_app()` | passiv; der Takt kommt vom Aufrufer |
| kein `except Exception: pass` | Fehler laut, als `ManifestError`-Unterklasse |
| keine neue Pfad-Env | `TB_HOME` ist die einzige |

## 2. Typische Erweiterungen

| Du willst … | So geht's |
|---|---|
| **ein neues Manifest-Feld** | Feld mit Default in `schema.py` an das passende Modell. Env-Werte nur als `"${VAR:default}"`-String, nie `os.getenv()`. Erscheint es in `default_manifest_data()` (`loader.py`)? Dann darf es in `strict` keinen Fehler auslösen. Semantische Prüfung → `validate()` als `ERROR:`/`WARN:` |
| **einen neuen Pfad unter `TB_HOME`** | Funktion in `paths.py` (`home() / "..."`), in `__init__.py` exportieren, Layout in `specs.md §2` ergänzen. Nie einen zweiten Ort für denselben Zweck |
| **ein neues Converter-Ziel** | Methode `_generate_<ziel>()` in `converter.py`, aus `apply_all()` aufrufen, Ziel in `specs.md §7`. Braucht sie App-Daten → Parameter, nicht `get_app()`; ohne den Wert landet ein Eintrag in `skipped` |
| **ins Manifest schreiben (Teiländerung)** | unter `file_lock(path)`: `read_raw` → ändern → `build_manifest(data, …)` (validiert) → `write_raw`. So bleiben `${VAR}` und unbekannte Keys erhalten. `save_manifest` ist für ganze Manifeste; es schreibt `${VAR}` zurück, wo der Wert unverändert ist (P9) |
| **Remote-Vertrag erweitern** | `remote.py` (urllib), Fehler → `RemoteUnavailable`. Den Vertrag in `specs.md §6` eintragen, weil die Server-Seite davon abhängt |

## 3. Testen

### Befehle

```bash
python -m unittest discover -s toolboxv2/tb_manifest/tests -t .
```

```bash
python -m pytest -q toolboxv2/tests/test_core/test_legacy_env_warning.py toolboxv2/tests/test_core/test_tb_home_layout_clean.py toolboxv2/tests/test_mini/test_manifest
```

### So sehen Tests hier aus (nach `testing_guide.md`)

- **unittest**, jeder Test mit eigenem Temp-Ordner als `TB_HOME` (`mock.patch.dict(os.environ, {"TB_HOME": tmp})`). Den echten `TB_HOME` nie berühren. Das prüft der Schreibschutz in `tests/conftest.py`.
- **Doubles nur an Prozessgrenzen:**
  - Uhr: `instances.time.time` patchen (P1)
  - Netz: echter `http.server` auf freiem Port
  - Prozesse: echter `subprocess` mit eigener Env
- **Über den Betriebseingang:** `python -m toolboxv2 manifest …` als Subprozess oder die Public API, nicht interne Helfer.
- **Zustand prüfen**, nicht Aufrufe: Liegt die Datei danach dort? Ist sie gültig? Ist `${VAR}` noch roh?
- **Gegenprobe zu jedem neuen Test:** Code kurz brechen (`git stash` oder eine Zeile ändern) → Test rot → zurück → grün. Beide Ausgaben gehören in den Bericht.

### Vor dem Abschluss (wie OODA 5)

| Prüfung | Befehl / Vorgehen |
|---|---|
| Wheel enthält das Paket, aber nicht die Tests | `uv build --wheel`, dann Inhalt mit `zipfile` listen |
| Installiertes Paket | frische venv, Wheel installieren, aus fremdem Ordner `python -I -c "from toolboxv2 import tb_manifest as tm; print(tm.home())"` |
| Installer | `TB_WHEEL=<wheel> bash installer.sh --config <yaml> --yes` mit eigenem `HOME` |
| Regression | betroffene Tests bzw. die ganze Suite **vorher** (Baseline-Worktree) und **nachher**, gleicher Befehl → „neu rot: 0“ |
| Bestandsnutzer | alte `.env`/Profil/Volume anlegen, neuen Code starten, prüfen, dass die Daten gefunden werden |

Während eines Testlaufs nicht committen oder `git add` ausführen. Der Schreibschutz wertet das als Änderung am Checkout.
