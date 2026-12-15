# OODA 1 — Ist-Analyse Manifest

Stand: `86eeafe` · Nur Beobachtung, kein Code geändert.

## 1. Was das Manifest heute ist

`toolboxv2/utils/manifest/` — 4 Module, ~2 100 Zeilen, 21 Produktdateien importieren es.

| Modul | Aufgabe heute |
|---|---|
| `schema.py` (946) | Pydantic-`TBManifest`, 17 Sektionen: app, mods, database, services, workers, nginx, auth, paths, registry, features, isaa (inkl. OCR/Embedding/Agent) … |
| `loader.py` (306) | Datei finden (`base_dir/tb-manifest.yaml`), laden, `${VAR:default}` auflösen, Default anlegen, speichern, `validate()` |
| `converter.py` (483) | Erzeugt `config.yaml`, `services.json`, `agent.json`; hängt fehlende Keys an `.env` an |
| `service_manager.py` (330) | Autostart-Services gegen laufende Prozesse abgleichen |

**Remote-Manifest und Instanzen (Leader/Follower) aus `specs.md` existieren noch nicht** — nicht im Schema, nicht im Code.

## 2. Kernproblem: Wo liegt das Manifest? — 5 Regeln parallel

| # | Regel | Wo |
|---|---|---|
| A | `manifest_base_dir()`: `TB_MANIFEST_DIR` › paketiert: `TB_INSTALL_DIR` › Installer-Ordner › AppData › Checkout: Paketordner | `_state_dir.py:122`, 24 Aufrufe |
| B | `ManifestLoader()` ohne Argument → **cwd** | `main_tool.py:36`, `user_dashboard.py:1206`, `ContainerManager/__init__.py:346` |
| C | `ManifestServiceManager()` → **`tb_root_dir`** | `manifest_cli.py:340, 396` |
| D | `app.start_dir` › `cwd` › relativ, rohes YAML ohne Loader, 3× kopiert | `feature_manager.py:160, 304, 482` |
| E | Converter-Ausgabe → `tb_root_dir` **oder** `manifest_root` | `manifest_cli.py:235`, `wizard_api.py:168` vs. `toolbox_admin.py:501` |

Folge: Je nach Eingang (CLI, Worker, Dashboard, Feature-Loader) wird ein **anderes** Manifest gelesen. Bei paketierter Installation zeigen C/D/E in `site-packages`.

## 3. `_state_dir.py` und `app.start_dir`

**`_state_dir.py`** mischt 4 Zuständigkeiten in einer Datei:
1. Installations-Erkennung (`is_packaged_install`, `install.manifest`-Marker)
2. `.env`-Ort (`env_file`)
3. Daten-Wurzeln `.data/.info/.config/pids` (`state_root`, `TB_DATA_DIR`)
4. Manifest-Ort (`manifest_base_dir`, `TB_MANIFEST_DIR`)

Env-Variablen für Pfade: `TB_INSTALL_DIR`, `TB_MANIFEST_DIR`, `TB_DATA_DIR` (+ `TB_DIST_DIR`, `TOOLBOX_HOME` aus `installer.sh:916`). `TB_HOME` gibt es nur als Shell-Variable in `setup_tb_server.sh`.

**`app.start_dir`** (`toolbox.py:69`) = Paketordner. 36 Produktnutzungen, u. a.:
- `ModManager.py` schreibt `mods/`, `mods_sto/`, `mods.lock.yaml`, Backups dorthin → bei Wheel: **Schreiben in `site-packages`**
- `feature_manager.py` sucht dort das Manifest (Regel D)
- `getting_and_closing_app.py:107` macht beim Beenden `chdir(start_dir)`

Externe Nutzer der Pfadregel: `installer.sh/.ps1` (`install.manifest`, schreibt `TB_INSTALL_DIR` in `.env`), Tauri `launch.rs:167` (`TB_INSTALL_DIR` + `install.manifest`), Docker (`TB_DATA_DIR=/data`, `COPY tb-manifest.yaml`).

Henne-Ei: `.env` liegt im Install-Ordner und enthält `TB_INSTALL_DIR` — der Ort der `.env` muss aber **vor** dem Laden feststehen.

## 4. Weitere Befunde (durch Ausführen geprüft)

| # | Befund | Beleg |
|---|---|---|
| F1 | Unbekannte Keys werden still verworfen — Tippfehler bleiben unentdeckt | Repo-`tb-manifest.yaml` hat Worker-Config-Keys (`zmq`, `http_worker` …) und validiert trotzdem |
| F2 | Repo-`toolboxv2/tb-manifest.yaml` ist git-getrackt = Nutzerzustand im Repo | `git ls-files` |
| F3 | `services.json` wird nach `base_dir/` geschrieben, aber aus `.info/` gelesen → `apply` wirkt nicht auf Services | `converter.py:279` vs. `clis/service_manager.py:234` |
| F4 | `config.yaml` wird nach `base_dir` geschrieben, Worker suchen in `cwd` | `converter.py:179` vs. `workers/config.py:320` |
| F5 | Import des Schemas lädt 43 `toolboxv2`-Module (0,43 s) — nicht eigenständig | `python -I -c "import toolboxv2.utils.manifest.schema"` |
| F6 | Zwei Env-Mechanismen: `${VAR}` beim Laden **und** `os.getenv()` beim Import | `schema.py` `IsaaSelfAgentConfig.fast_model` u. a. |
| F7 | Fach-Configs (ISAA, OCR, Embedding) liegen im Manifest-Schema; Mods importieren daraus | `ocr_engine.py:32`, `execution_engine.py:347` |
| F8 | Viele `except Exception: pass` beim Laden → Fehler wird zu „kein Manifest“ | `__init__.py:245`, `feature_loader_registry.py:77` (Regel 11) |

## 5. Bestehende Tests (Baseline, eigene venv, Py 3.12)

| Satz | Runner | Ergebnis |
|---|---|---|
| `tests/test_mini/test_manifest/` (5 Dateien) | pytest | **49 passed** |
| `test_state_dir`, `test_data_root`, `test_endpoint_dist_dir`, `test_env_single_file`, `test_state_dir_pids`, `test_onboarding_auth`, `test_first_run_onboarding` | unittest | **55 OK** |

Abweichungen vom Testing-Guide: `test_manifest/*` nutzt pytest statt unittest; `test_manifest_cli.py` patcht `ManifestLoader` (eigener Code, Regel 2). Gut wiederverwendbar: Loader-/Schema-/Converter-Tests mit Temp-Ordner (echte Dateien, Regel 1).

## 6. Fragen für OODA 2

1. **„`_start_dir`“** — meinst du `_state_dir.py`, `app.start_dir` oder beides? Und „nach dem 3. Schritt obsolet“ = nach OODA 3 oder nach Migrationsschritt 3?
2. **Umfang `tb_manifest`**: Nur *Ort + Laden + Remote + Instanzen* (schlank), oder auch Schema aller Sektionen, Converter, ServiceManager (wie `specs.md §7`)?
3. **Pfad-Hoheit**: Soll `tb_manifest` auch `.data/.info/.env` auflösen (ersetzt `_state_dir.py` komplett) oder nur den Manifest-Ort?
4. **`TB_HOME` vs. `TB_INSTALL_DIR`/`TB_DATA_DIR`**: alle drei durch `TB_HOME` ersetzen? Installer, Tauri und Docker müssten mitziehen.
5. **Checkout-Modus**: Manifest weiter im Repo (`toolboxv2/`) oder auch beim Entwickeln unter `TB_HOME`/AppData?
6. **Eigenes uv-Paket**: eigenes `pyproject.toml` in `toolboxv2/tb_manifest/` (Name `tb-manifest`, Version = `0.1.29`), Abhängigkeiten nur `pydantic` + `pyyaml`?
7. **Unbekannte Keys**: verbieten (`extra="forbid"`) oder warnen?
