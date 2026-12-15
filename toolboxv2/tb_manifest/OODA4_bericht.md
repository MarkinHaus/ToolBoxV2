# OODA 4 — Bericht: Implementierung und Migration

Grundlage: `specs.md` (freigegeben), Tests in `tests/` (eingefroren, **unverändert**).
Patch: `patches/OODA4_tb_manifest_impl.patch` (gegen `bb1f22b`, Stand OODA 3).

## 1. Ergebnis

| Prüfung | Ergebnis |
|---|---|
| Eingefrorene Tests `tb_manifest/tests` (83) | 83/83 OK, 5 Läufe, auch Py 3.10 nur mit pydantic + pyyaml |
| Gegenprobe Paket (G1–G13) | 13/13 OK |
| Gegenprobe Migration (G14–G17, s. §3) | 4/4 OK, 1 Fehler gefunden und behoben |
| Betroffene alte Tests, vorher (`bb1f22b`) | 340 grün · 32 rot · 9 Fehler |
| Betroffene alte Tests, nachher | 349 grün · 26 rot · 5 Fehler · **0 neue Fehler** · 10 alte Fehler behoben |
| Ganze Suite `toolboxv2/tests` | vorher 4141 grün · 398 rot · nachher 4150 grün · 388 rot · **0 neue Fehler** (§6) |
| `utils/manifest/`, `_state_dir.py` | gelöscht; kein Import mehr im Produkt |

Die übrigen roten Tests waren schon vorher rot: fehlendes Netz (registry.simplecore.app, dl.min.io), Wheel-Bau, icli2-Betrieb.
Die 10 behobenen Fehler (a3) kommen daher, dass `TB_HOME` jetzt wirklich alles isoliert: Manifest, `.env` und `.data` zusammen.

## 2. Was umgestellt ist

- **Python (alle Aufrufer):** `toolbox.py`, `__init__.py`, `__main__.py`, `init_onboarding`, `feature_loader_registry`, `feature_manager`, `file_handler`, `main_tool`, `types`, `session`, Worker (`config`, `endpoint`, `wizard_api`, `server_worker`), CLIs (`manifest_cli`, `config_wizard`, `first_run`, `user_dashboard`), `toolbox_admin`, ContainerManager, isaa.
- **ServiceManager:** neu in `utils/clis/manifest_service_manager.py` (E3).
- **Installer** (`.sh`/`.ps1`, beide Kopien), Tauri `launch.rs`, `Dockerfile.toolbox` (`TB_HOME=/data`), `env-template`, `__genv__.py`.
- **Paket:** Root-`pyproject` mit Workspace-Member und `[tool.uv.sources]` (§9), Tests vom Wheel ausgeschlossen, `MANIFEST.in`/`ci_build` → `tb_manifest/*.yaml`, `features/core/feature.yaml`.
- **Beispiel-Manifeste** liegen jetzt in `tb_manifest/`.

## 3. Entscheidungen, die du prüfen solltest

1. **Installer setzt `TB_HOME` nicht global.** Die Installation wird über `install.manifest` gefunden (§2, Stufe 3). Ein globales `TB_HOME` würde auch einen Checkout umleiten. `TOOLBOX_HOME` wird nicht mehr gesetzt; alte Einträge werden erkannt und entfernt.
2. **Docker-Layout bleibt gleich:** altes `TB_DATA_DIR=/data` ⇒ Daten unter `/data/.data`; neues `TB_HOME=/data` ergibt genau dasselbe.
3. **App-Start legt das Manifest an** (`get_manifest`, §5), aber **ohne `app.profile`**. Damit läuft das Onboarding beim ersten Start wie bisher.
4. **`tb manifest set` und Feature-Schalter** schreiben roh unter Lock: `${VAR}` und unbekannte Keys bleiben erhalten. Vorher wird validiert; ein ungültiger Wert schreibt nichts.
5. **Fehler sind laut:** Alle `except Exception: pass` rund ums Manifest sind ersetzt durch `ManifestError` → Meldung auf stderr → definierter Fallback.
6. **Worker-`data_dir`:** Standard ist `<TB_HOME>/.data` statt `~/.toolboxv2`. `load_config` findet zusätzlich `<TB_HOME>/config.yaml`, also die Datei, die der Converter schreibt.
7. **`dist_dir` relativ zu `TB_HOME`** (§2). Rückfall: `<TB_HOME>/dist`, dann `<Paket>/dist`.

**Gefunden per Gegenprobe (G16):** Feature-Schalter schrieben `features.<name>.enabled` ohne `name`, und das Manifest war danach ungültig. Der Fehler bestand schon im alten Code. Er ist behoben: `name` wird ergänzt, vor dem Schreiben wird validiert.

## 4. Geänderte alte Tests (35 Dateien, `tb_manifest/tests` unberührt)

Der größte Teil ist mechanisch: Import `utils.manifest` → `tb_manifest`, `TB_DATA_DIR`/`TB_MANIFEST_DIR` → `TB_HOME`, `conftest` setzt `TB_HOME` auf einen Temp-Ordner. **Die Erwartung ändert sich** in diesen Fällen, jeweils durch die Specs vorgegeben:

| Test | Vorher | Jetzt |
|---|---|---|
| `test_endpoint_dist_dir` | relativer `dist_dir` zählt ab Paketordner | ab `TB_HOME` (mit Gegenprobe) |
| `test_config_wizard`, `test_manifest_loader` | fehlendes Manifest ⇒ Fehler | Default wird angelegt; kaputte Datei ⇒ `ManifestError`, Datei bleibt unverändert |
| `test_onboarding_auth` | Default hat Profil `local` | kein Profil ⇒ `first_run` bleibt wahr |
| `test_env_single_file` | Checkout-`.env` in der Repo-Wurzel | `toolboxv2/.env` |
| `test_manifest_converter` | `services.json` in der Wurzel | `<TB_HOME>/.info/services.json` (§7) |
| `test_manifest_cli` | Mocks, die nie griffen | echte Dateien im Temp-`TB_HOME` |
| `test_wizard_e2e_http` | patcht `tb_root_dir` als Manifest-Ort | `TB_HOME` |
| `test_state_dir*`, `test_data_root` | `_state_dir` | gleiche Fälle auf `tb_manifest.paths` |
| `test_service_manager` | `test_mini/test_manifest/` | verschoben nach `test_clis/test_manifest_service_manager.py` |

## 5. Offen / für dich

1. **Deine `.env`** in der Repo-Wurzel wird nicht mehr gelesen. Verschiebe sie nach `toolboxv2/.env`.
2. **`toolboxv2/tb-manifest.yaml` (getrackt)** ist ein Gemisch aus Worker-Config und Manifest, mit `${TB_DATA_DIR:}`. Das sieht nach einem versehentlichen Commit aus. Ich habe die Datei nicht angefasst. Löschen oder bereinigen?
3. **`tb-manifest` ist nicht als Dependency im Root eingetragen.** Der Grund ist derselbe Paketordner; isaa ist genauso eingebunden. Der Code liegt im toolboxv2-Wheel.
4. **`save_manifest` schreibt aufgelöste Werte** (wie bisher). Wer `${VAR}` behalten will, nutzt `tb manifest set`.
5. **Frozen Builds** (Paketordner temporär) sind in §2 nicht abgedeckt.
6. **Nicht geprüft, folgt in OODA 5:** Rust-Build (`launch.rs`, nur der Env-Name ist geändert), Installer-Läufe auf Windows, Docker-Build.
7. `flows/isaa/atomic_icli.json` ist ein generierter Snapshot mit alten Pfaden; neu erzeugen beim nächsten Lauf des Generators.
8. Die Beispiel-Manifeste laden, enthalten aber Keys, die das Schema nicht kennt (`auth.jwt`, `services.manager.web_ui_enabled`). Das ergibt nur Warnungen (open).

## 6. Ganze Suite

Beide Stände liefen mit derselben venv (`--continue-on-collection-errors`; 16 Module fehlen in beiden Läufen wegen `numpy`, `IPython`, `mcp`).

- **Vorher (`bb1f22b`):** 4141 grün · 398 rot · 29 Fehler.
- **Nachher:** 4150 grün · 388 rot · 29 Fehler.
- Jeder Test, der nur nachher rot war, ist einzeln in **beiden** Ständen nachgelaufen. Einzig neuer Fehler war `test_browser_onboarding_flow_over_http`. Der Test patchte `wizard_api.tb_root_dir`; er ist umgestellt (§4) und jetzt 12/12 grün. Alles andere scheitert in beiden Ständen gleich (Netz, Timing, fehlende Pakete).
- **Schreibschutz:** Vorher hat die Suite das getrackte `toolboxv2/tb-manifest.yaml` **verändert** und `.data/` im Checkout beschrieben. Nachher bleiben das Manifest und `.data/` unberührt. Übrig bleiben `test_mods/` und `toolboxv2/test_cache.db.db`; beide Dateien gibt es auch vorher. Dazu kommt `tbState.yaml`, das `state_system` relativ zum cwd schreibt. Diese drei sind alte Fehler, unabhängig vom Manifest.
