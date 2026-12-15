# OODA 5 — Bericht: Betrieb und Bestandsnutzer

Grundlage: OODA 4 (freigegeben), deine drei Antworten. Tests in `tb_manifest/tests` **unverändert**.
Patch: `patches/OODA5_tb_manifest_betrieb.patch` (gegen `0a686a1`, Stand OODA 4).

## 1. Ergebnis

| Prüfung | Ergebnis |
|---|---|
| Wheel bauen (`uv build`) | `tb_manifest` + beide YAML drin; Tests, `_state_dir`, `utils/manifest` nicht drin ✓ |
| Wheel in frischer venv, fremder Ordner, `python -I`, ohne `TB_HOME` | `TB_HOME` = `~/.local/share/toolboxv2`, Default-Manifest (strict) angelegt, `validate` OK, cwd leer ✓ |
| `installer.sh` echt (uv-Modus, lokales Wheel, eigenes `HOME`) | `TB_HOME` = Installationsordner; `.env` + Manifest dort; Profil bekommt nur `PATH` ✓ |
| venv-Layout (`.venv` + `install.manifest`) | Installationsordner ✓ · ohne Marker → AppData ✓ · `TB_HOME` gewinnt ✓ |
| Bestandsnutzer Installation (alte `.env` + `export TOOLBOX_HOME`) | `tb manifest show/validate` laufen, alte `.data` gefunden, 3 Warnzeilen ✓ |
| Dev-Checkout ohne `TB_HOME` (frischer Worktree) | `TB_HOME` = `toolboxv2/`, `validate` OK, Checkout unverändert ✓ |
| Docker: Wheel in `python:3.11-slim`, `TB_HOME=/data`, Volume mit alten Daten | `/data/.data` gefunden, Manifest in `/data`, Warnung für `TB_DATA_DIR` ✓ |
| Docker: `COPY tb-manifest.yaml* /data/` mit und ohne Datei | baut beide Male ✓ |
| Docker: ganzes Image | ✗ **blockiert**, s. §4 Nr. 4 und Netz (Debian-Spiegel hier gesperrt) |
| Tauri (Linux, Kopie mit Platzhalter für Sidecar `uv` + `dist`) | kompiliert; `launch`-Tests 5/5, davon 1 neu (Gegenprobe ✓) |
| `installer.ps1` (beide Kopien) | PowerShell-Parser 0 Fehler (wie vorher); **nicht ausgeführt** (kein Windows) |
| Eingefrorene Tests | 83/83 ✓ |
| Betroffene Tests (Env, Manifest, Installer) | Fehlerliste **identisch** zu OODA 4 (31 rot, 5 Fehler, alle alt) |
| Ganze Suite (gleicher Befehl wie OODA 4) | OODA 4: 4150 grün · 388 rot · 29 Fehler → jetzt 4158 grün · 386 rot · 29 Fehler · **0 neue Fehler** |

## 2. Umgesetzt nach deinen Antworten

1. **Warnung bei alten Pfad-Envs** (`toolboxv2/__init__.py`, direkt nach dem Laden der `.env`).
   - Eine Zeile pro gesetzter Env auf stderr, z. B.:
     `[toolboxv2] TOOLBOX_HOME has no effect any more, use TB_HOME=... (active TB_HOME: /opt/toolboxv2; remove TOOLBOX_HOME from your shell profile or /opt/toolboxv2/.env)`
   - Der Wert wird nie übernommen.
   - Die Warnung erscheint einmal pro Prozessbaum: Worker und Kindprozesse wiederholen sie nicht. Dafür setzt der Code den internen Marker `_TB_LEGACY_ENV_WARNED`.
   - Erkannt werden auch Alt-Zeilen aus der `.env`.
   - Der Text ist englisch, wie die übrigen CLI-Meldungen.
   - Test: `test_core/test_legacy_env_warning.py` (5 Fälle). Gegenprobe: ohne Warnung 7 rot, ohne Marker 1 rot.
2. **`toolboxv2/tb-manifest.yaml` bereinigt, bleibt getrackt.** Es wurden nur Zeilen gelöscht (79):
   - Worker-Keys (`environment`, `debug`, `log_level`, `data_dir`, `zmq`, `session`, `http_worker`, `ws_worker`, `manager`)
   - `auth` (enthielt nur JWT-Worker-Keys)
   - Unterkeys von `nginx`/`toolbox`, die das Schema nicht kennt
   - Ergebnis: 0 unbekannte Keys, `validate` OK, kein `${TB_DATA_DIR}` mehr.
   - Kein Leser fehlt: Worker lesen `config.yaml`, nicht das Manifest.
   - `test_live_ui_owner` prüfte `ws_worker.port`. Er prüft jetzt den Port, der sich über das Schema ergibt (`workers.websocket`). Gegenprobe mit Port 5001 schlägt fehl ✓.
3. **`.env`:** nichts geändert.

## 3. Gefunden und behoben

**`__main__` hängte `"\\"` an Pfade** (alter Fehler, dieselben Zeilen in `bb1f22b`; gefunden beim Docker-Nachstellen).
- Auf Linux/macOS entstanden im TB_HOME die Ordner `.info\` und `.info/pids\`.
- PID-Dateien hießen `pids\<name>.pid` und lagen damit außerhalb von `pids_dir()`. `fallback_tray` und `getting_and_closing_app` suchen aber in `pids/`.
- Fix: echte Pfad-Joins an 5 Stellen. Unter Windows ergibt das denselben Pfad wie vorher.
- Test: `test_core/test_tb_home_layout_clean.py`. Die Gegenprobe zeigt genau `['.info\\', '.info/pids\\']`.
- Folge für Linux-Bestandsnutzer: Ein Hintergrundprozess, der noch mit der alten Version gestartet wurde, wird von `--kill` nicht gefunden. Einmal von Hand beenden.

## 4. Alte Fehler, nicht behoben (außerhalb `tb_manifest`, in beiden Ständen gleich)

1. `installer.sh` ohne `--config`, nicht interaktiv: `tb_features_cfg: unbound variable` (Z. 394) → Abbruch.
2. `installer.sh --update`, wenn nur `core` installiert ist: Die Feature-Pipe bricht unter `pipefail` ab, rc 1 ohne Meldung.
3. `--mode venv` gibt es nicht: Der Installer installiert stumm nichts. venv ist nur der Rückfall im uv-Modus.
4. `Dockerfile.toolbox` kopiert `toolboxv2/favicon.ico`, die Datei war nie im Repo → der Build bricht ab.
5. Paket-Installationen melden Version `0.1.27`: Das ist der veraltete Schema-Default, wie vorher.
6. `--delete-data/--delete-config` zeigen auf den Paketordner (mit `\`-Pfaden) und rufen `os.remove` auf Ordner auf → wirkungslos.
7. **Compose (Hinweis):** Vorher lag der Zustand im Container-Layer unter `/app/toolboxv2/.data`, weil das Image editable installiert und kein `TB_DATA_DIR` setzt. Jetzt liegt er im Volume `/data`. Alte Compose-Daten werden nicht übernommen; sie gingen ohnehin bei jedem Neuerstellen verloren. Der Installer-Docker-Wrapper (`<install>/.data` → `/data`) bleibt gleich.

## 5. Zur Entscheidung

**Alt-Zeilen beim Installieren wegräumen?**
- Der Installer schreibt die `.env` nur, wenn sie fehlt. Alte `TOOLBOX_HOME`/`TB_INSTALL_DIR`/`TB_DIST_DIR` darin bleiben also stehen.
- Ebenso bleibt `export TOOLBOX_HOME` im Linux/macOS-Profil. `installer.ps1` entfernt es unter Windows bereits.
- Folge: Bestandsnutzer sehen die Warnung bei jedem Start, bis sie die Zeilen selbst löschen.
- Vorschlag: `install`/`update` entfernen genau diese Zeilen.

Zur ganzen Suite: Nur 2 Timing-Tests (`test_profiler`) waren unter Last rot; einzeln laufen sie in beiden Ständen 3×3 grün. Der Schreibschutz meldet wie in OODA 4 nur `test_mods/` und `test_cache.db.db` (alter Fehler).

Weiter offen aus OODA 4 §5: `save_manifest` schreibt aufgelöste Werte; Frozen Builds; `atomic_icli.json`; unbekannte Keys in den Beispiel-Manifesten.
