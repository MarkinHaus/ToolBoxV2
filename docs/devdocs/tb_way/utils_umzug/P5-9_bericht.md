# utils-Umzug, Paket A — Bericht Phase 5 bis 9

2026-12-31 · Lesezeit: 3 Minuten. Vergleichsstand: `34b3bd8`.

## 5 Tests

`test_core/test_utils_umzug.py`, 17 Tests: „weg ist weg“, Listen ohne tote Einträge, `ci`, Daemon und `--kill` als echte Prozesse. Vor dem Umbau rot, danach grün.

## 6 Gebaut

| Teil | Ergebnis |
|---|---|
| `brodcast`, `proxy`, `EventManager`, `tb -fg`, Port 6587 | entfernt, mit ihren Tests |
| `utils/system/ci` | → `tb_core/ci`, ohne Import aus altem Code, Texte in zwei Sprachen |
| Daemon | bleibt laufen, hat keinen Port, endet sauber |
| F1–F9 ([Analyse](P2_analyse.md)) | behoben |
| `utils` | 48.547 → 46.234 Zeilen, 92 → 82 Dateien |

## 7 Validiert

| Prüfung | Ergebnis |
|---|---|
| Bereiche core, mini, clis, web, localui, desktop, manifest, data, repo, container | **neu rot: 0** (68 vorher wie nachher rot) |
| isaa, isaa_loop, isaa_ui, exotic, videoflow, tb_logger, com, kurse | 180 vorher wie nachher rot, dazu 3 nur nachher: `test_web_search`. **Nicht vom Umbau**: mit `test_without_litellm` im selben Prozess sind sie auch auf dem alten Stand rot |
| `registry`, `llm_gateway` | nicht gelaufen: brauchen ein eigenes venv in ihrem Ordner; ihr Code ist unberührt |
| Gegenproben: 8 Mal Code kaputt gemacht | 8 Mal rot |
| Wheel gebaut | `tb_core/ci` drin; `brodcast`, `proxy`, `EventManager`, `system/ci` nicht mehr |
| 14 Befehle echt ausgeführt | kein Traceback; `-fg` abgelehnt (Exit 2) |

Der erste Lauf hatte einen neuen roten Test: In `tb_core` gilt Regel 15, die Texte von `ci` waren nur deutsch. Behoben.

Die 68 alten roten kommen meist aus dieser Umgebung (kein passender Browser, `apt`, `nix`). Echter alter Fund: zwei Texte in `live_obs_server.py` haben keine englische Fassung. Zweiter: `test_without_litellm` verändert den Prozess für die Tests danach.

## 8 Umgestellt

Aufrufer: `__main__`, `tauri_cli`, `main_tool`, `WhatsAppTb`, `ModManager` (Vorlage), `bgws`, Feature-Listen, `pyproject.toml`.

**Bruch für eigene Mods:** `from toolboxv2.utils.proxy …`, `utils.brodcast …`, `utils.system.ci …` und `get_mod("EventManager")` gehen nicht mehr. `daemon_app.connect(app)` geht weiter.

## 9 Offen

| Was | Stand |
|---|---|
| Windows, macOS, Tauri, Docker | **blockiert**: hier nur Linux ohne Desktop. Betroffen: `tb -bg`, `--kill` |
| `WhatsAppTb` gegen echtes WhatsApp | **blockiert**: kein Zugang |
| Upload zu PyPI und Registry | **blockiert**: nur mit Ersatz-Registry getestet |
| Paket B | wartet auf [Auswahl](P3_entscheidungen.md) |
| `TOOLBOXV2_BASE_PORT=6587` in `env-template` | gelesen nur noch in `types.py`; Aufräumen mit `types` |
