# utils-Umzug, Paket A — Specs

Source of Truth. 2026-12-31 · Lesezeit: 2 Minuten. Tests: `toolboxv2/tests/test_core/test_utils_umzug.py`.

## 1. Weg ist weg

`utils/brodcast`, `utils/proxy`, `utils/system/ci`, `mods/EventManager`: kein Ordner, kein Import, kein Eintrag in Feature-Listen, Wheel oder Enums. Keine Weiterleitung am alten Ort. `tb -fg` ist ein unbekannter Schalter (Exit 2).

## 2. `tb_core/ci`

| Regel | Inhalt |
|---|---|
| Befehle | `tb build …`, `tb version …` unverändert; direkt: `python -m toolboxv2.tb_core.ci.ci_build` |
| Importe | nichts aus `utils`, `toolbox`, `mods`, `flows` |
| Registry | wird übergeben: `main(registry=…)`. Ohne sie sagt `ci`, dass nicht hochgeladen wird, und meldet Misserfolg |

Die Registry braucht `upload_feature_to_registry` und `upload_artifact_to_registry` (beide in `feature_loader_registry`).

## 3. Daemon

| Aufruf | Verhalten |
|---|---|
| `tb -bgr` (Dienst `daemon`) | startet Auto-Start-Dienste, meldet Zustand, bleibt, bis SIGTERM oder SIGINT kommt; dann Exit 0 |
| `tb -bg` | startet genau das im Hintergrund, schreibt `bg-<name>.pid` |
| `tb -bg --kill` | beendet diesen Prozess |
| Port | **keiner** |
| Feature `web` fehlt | Meldung auf stderr, Exit 1 |

API: `DaemonApp(app)`, `await start()`, `await connect()` (bleibt bis zum Ende), `await a_exit()`.
`TB_TRAY_URL` ist die Adresse der localUI (`tb_web.endpoint.local_ui_url`).

## 4. `--kill`

Beendet nur einen Prozess, der jetzt läuft, ein `tb` ist und nicht der eigene. Sonst: Meldung, alte PID-Datei weg, Exit 0.
