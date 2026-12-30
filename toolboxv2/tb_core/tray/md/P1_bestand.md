# tray — Phase 1: Bestand

Stand: `ee87732` · 2026-12-30 · Nur Beobachtung, kein Produktcode geändert. Lesezeit: 4 Minuten.
Phasenplan: 1 Bestand · 2 Analyse · 3 Entscheidungen (mit Owner) · 4 Specs · 5 Tests · 6 Bauen · 7 Validieren · 8 Umstellen · 9 Validieren.

**Vorgabe Owner (29./30.12.):** Das Tray kommt nach `tb_core` in einen eigenen Ordner. Es verwaltet sich selbst und die TB-Prozesse, „Beenden“ stoppt alle. Es öffnet die CLI-Oberfläche, mit Tauri in der App. Anpassung an Tauri folgt später. Es läuft auf allen Desktops (Windows mit Wine getestet), auf Servern über eine Tray-CLI, die am cliAdapter hängt.

## 1. Heute gibt es zwei Trays und eine Brücke

| Teil | Datei (Zeilen) | Aufgabe |
|---|---|---|
| **Python-Tray** (`pystray`) | `utils/extras/fallback_tray.py` (521), `tray_icon.png` | Rückfall ohne Tauri; Dienst `tray`, Befehl `tb tray` |
| **Tauri-Tray** (Rust) | `simple-core/src-tauri/src/lib.rs` 441–835 | eigenes, festes Menü in der Desktop-App |
| **Tray-API** | `tb_core/localUI/tray_api.py` (554) | Zustand melden, Ereignisse, Befehle; dazu das Einhängen von Apps, das nichts mit dem Tray zu tun hat |
| Befehle für Tauri | `tb_core/localUI/desktop.py` 21–59 | `start_worker`, `stop_worker`, `open_url`, `health` |

`tb_core/tray/` gab es noch nicht. `tb_tauri/` ist leer, nur ein README mit der Rolle (Installation und Update der App).

## 2. Menüs im Vergleich

| Eintrag | Python-Tray | Tauri-Tray |
|---|---|---|
| Oberfläche öffnen | Tauri, sonst Browser | Fenster, sonst Browser |
| Terminal-CLI | `tb` in eigenem Terminal | `tb local-cli` in eigenem Terminal |
| Workers Network | `tb workers live` im Terminal | — |
| Aufträge, Instanzen, Dienste | nur Anzeige | — (Zahl im Tooltip) |
| App- und HUD-Modus | — | ja |
| Dienst starten oder stoppen | **nein** | **nein** |
| Beenden | nur das Tray, im Daemon auch den Daemon | nur die App |

Die Texte im Python-Tray sind gemischt deutsch und englisch, ohne `T(…)`. Das verletzt Regel 15.

## 3. So hängt es zusammen

```
 tb (localCLI) ──startet──▶ Dienst "tray" ─┐             Tauri-App ──▶ eigenes Tray (Rust)
 Daemon (-bgr) ──Thread───▶ run_fallback_tray              ▲   │ GET /tray/events, /tray/state
 tb -init web ───Thread───▶ run_fallback_tray              │   ▼
                                   │ GET /tray/state   localUI :8467 (tray_api, /tray/command)
                                   ├──────────────────────▶ ▲ POST /tray/status
                                   │                        │ Daemon, localUI
                                   ├─ .info/pids/*.pid ◀── ServiceManager, Daemon, jede App
                                   └─ .info/jobs/ ◀─────── Aufträge der localCLI
```

## 4. Welche TB-Prozesse es gibt und wie man sie findet

| Art | Spur | Sauberer Stopp heute |
|---|---|---|
| Dienste (`daemon`, `workers`, `icli`, `mcp`, …) | `.info/pids/<name>.pid` | `ServiceManager.stop_service` |
| Web- und Hintergrund-Worker | Kinder von `workers`, `.info/tb_workers.json` | enden mit `workers` |
| Daemon über `tb -bg` | `.info/pids/bg-<name>.pid` | `tb -bg --kill` |
| localUI, von Hand oder vom Tray gestartet | `local_ui.json` mit PID | **keiner** |
| Aufträge der localCLI | `.info/jobs/<id>/proc.json`, PID **und** Startzeit | `jobs.stop` |
| Offene CLI, jede andere App | `.info/pids/<modus>-<name>.pid` | — |
| Tauri-App mit Sidecar | — | Fenster schließen |
| LLM-Gateway | `.info/pids/llm-gateway.pid` | eigener Befehl |

## 5. Was schon passt und bleibt

| Baustein | Nutzen |
|---|---|
| `cliAdapter` | Eine Datei `tools/tray.py` genügt: `tb tray`, Seite in localCLI (F8) und Formular in localUI entstehen daraus |
| `ServiceManager` | starten, stoppen, Log, Grund bei Fehlstart |
| `localCLI/jobs.py` | erkennt wiederverwendete PIDs über die Startzeit |
| `local_only.py` | `/tray/command` nur von diesem Rechner |
| `tb_core/lang` | deutsch und englisch |
| Icon | liegt im Wheel |

## 6. Tests (Baseline, Linux, Python 3.12, mit gebautem `tbjs`)

`tb --test desktop`: **34 grün**. Ohne gebautes `tbjs` ist einer rot (`test_serve_local_ui_mountet_tray_api`), das ist kein Tray-Fehler.
Weitere Tray-Tests: `localCLI/tests/test_tray.py`, `test_core/test_tray_daemon_integration.py`, `test_core/test_user_apps.py`, `test_web/test_open_doors.py` (hier nicht einzeln ausgeführt).
