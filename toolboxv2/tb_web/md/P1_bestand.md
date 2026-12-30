# tb_web — Phase 1: Bestand

Stand: `e3a0863` · 2026-12-28 · Nur Beobachtung, kein Produktcode geändert.
✔ = hier ausgeführt · ◆ = im Code gelesen

**Phasen:** **▶ 1 Bestand** · 2 Analyse · 3 Entscheidungen (mit Owner) · 4 Specs · 5 Tests · 6 Bauen · 7 Validieren · 8 Umstellen · 9 Validieren

## 0. Vorgaben des Owners (28.12.)

| # | Vorgabe |
|---|---|
| V1 | Umfang: **tbjs, http_worker, ws_worker, FastTB** |
| V2 | tb_web importiert **nichts aus `utils`**, nur aus anderen `tb_*`-Ordnern |
| V3 | tb_web **muss tb_com benutzen** |

Schon früher entschieden: HTTP/WS für Browser und `POST /instances` gehören tb_web (tb_com E2, specs §1). `ws_bridge` und `EventType.WS_*` bleiben tb_web und laufen über tb_com-Kanäle (specs §13). Rohfassung im `README.MD`: Worker halten, `dist` über nginx ausliefern, `get_manifest()` öffentlich.

## 1. Bausteine

| # | Baustein | Datei (Zeilen) | Aufgabe heute |
|---|---|---|---|
| A | **http_worker** | `utils/workers/server_worker.py` (3542, davon rund 870 HTML für `/live`) | WSGI über waitress: Login, `/api/<Mod>/<Funktion>`, SSE, Dateien, CORS/CSRF, `/live`, Konto-Sync |
| B | **ws_worker** | `ws_worker.py` (1068), `ws_bridge.py` (387) | hält Browser-Verbindungen, reicht Nachrichten über ZMQ an A weiter |
| C | **FastTB** | `fast_tb.py` (1263), `fast_tb_handler.py` (1253), `fast_tb_defaults.py` (689) | Routen im FastAPI-Stil, umhüllt A; Apps teilen sich einen Port |
| D | FastTB-Zubehör | `workers/fast/*.py` ohne Demos (1479) | alte lokale UI, Tray, Wizard, Live-Proxy, Port-Datei |
| E | Sitzung | `session.py` (1137), `session_custom.py` (299) | signiertes Cookie, Token, Gerätevertrauen |
| F | Konfiguration | `config.py` (633) | `config.yaml` + 14 Envs, wird aus dem Manifest erzeugt |
| G | Verwaltung | `utils/clis/cli_worker_manager.py` (2440) | Prozesse, nginx-Datei, Gesundheit, Verwaltungs-API |
| H | Starter | `tauri_integration.py` (433), `debug_runner.py` (247), `extras/dev_runner.py` | Desktop, Debug, Mod-Entwicklung |
| I | Nebenteile | `upload_manager.py` (399), `toolbox_integration.py` (554), `interface_registry.py` (163) | Uploads, zweite Zugriffsprüfung, Live-Tasks |
| J | **tbjs** | `tbjs/src` (11 982 JS, 3 181 CSS) | Browser-Framework: API, WS, SSE, Router, Login, UI |

`event_manager.py` (1547) ist der alte Bus. Er entfällt mit tb_com.

## 2. Wer nutzt was

| Baustein | Aufrufer |
|---|---|
| A, B, G | `tb http_worker`, `tb ws_worker`, `tb workers`, `tb-workers.service`, Docker, Desktop |
| C | `tb_core/localUI`, `flows/desktop/doc_server`, Mods `Minu`, `Kurse`, `ContainerManager`, `llama_lab`, `isaa` (UI, OBS, Bench) |
| D | `tb_core/localUI`, `localCLI`, Tray, Desktop (Rust liest die Port-Datei) |
| B, `app.ws_send` / `ws_broadcast` | `talk`, `ChatModule`, `Minu`, `isaa/ui`, `isaa/extras`, `llama_lab`, Vorlage im `ModManager` |
| `AccessController` | `server_worker`, `CloudM/extras.py`, zweite Fassung in `toolbox_integration.py` ohne Aufrufer |
| J | `toolboxv2/index.js` → `dist/`, 7+ Mods über `window.TB`, `tbjs.css` in FastTB, localUI übernimmt die Stil-Werte |

**Doppelt vorhanden:** `AccessLevel` 4×, `AccessController` 2×, `SessionData` 2×. Eigene WS-Clients statt `TB.ws`: in tbjs selbst 3× (HUD, Minu, Desktop), dazu Mods.

## 3. Was V2 heute im Weg steht ✔

Importe aller Dateien A–I, ohne `utils/workers` untereinander:

| Heute gebraucht | Wofür | Ersatz in `tb_*` vorhanden? |
|---|---|---|
| `get_app`, `App` | Mod-Funktionen aufrufen | **nein** |
| `RequestData`, `Result` (`utils.system.types`) | Anfrage und Antwort | **nein** |
| `profile`, `user_apps`, `config_wizard`, `legacy_value` | Einrichtung, App-Liste (D) | **nein** |
| `CloudM.auth.device_account`, `LiveSync.data_api_sync` | Gerätevertrauen, Konto-Sync | **nein** (`mods`, nicht `utils`) |
| `extras.notification` | Browser-Hinweise | **nein** |
| `cli_printing`, `Spinner` | Ausgabe | **nein** |
| `BlobFile` | Wizard-Zustand | ja, `tb_data` |
| `get_logger` | Log | ja, `tb_logger` |
| `tb_root_dir`, Pfade | Dateien finden | teils, `tb_manifest` |
| `ZMQEventManager` | Bus | ja, `tb_com` |

- `from toolboxv2 import get_app` sieht sauber aus, kommt aber auch aus `utils`.
- `tb_core` enthält kein App-Objekt. Es zieht selbst aus `utils`, auch FastTB. Zieht FastTB nach tb_web, zeigt `tb_core → tb_web`; `tauri_integration` zeigt heute umgekehrt auf `tb_core.localUI`. Beides zusammen wäre ein Kreis.
- `tb_com`, `tb_data`, `tb_logger`, `tb_manifest` importieren nichts aus `utils`.
- tb_com wird von A–I noch **nirgends** benutzt.

## 4. Ports und Start

| Port | Wer | | Port | Wer |
|---|---|---|---|---|
| 8000 ff. | HTTP-Worker, nur mit nginx (Default 4) | | 5555–5558 | alter ZMQ-Bus |
| 8467 | lokale UI | | 9010 | Verwaltungs-API |
| 8468 | WS-Worker | | 80 / 443 | nginx |

Fünf Wege starten dieselben Teile: `tb workers`, `tb http_worker` / `ws_worker`, FastTB `serve()`, Desktop (`tauri_integration`), Debug/Dev-Runner. `tb workers` startet auf 8467 noch die **alte** UI (`fast/local_ui.py`), Desktop und `tb local-ui` die neue aus `tb_core`. ◆

Konfiguration: Manifest `workers.*`, `nginx.*`, `services.zmq.*` → `config.yaml` → `config.py` mit eigenen Defaults und Envs.

## 5. Auffällig (Bewertung in Phase 2)

Live-Probe: Broker, WS-Worker und 1 bzw. 2 HTTP-Worker als echte Prozesse, eigene Ports, eigenes `TB_HOME`.

| # | Beobachtung | Beleg |
|---|---|---|
| B1 | **Kanal-Broadcast kommt nie an.** In `ws_worker.py:619` fehlt die Anmeldung des Handlers | ✔ 0 Nachrichten; mit Anmeldung kommt sie an |
| B2 | **Jede WS-Nachricht wird von allen HTTP-Workern bearbeitet** | ✔ 2 Worker → Handler läuft 2×, 2 Antworten |
| B3 | **WS mit `?session_token=` findet keinen Handler.** Das hängt tbjs an, sobald man angemeldet ist | ✔ keine Antwort, ohne Parameter schon |
| B4 | Mit diesem Parameter wird auch das gültige Cookie ignoriert | ✔ Level 0 statt 1 |
| B5 | WS-Routen mit Platzhalter (`/ws/openChat/{room}`) werden nicht gefunden | ✔ Handler angemeldet, keine Antwort |
| B6 | `/sse/<Mod>/…` gibt 404 im HTTP-Worker. Canvas, UltimateTTT und TruthSeeker rufen das auf | ✔ Pfad `/sse/CloudM/x`; Aufrufer ◆ |
| B7 | **Schon der Import** von `Kurse` oder `llama_lab` startet Bus und WS-Server auf 5555 und 8468 | ✔ Ports vorher zu, nachher offen; Gegenprobe `welcome`: bleiben zu |
| B8 | `/metrics` antwortet ohne Anmeldung; nginx leitet es nicht weiter | ✔ 200; nginx ◆ |

## 6. Tests (Baseline, Py 3.12)

| Satz | Ergebnis |
|---|---|
| `tb --test web` | 136 passed, 41 skipped, **1 failed** (`test_format_html_string`, Alt-Fehler), **3 errors** (`test_web.py`: Fixture `tf` fehlt) |
| `tb --test localui` | 304 passed, 5 skipped, **2 failed**, **11 errors** (gezeigte Fehler: `playwright` fehlt in der Test-venv) |
| Dateien in `test_core`, `test_mini`, `test_clis`, `test_data_umstellung`, die Worker berühren (`pytest` direkt) | 299 passed, 10 skipped, **1 failed** (`test_disk_not_mutated`) |
| tbjs `jest` | 254 passed, Abdeckung 22 % der Anweisungen |
| tbjs `webpack` | baut, `tbjs.js` 2,2 MiB; `tbjs.css` identisch mit dem Repo |
| WS-Weg Browser → Worker → Handler → zurück mit echten Prozessen | `test_websocket.py` überspringt sich ohne laufenden Server; der Default-Lauf prüft den Weg also nicht |

Nicht geprüft: nginx (hier nicht installiert), Desktop, Docker, Windows, Browser gegen echte Worker.
Nebenbei: `tb --test web` installiert `playwright` per `pip` in das System-Python.

## 7. Das muss Phase 3 klären

1. **Woher kommt das App-Objekt?** V2 verbietet `get_app`. Wege: tb_web spricht über tb_com mit dem App-Prozess, die App wird von außen hineingereicht, oder der Kern zieht zuerst nach `tb_core`.
2. Gilt V2 auch für `mods` (CloudM-Login)? Der Wortlaut „nur von den anderen tb_ Ordnern“ sagt ja.
3. Ziehen E, F, G und D mit um, oder nur der genannte Umfang?
4. Zieht der tbjs-Quellcode in den Ordner `tb_web/` oder nur seine Auslieferung?
