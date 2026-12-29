# tb_com — Phase 1: Bestand

Stand: `9dc0b50` · 2026-12-27 · Nur Beobachtung, kein Produktcode geändert.
Phasenplan: 1 Bestand · 2 Analyse · 3 Entscheidungen (mit Owner) · 4 Specs · 5 Tests · 6 Bauen · 7 Validieren · 8 Umstellen · 9 Validieren.

**Vorgabe Owner (27.12.):** tb_com hält ZMQ und den Pub/Sub-Kanal, ist die Grundlage für tb_web und verbindet einzelne TB-Prozesse direkt und sicher (große Daten, Zusammenarbeit in Echtzeit, Arbeitsteilung auf eigenen und fremden Nodes).

## 1. Was heute Prozesse oder Rechner verbindet: 11 Bausteine

| # | Baustein | Datei (Zeilen) | Aufgabe heute | Transport | Schutz |
|---|---|---|---|---|---|
| A | `ZMQEventManager` | `utils/workers/event_manager.py` (1547) | Bus der Worker: Pub/Sub, RPC, HTTP→WS, Leader-Wahl, Topologie | ZMQ TCP, 127.0.0.1:5555–5558 | optionales `cluster_secret` im Payload |
| B | `ZMQWSBridge` + WS-Worker | `workers/ws_bridge.py` (387), `ws_worker.py` (1068) | App → Browser und zurück, Kanäle | Bus A + WebSocket | Session-Prüfung im WS-Worker |
| C | `InterfaceRegistry` | `workers/interface_registry.py` (163) | icli-/Minu-Tasks live melden | Bus A | wie A |
| D | `SocketManager` | `mods/SocketManager.py` (1378) | TCP/UDP-Sockets, Dateien senden, „Peer“ | TCP/UDP roh | keiner |
| E | `DaemonUtil` / `ProxyUtil` | `utils/daemon/` (425), `utils/proxy/` (188) | App-Methoden im Hintergrundprozess aufrufen | D, Port 6587, Default `0.0.0.0` | `TB_R_KEY` bzw. localhost = frei |
| F | Mod `EventManager` + `brodcast` | `mods/EventManager/module.py` (789), `utils/brodcast/` (84) | Events über Ebenen (instance/local/local_network/global_network), LAN-Suche | E, Ports 6568/6567/6588/6587, UDP 44667 | wie E |
| G | `P2PRPCServer/Client` | `mods/P2PRPC*.py` (333) | Mod-Funktionen entfernt aufrufen, mit Whitelist | TCP, gedacht über H | Fernet, Schlüssel aus `TB_R_KEY` |
| H | **TCM** + `tb p2p` | `tcm/src/main.rs` (649), `utils/clis/tcm_p2p_cli.py` (2187) | direkte Verbindung über NAT mit Relay; Chat, Datei, Voice | TCP + UDP-Punch | ChaCha20, Schlüssel aus Relay-Passwort |
| I | `CloudM.LiveSync` | `mods/CloudM/LiveSync/` (~6 060) | Ordner-Sync zwischen Geräten | WebSocket 8765 + MinIO | AES-GCM, Share-Token |
| J | `WebSocketManager` | `mods/WebSocketManager.py` (662) | eigener WS-Server/Client mit Pools | WebSocket 8765 | keiner |
| K | Obsidian-Sync | `mods/isaa/extras/obsidian/sync_service.py` (640) | Vault-Sync | WebSocket 8765 | JWT mit festem Default-Secret |

Dazu der **Instanz-Vertrag** in `tb_manifest` (`instances.py`, `remote.py`): die Client-Seite ist fertig (`com_address`, Leader/Follower, Heartbeat), die Server-Seite (`POST /instances`) fehlt.

## 2. File-Map: wer nutzt was

| Baustein | Produktive Aufrufer |
|---|---|
| A | `server_worker`, `ws_worker`, `fast_tb`, `fast_tb_handler`, `tauri_integration`, `cli_worker_manager`, `debug_runner`, `dev_runner` |
| B | `server_worker:1799`, `fast_tb_handler:929`, `extras/notification.py`, `toolbox.py` (`ws_send`, `ws_broadcast`) |
| C | `flows/isaa/icli.py` (307, 410, 15509), `mods/Minu` (866), `mods/icli_web/client.py` (402) |
| D | nur E |
| E | `__main__.py` (1775 Daemon, 1853 Proxy), `getting_and_closing_app.py`, F |
| F | nur `mods/WhatsAppTb` holt die Instanz; **kein** Aufrufer von `register_event`/`trigger_event` außerhalb des Mods |
| G | **keiner** (nur die generierte Enum-Liste) |
| H | `tb p2p`, `service_manager`, `user_dashboard`, `tb status` |
| I | eigene CLI (`LiveSync/cli.py`), `flows/isaa/vfs_remote_sync.py`, `server_worker`, Account-Sync (`first_run`, `wizard_api`) |
| J | nur `flows/desktop/bgws.py`, und das ruft `start_server` auf, das es im Mod nicht gibt |
| K | nur eigener Standalone-Start |
| `ZMQEventBridge` (`toolbox_integration.py:486`) | **keiner** |

## 3. Ports

| Port | Wer | | Port | Wer |
|---|---|---|---|---|
| 5555–5558 | ZMQ-Bus | | 8468 | WS-Worker |
| 6587 | Daemon | | **8765** | LiveSync, WebSocketManager, Obsidian (**3×**) |
| 6567, 6568, 6588 | Mod EventManager | | 9000 | TCM-Relay |
| 44667/UDP | LAN-Suche | | 8888 | P2PRPC |

## 4. Konfiguration

| Quelle | Schlüssel |
|---|---|
| Manifest | `workers…zmq.*` (Endpunkte, HWM, `cluster_secret`), `instances`, `remote`, `heartbeat_s` |
| Env | `TB_R_KEY` (Daemon, EventManager, P2PRPC **und** alter Device-Key), `TB_CLUSTER_SECRET`, `TOOLBOXV2_BASE_HOST/PORT`, `TOOLBOXV2_REMOTE_IP/PORT` |
| Eigene Datei | `tcm/config.toml` je Instanz, Passwort im Klartext |

## 5. Tests (Baseline, eigene venv, Py 3.12, `pytest` direkt)

| Satz | Ergebnis |
|---|---|
| LiveSync | 135 passed, 1 skipped |
| Daemon/Proxy, `brodcast`, `tb_manifest` Instanzen + Remote | 30 passed |
| Live-UI-Owner, `test_web/test_workers` | 135 passed, **1 failed** (Alt-Fehler `test_format_html_string`, betrifft HTML, nicht tb_com) |
| Bus A: Zustellung, RPC, Failover | **keine Tests** |
| G, H (TCM) | **keine Tests** |

Vergleichslauf über `tb --test` folgt in Phase 5.
