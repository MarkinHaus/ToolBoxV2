# utils-Umzug — Phase 3: Entscheidungen

2026-12-31 · Lesezeit: 3 Minuten.

## Paket A: vom Owner vorgegeben, umgesetzt

| Nr | Entscheidung | Herkunft |
|---|---|---|
| E1 | `brodcast` raus, mit `EventManager` als einzigem Nutzer | Auftrag; tb_com Specs §13 |
| E2 | `proxy` raus, mit `tb -fg` und dem Daemon-Port 6587, der nur für ihn da war | Auftrag; Folge |
| E3 | `security` bleibt in `utils` | Auftrag |
| E4 | `utils/system/ci` → `tb_core/ci`, ohne Weiterleitung am alten Ort | Auftrag |
| E5 | Fundament-Fehler F1–F9 behoben | Auftrag |

## Paket B: Auswahl durch den Owner

Nichts davon ist angefasst. Antwort reicht als „B1–B6 ja, B7 nein“.

| Nr | Was | Zeilen | Warum | Empfehlung |
|---|---|---|---|---|
| **B1** | `extras/gateway_live_client` | 838 | 0 Nutzer, Pakete fehlen | **löschen** |
| **B2** | `system/ipy_completer` mit Test | 75 | nur der eigene Test | **löschen** |
| **B3** | `extras/reqbuilder` | 36 | Rumpf ohne Inhalt; `ModManager` ruft ihn an 4 Stellen | **löschen**, Aufrufe mit |
| **B4** | Befehl `tb run` | wenige | Modul gibt es nicht | **löschen** |
| **B5** | `mods/P2PRPCClient`, `P2PRPCServer` | 333 | kein Aufrufer; tb_com Specs §13 | **löschen** |
| **B6** | `mods/SocketManager` | 1378 | seit Paket A ohne Aufrufer im Produktcode | **löschen**, ein localUI-Test bekommt einen anderen Mod |
| **B7** | `mods/WebSocketManager` mit `flows/desktop/bgws` | 700 | nur der Flow nutzt ihn; tb_com Specs §13 | **löschen** |
| **B8** | `tb p2p`, `clis/tcm_p2p_cli`, `tcm/` (Rust) | 2836 | `tb com` ersetzt es | **löschen**, sobald du keinen Tunnel mehr damit betreibst |
| **B9** | MinIO-Teile in `tb user` | 91 Stellen | MinIO gibt es nicht mehr; auch `minio` in der `mini`-Feature-Liste | **löschen** |
| **B10** | `extras/notification` | 1269 | kein Aufruf gefunden | **erst fragen**: nutzt ein eigener Mod es? |
| **B11** | `tb db` | 392 | überschneidet sich mit `tb data` | **behalten**, bis `tb data` alles kann |

Reparieren statt löschen, eigener kleiner Schritt: `tb access --help`, `tb LiveSync` ohne Terminal, `tb ytss` (Abhängigkeit `bottle`), Dienst-Eintrag `mcp`.
