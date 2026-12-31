# utils-Umzug — Phase 1: Bestand

Stand: `34b3bd8` · 2026-12-31 · Lesezeit: 5 Minuten.
Phasenplan: 1 Bestand · 2 Analyse · 3 Entscheidungen · 4 Specs · 5 Tests · 6 Bauen · 7 Validieren · 8 Umstellen · 9 Validieren.

`toolboxv2/utils`: 92 Dateien, 48.547 Zeilen. „Nutzer“ = Dateien im Produktcode, die das Modul importieren (Tests nicht gezählt).

| Zeichen | Bedeutung |
|---|---|
| ✅ | läuft und wird gebraucht |
| ⚠️ | läuft, hat aber einen Befund |
| ❌ | defekt |
| 💤 | ohne echten Nutzer |

## 1. Grundgerüst (`utils/`, `utils/system`): Kandidaten für `tb_core`

| Modul | Zeilen | Nutzer | Aufgabe | Zustand |
|---|---|---|---|---|
| `toolbox.py` | 2686 | 81 | `App`: Mods laden, Funktionen ausführen | ⚠️ K1–K12 aus der tb_core-Analyse |
| `system/types` | 3423 | 86 | `Result`, `RequestData`, `AppArgs`, `AppType` | ⚠️ zu groß, gemischt |
| `system/getting_and_closing_app` | 142 | 184 | `get_app`, App schließen | ✅ |
| `system/main_tool` | 184 | 22 | Basisklasse der Mods | ✅ |
| `system/all_functions_enums` | 571 | 16 | erzeugte Namen aller Funktionen | ✅ erzeugt, nicht von Hand ändern |
| `system/feature_manager` | 844 | 6 | Features an/aus, Abgleich | ✅ |
| `system/session` | 576 | 6 | Sitzung gegen die Cloud | ✅ |
| `system/state_system` | 435 | 5 | Dateistand, Versionen | ✅ |
| `system/profile` | 159 | 8 | Profil lesen | ✅ |
| `system/file_handler` | 140 | 9 | verschlüsselter Schlüsselspeicher | ✅ hängt an `security` |
| `system/interface_registry` | 104 | 3 | registrierte Oberflächen | ✅ |
| `system/user_apps` | 64 | 4 | Apps je Nutzer | ✅ |
| `system/cache` | 59 | 4 | Datei- und Speicher-Cache | ✅ |
| `system/code_paths` | 42 | 12 | Pfade zum Code | ✅ |
| `system/exe_bg` | 35 | 1 | Programm im Hintergrund starten | ✅ |
| `system/legacy_value`, `terminal`, `singelton_class` | 45 | 6 / 3 / 12 | kleine Helfer | ✅ |
| `system/ci/*` | 1757 | 6 | Pakete bauen, Version, Binary | ⚠️ Version im Bericht immer „?“ |
| `system/ipy_completer` | 75 | **0** | Vervollständigung für IPython | 💤 nur der eigene Test |

## 2. Prozesse und Verbindung

| Modul | Zeilen | Nutzer | Aufgabe | Zustand |
|---|---|---|---|---|
| `brodcast/` | 84 | 1 (`EventManager`) | Server im LAN per UDP finden | ❌ Test rot, Port ohne Vorgabe |
| `proxy/` | 188 | 3 | `App` eines anderen Prozesses über Port 6587 | ❌ Gegenstelle endete sofort |
| `daemon/` | 425 | 2 | Auto-Start-Dienste, Zustand melden | ❌ endete sofort (P2 §2) |

## 3. Bleibt in utils

| Modul | Zeilen | Nutzer | Aufgabe | Zustand |
|---|---|---|---|---|
| **`security/cryp`** | 537 | 27 | Verschlüsselung, Schlüssel | ✅ bleibt (Vorgabe Owner) |
| `extras/Style` | 770 | 48 | Farben, Spinner im Terminal | ✅ |
| `extras/mkdocs` | 3806 | 7 | Doku-Index, Suche | ⚠️ `WindowsError` gibt es nur auf Windows |
| `extras/code_analyzer/*` | 7038 | 4 | `tb analyze` | ✅ |
| `extras/registry_client` | 2367 | 7 | Mod- und Feature-Registry | ✅ |
| `extras/notification` | 1269 | 2 | Systemmeldungen | 💤 nur weitergereicht, kein Aufruf gefunden |
| `extras/db/scoped_storage` | 1070 | 3 | Speicher je Nutzer | ⚠️ überschneidet sich mit `tb_data` |
| `extras/gateway_live_client` | 838 | **0** | Sprach-Client fürs LLM-Gateway | 💤❌ `pyaudio`, `webrtcvad` nirgends angegeben |
| `extras/install/*` | 2270 | 2 | Upload und Update in Teilen, ZIP prüfen | ✅ |
| `extras/depsy` | 601 | 1 | `tb depsy` | ✅ |
| `extras/dev_runner` | 364 | 1 | Entwicklungsmodus für Mods | ✅ |
| `extras/base_widget` | 290 | 11 | Widget-Basis | ✅ |
| `extras/live_debugger` | 174 | 1 | Debugger im Betrieb | ✅ |
| `extras/pt_spinner_patch`, `gist_control`, `blobs`, `qr`, `show_and_hide_console`, `helper_test_functions` | 394 | 1–8 | kleine Helfer | ✅ |
| `extras/reqbuilder` | 36 | 1 | `requirements` erzeugen | ❌ Rumpf: „Not Implemented“ |

## 4. CLIs (`utils/clis`)

| Datei | Zeilen | Befehl | Aufgabe | Zustand |
|---|---|---|---|---|
| `cli_registry` | 1502 | `tb registry` | Mods suchen, laden, hochladen | ❌ `ags` statt `args` |
| `service_manager` | 1033 | `tb services` | Dienste starten, stoppen, Autostart | ⚠️ Eintrag `mcp` nennt ein Modul, das es nicht gibt |
| `cli_worker_manager` | 1033 | `tb workers` | Web-Worker | ✅ |
| `manifest_cli` | 1006 | `tb manifest` | Manifest lesen, setzen, prüfen | ✅ |
| `manifest_service_manager` | 322 | über `tb manifest` | Dienste aus dem Manifest | ✅ |
| `config_wizard` | 1212 | über `tb manifest` | geführte Einrichtung | ✅ |
| `tauri_cli` | 1309 | `tb gui` | Desktop-App bauen, starten | ✅ |
| `venv_runner` | 974 | `tb venv` | Python-Umgebungen | ✅ |
| `user_manager` | 828 | `tb user` | Nutzer verwalten | ⚠️ MinIO-Teile, MinIO gibt es nicht mehr |
| `cli_jsx_server` | 639 | `tb jsx` | JSX-Entwicklungsserver | ✅ |
| `llm_gateway_cli` | 551 | `tb llm-gateway` | LLM-Gateway | ✅ |
| `cli_mkdocs` | 486 | `tb mkdocs` | Doku abfragen | ✅ |
| `db_cli_manager` | 392 | `tb db` | Datenbank-Status | ⚠️ überschneidet sich mit `tb data` |
| `docker_image_cli` | 365 | `tb docker-image` | Images bauen | ✅ |
| `tcm_p2p_cli` | 2187 | `tb p2p` | Tunnel über Rust (`tcm/`) | ⚠️ `tb com` ersetzt es |
| `cli_printing`, `cli_input`, `cli_oauth` | 703 | — | Ausgabe, Eingabe, Anmeldung | ✅ |

Befehle außerhalb von `utils/clis` mit Befund (`tb <x> --help` für alle 34 ausgeführt):

| Befehl | Befund |
|---|---|
| `tb run` | ❌ Modul `utils.clis.tb_lang_cli` gibt es nicht |
| `tb access --help` | ❌ `KeyError` statt Hilfe |
| `tb ytss` | ❌ braucht `bottle`, steht in keiner Abhängigkeit |
| `tb LiveSync` | ⚠️ ohne Terminal: Traceback statt Meldung |
| `tb version --help` | ⚠️ zeigt nur die Kurzform, Exit 1 |

✅ heißt hier: Import und `--help` laufen, wo möglich auch ein lesender Aufruf (`status`, `list`, `show`). Schreibende Wege wurden nicht einzeln ausgeführt.
