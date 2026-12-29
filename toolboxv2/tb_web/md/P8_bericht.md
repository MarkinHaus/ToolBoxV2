# tb_web — Phase 8 (Umstellen): Bericht

Stand 2026-12-28 · geprüft gegen [`specs.md`](specs.md), neu dort: §21 · vorher: [`P7_bericht.md`](P7_bericht.md)

**Ergebnis:** Die ganze ToolBox läuft auf tb_web, `utils/workers` ist gelöscht. HTTP, WS und SSE teilen sich einen Port. Zusammen sind das rund 20 000 Zeilen weniger. **Neu rot: 0.**

## 1. Was umgestellt ist

| Teil | Jetzt |
|---|---|
| `tb workers` | startet Web-Worker, bg-Worker nach Last und localUI. Tauscht bei `update` einen nach dem anderen aus, ohne Ausfall |
| localUI, Tray, Wizard, Desktop | in `tb_core/localUI`, ein Port 8467 |
| Hauptseite | selbst eine FastTB-App, `tb_web/default_app.py` |
| tbjs | in `tb_web/tbjs`, kleine Fassung (403 KB), Token als Subprotokoll statt in der Adresse |
| Minu | Ansichten liegen in tb_data, jeder Worker kann weitermachen |
| **isaa** | ein Agentenlauf läuft im bg-Worker, lässt sich mitten im Lauf abgeben und wieder holen |
| Kurse, llama_lab, Container, Benchmark, Live-Ansicht | auf tb_web, nichts startet mehr beim Import |
| Manifest | nur noch `tb-manifest.yaml`, keine `config.yaml` |
| Doku | `docs/runtime/` neu geschrieben, 14 Seiten über gelöschten Code entfernt, alte Adressen leiten weiter |

**Agentenlauf abgeben** (`mods/isaa/agent_run.py`): Der Stand wird vor jedem Schritt gesichert. Stürzt der Worker ab, macht ein anderer dort weiter. Die isaa UI hat dafür Adressen (`/api/agent_runs`, `/api/chats/<id>/to_background`), aber noch **keinen Knopf**.

## 2. Geprüft

| Prüfung | Ergebnis |
|---|---|
| Ganze Suite gegen den Stand vor tb_web | neu rot 0. 13 Tests waren zuerst auffällig: 10 (Narrator) sind heute auch ohne tb_web rot, 2 scheitern nur unter Last und sind allein grün, 1 (nginx-Adresse im Compose-Test) ist auf einen Port umgeschrieben |
| Agentenlauf mit echten Prozessen: im Worker, nach Absturz, abgeben und zurückholen | 3 grün; ohne Sicherung des Stands wird der Absturz-Test rot |
| `tb workers` mit echten Prozessen | 9 grün |
| tbjs, Browser-Erweiterung | 256 und 164 grün |
| Neue Sicherheitstests gegen den Stand von Phase 7 | 7 Tests rot, wie es sein soll |
| Paket gebaut, frisch installiert, aus fremdem Ordner gestartet (Python 3.11, 3.13) | Route und Hintergrund-Lauf gehen |
| Beispiele der neuen Doku | ausgeführt |

## 3. Beim Umstellen gefunden und behoben

| Fund | Jetzt |
|---|---|
| Neue WS-Verbindung wurde getrennt, wenn der Server gerade kurz beschäftigt war | bleibt offen |
| Frische Installation in Produktion: Login ohne Geheimnis brach ab | `tb workers` legt es beim Start an |
| Benchmark-Oberfläche verschluckte Strg+C direkt nach dem Start | endet sofort |
| Konto-Abgleich mit dem Gerät hing am alten HTTP-Worker | läuft in localUI |
| 9 Funde der Nachprüfung von Phase 7 (Cookies nach dem Abmelden, Referer, WS-Rückstand …) | behoben, mit Tests |

**Alte Fehler, die mit dem Umbau weg sind:** Das Update lief aus der nginx-Gruppe hinaus. `worker-stop` traf einen leeren Manager. `/live/mgr` bekam immer 403. Alle `TB_HOME` teilten sich eine Zustandsdatei. Minu gab fremde Ansichten heraus. Zwei localUI-Prozesse hätten Zeitpläne doppelt ausgeführt.

## 4. Geänderte Tests

| Was | Warum |
|---|---|
| Gelöscht: `test_live_proxy`, `test_session_custom`, ein waitress-Test, die `async`-Zwillinge in `test_local_trust` | der geprüfte Code ist weg; die normale Fassung bleibt geprüft |
| Ein Port statt zwei: `test_port_unification`, `test_live_ui_owner`, `test_compose_consistency`, `test_a3`, tb_browser, tbjs | E6 |
| 401 **oder** 403 für fremde Seiten: localUI, Benchmark, `test_a3` | die Anmeldung lehnt jetzt vorher ab, durch kommt weiter nichts |
| `test_worker_secret_autogen` | Cookie-Geheimnis liegt in tb_data (§19); neu geprüft: `tb workers` gibt allen dasselbe |
| `test_cli_service_manager` | den Vermittler `broker` gibt es nicht mehr |
| `test_run` (localCLI): `user rotate-minio` statt `session generate-secret` | den Befehl gibt es nicht mehr |
| Nur Importpfade oder Startbefehl: `test_a4`, `test_cors_policy`, `test_wp3_data_api_strecke`, `test_wizard_*`, `test_first_run_onboarding`, `test_endpoint_dist_dir`, `test_data_root`, `test_worker_manager_symlink`, `test_stubs`, `test_fast_tb`, `test_server_worker_auth`, `test_auth_flow`, `feature_tests_progressive`, `test_config_wizard`, `test_manifest_*`, `test_testeingang`, gui_tray, `test_app_mount_alias` | Umzug |

## 5. Was du wissen musst

- **Weg sind** `tb broker`, `tb session`, `tb ws_worker`. `tb http_worker` startet einen einzelnen Web-Worker. Niemand muss mehr einen Vermittler starten.
- **Desktop-App und Server zusammen aktualisieren.** Die neue Oberfläche spricht WS nur mit einem Server, der tb_web hat.
- **Rust nicht übersetzt.** `worker_manager.rs` kennt nur noch einen Port; geprüft ist nur die Schreibweise, denn hier fehlen die Abhängigkeiten.
- Nicht geprüft: Windows, macOS, echte Anmeldung bei Discord oder Google.
- In Teil 1 war versehentlich eine Logdatei mit Startmeldungen im Commit. Sie ist wieder raus, der Ordner wird jetzt ignoriert. In der Historie steht sie noch.
- `flows/isaa/atomic_icli.json` ist ein erzeugter Schnappschuss und enthält noch alte Pfade.
- `mods/icli_web/voice.py` war nie angeschlossen und ist es weiter nicht.
