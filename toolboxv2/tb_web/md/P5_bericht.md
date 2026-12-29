# tb_web — Phase 5 (Tests): Bericht

Stand 2026-12-28 · Branch `claude/gracious-carson-46s8g2` · geprüft gegen [`specs.md`](specs.md)

**Phasen:** 1 Bestand · 2 Analyse · 3 Entscheidungen · 4 Specs · **▶ 5 Tests** · 6 Bauen · 7 Validieren · 8 Umstellen · 9 Validieren

**Ergebnis:** 135 Tests in `toolboxv2/tb_web/tests/`. Ohne tb_web sind sie rot, aus dem richtigen Grund. Gegen einen Entwurf außerhalb des Repos sind sie grün, dreimal hintereinander. 70 eingebaute Fehler, jeder macht einen Test rot.

Der Owner hat am 28.12.2026 autonomes Weiterarbeiten bis Phase 9 freigegeben. Damit sind die Tests ab hier eingefroren; jede spätere Änderung steht im Bericht der jeweiligen Phase.

## 1. Gebaut

| Datei | prüft |
|---|---|
| `_app.py` | eine kleine echte Anwendung: ToolBox-App, CloudM mit echten Konten, Mod-Funktionen, FastTB-Routen, Läufe |
| `_helpers.py` | echte Prozesse mit eigenem `TB_HOME`, die der Test fernsteuert, dazu HTTP, WS und der Befehl `python -m toolboxv2.tb_web` |
| `test_isolation.py` | §3, §13 |
| `test_server.py`, `test_ws.py`, `test_sse.py` | §4, mit 1 000 Verbindungen und zwei Web-Workern |
| `test_access.py` | §5: jede Regel für vier Arten von Nutzern, von localhost, aus dem Netz und hinter Proxy, über HTTP, SSE und WS |
| `test_fasttb.py` | §6 |
| `test_runs.py`, `test_bg.py` | §7, §8, mit getöteten und eingefrorenen Workern |
| `test_state.py` | §9 |
| `test_nginx.py` | §10 mit echtem nginx vor zwei Web-Workern |
| `test_settings.py` | §12 |

Keine Attrappe für eigenen Code. Nur `test_isolation.py` benutzt eine Mini-App, weil es prüft, dass tb_web ohne die übrige ToolBox läuft.

## 2. Prüfungen

| | Ergebnis |
|---|---|
| **V1** rot ohne tb_web | alle bis auf einen: `cannot import name 'FastTB'`. Den einen (falsche Manifest-Werte) habe ich danach geschärft |
| **V2** erfüllbar | 135 grün gegen den Entwurf, dreimal hintereinander |
| **V3** Gegenprobe | 70 von 70 erkannt, Tabelle §4. Zwei weitere Proben ändern am Verhalten nichts Messbares und zählen nicht. Drei Lücken fielen dabei auf und sind geschlossen |
| **V4** Laufzeit | rund 55 s mit 4 Workern; was über 1,3 s braucht, steht in `SLOW` |
| **V5** übrige Tests | nur Testeingang und Wheel-Ausschluss berührt; `test_testeingang*.py` grün |
| **V6** Lücken | §5 |

## 3. Was der Entwurf dabei gelernt hat

| Fund | Folge für Phase 6 |
|---|---|
| Friert der tb_com-Vermittler ein, stand die ganze Übernahme still | ob ein Worker lebt, steht jetzt als Herzschlag in tb_data; tb_com weckt nur noch auf |
| `runs.list` verdeckte das eingebaute `list`: kein Weckruf kam je an, der Worker fand Arbeit nur alle 0,5 s | behoben, eigener Test |
| Wartende Läufe starteten in zufälliger Reihenfolge | der Reihe nach |
| `run_cpu` war doppelt vorhanden, die schwächere Fassung gewann. Nach einem Absturz blieb der Rechen-Pool für immer kaputt, nach einem Kill blieben Prozesse zurück | eine Fassung, beides getestet |
| API-Schlüssel über `X-API-Key` wurden nie erkannt (Schreibweise der Kopfzeile), **auch im heutigen Code** ✔ | in tb_web behoben |
| Upload-Dateien ab einer gewissen Größe hatten als Pfad eine Zahl, **auch im heutigen Code** ✔ | in tb_web behoben |

## 4. V3: eingebauter Fehler → roter Test

| Fehler | rot |
|---|---|
| Forwarded-Kopfzeilen zählen nicht: Proxy gilt als localhost | `access`: `test_behind_a_proxy_nobody_is_localhost` |
| Fremder Host-Name gilt als localhost | `access`: `test_behind_a_proxy_nobody_is_localhost` (+1) |
| Netz gilt als localhost | `access`: `test_from_the_net_claiming_to_be_localhost` |
| level_requirements der Funktion erst nach open* | `access`: `test_every_rule_over_api_and_sse` |
| admin_modules wirkt nicht | `access`: `test_every_rule_over_api_and_sse` (+2) |
| CloudM.Auth ist Admin-Modul (alte Vorgabe) | `access`: `test_a_normal_user_still_gets_the_own_profile` |
| open_modules öffnet auch CloudM | `access`: `test_every_rule_over_api_and_sse` |
| Login-Funktionen brauchen Anmeldung | `access`: `test_login_functions_are_open` |
| Handler in der WS-Nachricht ohne Prüfung | `access`: `test_handler_named_in_the_message_is_checked_too` |
| WS-Handler aus dem Pfad ohne Prüfung | `access`: `test_same_rules_over_ws` (+1) |
| WS-Route ohne Prüfung | `access`: `test_behind_a_proxy_nobody_is_localhost` (+3) |
| WS nimmt fremde Herkunft an | `access`: `test_foreign_origin_gets_no_websocket` |
| Schreiben von fremder Herkunft erlaubt | `access`: `test_foreign_origin_cannot_change_anything` |
| open* bei Routen wirkungslos | `access`: `test_without_a_setting_localhost_or_open_else_login` |
| Gerätevertrauen auch im Betrieb | `access`: `test_never_in_production` |
| Metriken für alle | `access`: `test_behind_a_proxy_nobody_is_localhost` (+1) |
| X-Forwarded-For zählt immer | `access`: `test_only_from_our_own_nginx` |
| Bearer-Aufruf bekommt kein Cookie | `access`: `test_bearer_gives_a_cookie_that_works_alone` (+2) |
| Nachrichten einer Verbindung nebeneinander | `ws`: `test_messages_in_order_and_once` |
| Rundruf erreicht andere Worker nicht | `ws`: `test_broadcast_reaches_every_member_once_on_both_workers` (+2) |
| Eigene Rundrufe kommen doppelt | `ws`: `test_broadcast_reaches_every_member_once_on_both_workers` |
| Absender bekommt eigenen Rundruf | `ws`: `test_broadcast_can_leave_out_the_sender` |
| on_disconnect fehlt | `ws`: `test_connect_and_disconnect_only_the_own_handler_once` |
| Unbekannter WS-Pfad wird angenommen | `ws`: `test_unknown_path_is_refused` |
| Handler laufen in einer einzigen Schleife | `ws`: `test_1000_connections_while_8_handlers_block` |
| SSE-Generator läuft nach Trennung weiter | `sse`: `test_generator_ends_when_the_browser_closes` |
| SSE wird gesammelt statt gestreamt | `sse`: `test_100_open_streams_do_not_stop_requests` (+2) |
| Ordnerausbruch möglich | `server`: `test_static_stays_inside_its_folder` |
| Zeitlimit fehlt | `server`: `test_after_15_s_an_error_that_names_background` |
| Beenden wartet nicht auf laufende Anfragen | `server`: `test_a_stuck_request_does_not_hold_the_end_longer_than_5_s` (+1) |
| Beenden wartet ohne Grenze | `server`: `test_a_stuck_request_does_not_hold_the_end_longer_than_5_s` |
| Web-Befehl weicht auf anderen Port aus | `bg`: `test_web_command_fails_loud_on_a_busy_port` |
| Web-Befehl rechnet selbst | `bg`: `test_web_and_bg_as_two_commands` |
| Lauf ohne Stand wird neu gestartet | `runs`: `test_without_state_it_is_an_error_and_never_starts_again` |
| Keine Grenze für Versuche | `runs`: `test_after_3_lost_workers_it_is_over` |
| Alter Worker darf weiter schreiben | `runs`: `test_old_worker_that_comes_back_is_turned_away` |
| Worker gilt sofort als weg | `runs`: `test_short_silence_does_not_count_as_lost` |
| Worker gilt erst nach 20 s als weg | `runs`: `test_8_runs_with_state_survive_a_kill` (+2) |
| Neueste zuerst | `runs`: `test_cancel_running_waiting_and_finished` (+2) |
| parallel wirkt nicht | `runs`: `test_cancel_running_waiting_and_finished` (+1) |
| limit_s wirkt nicht | `runs`: `test_limit_s` |
| Abbrechen erreicht wartende Funktion nicht | `runs`: `test_cancel_reaches_a_function_that_only_waits` |
| Pause wirkt nicht | `runs`: `test_pause_frees_the_slot_and_resume_goes_on` |
| Übernahme vergisst den Stand | `runs`: `test_adopt_goes_on_from_the_given_state` |
| Alte Läufe bleiben für immer | `runs`: `test_finished_runs_go_after_keep_days_open_ones_stay` |
| Aufräumen löscht auch offene | `runs`: `test_finished_runs_go_after_keep_days_open_ones_stay` |
| Weckruf fehlt | `runs`: `test_waiting_worker_starts_at_once` |
| Geplantes Ende zählt als Ausfall | `bg`: `test_sigterm_hands_the_run_over_at_once` |
| Dienst läuft auf jedem Worker | `bg`: `test_exactly_one_and_the_other_takes_over` |
| Dienst startet ohne Wartezeit neu | `bg`: `test_restart_after_1_2_4_seconds` |
| Wartezeit wächst nicht | `bg`: `test_restart_after_1_2_4_seconds` |
| Anzahl ohne Obergrenze | `bg`: `test_limits_from_the_manifest` (+1) |
| Tote Worker werden mitgezählt | `bg`: `test_load_measures_the_real_state` |
| Festes Geheimnis im Quelltext | `state`: `test_generated_secret_is_random` |
| API-Schlüssel nur im eigenen Worker | `state`: `test_api_key_everywhere_and_revoked_everywhere` |
| Sitzungsdaten nur im eigenen Worker | `state`: `test_changed_session_is_seen_by_the_other_worker` |
| Manifest: min > max erlaubt | `settings`: `test_wrong_values_are_loud` |
| Cookie ohne Secure | `settings`: `test_cookie_settings_reach_the_browser` |
| nginx: 503 statt 429 | `nginx`: `test_n2_too_many_is_429_as_json` |
| nginx: Verteilung nach Pfad (heute) | `nginx`: `test_n3_websockets_spread_over_both_workers` |
| nginx: eigene Kopfzeile im location-Block löscht die anderen | `nginx`: `test_n4_security_headers_on_every_answer` (+1) |
| nginx: Skripte ohne Hash ein Jahr im Cache | `nginx`: `test_n5_scripts_are_fresh_after_an_update` |
| nginx: angegebene Adresse wird übernommen | `nginx`: `test_n6_client_cannot_choose_its_address` |
| nginx: unbekannter Pfad liefert Startseite | `nginx`: `test_n6_client_cannot_choose_its_address` (+2) |
| nginx: Uploads über 1 MB abgewiesen | `nginx`: `test_stream_and_upload_pass_through` |
| CPU-Prozesse überleben ihren Worker | `fasttb`: `test_cpu_processes_recover_and_end_with_the_worker` |
| Lauf kennt seinen Nutzer nicht | `fasttb`: `test_run_knows_its_user` (+1) |
| Verbotener Import aus utils | `isolation`: `test_no_forbidden_import_anywhere` |
| Sender-Vermittler hängt: Läufe warten mit | `runs`: `test_old_worker_that_comes_back_is_turned_away` |
| Import öffnet Port | `isolation`: `test_import_opens_no_port_and_no_heavy_module` |

## 5. Lücken

| Nicht geprüft | Warum |
|---|---|
| Windows, macOS, Docker, TLS mit echtem Zertifikat | hier nicht vorhanden |
| echter isaa-Lauf mit Modell | kein Schlüssel; der Weg (`register`, `adopt`, Übernahme) ist geprüft |
| Geschwindigkeit gegen waitress (§16) | Messung in Phase 7 |

**Fund in tb_com, nicht behoben:** Solange der Vermittler-Prozess eingefroren ist (nicht beendet), übernimmt kein anderer. Rundrufe zu anderen Workern warten dann und schlagen nach etwa 8 s mit Meldung fehl.
