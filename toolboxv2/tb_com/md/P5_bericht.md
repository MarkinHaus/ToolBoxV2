# tb_com — Phase 5 (Tests): Bericht

Stand 2026-12-28 · Branch `claude/sleepy-feynman-h61qha` · geprüft gegen [`specs.md`](specs.md) (freigegeben 2026-12-28)

**Ergebnis:** 140 Tests in `toolboxv2/tb_com/tests/`. Ohne tb_com: 140 rot, aus dem richtigen Grund. Gegen einen Entwurf: 140 grün, sechsmal hintereinander. 54 eingebaute Fehler, jeder macht den zuständigen Test rot. Kein Produktcode im Repo.

## 1. Gebaut

| Datei | Tests | prüft |
|---|---|---|
| `_helpers.py` | – | echte ToolBox-Prozesse mit eigenem `TB_HOME`, die der Test fernsteuert (`p("ausdruck")`), dazu Koppeln, Manifest schreiben, hart beenden und ein rohes Programm am Port |
| `test_hub.py` | 14 | §2: genau ein Vermittler, Absturz, Übergabe, 10 000 Nachrichten, Umlaufzeit |
| `test_channels.py` | 20 | §4, §5: Ebenen, `hidden`, `to=`, Größen, `missed`, Callbacks |
| `test_streams.py` | 11 | §5: Prüfsumme, Fortsetzen, 1 GiB mit wenig Speicher |
| `test_tasks.py` | 25 | §6: jede Zeile der Tabelle |
| `test_security.py` | 29 | §7: Schlüssel, Einladung, Rechte, Sperren, Manifest |
| `test_link.py`, `nat_lab.py` | 17 | §8: LAN, Relay, direkt durch NAT |
| `test_share.py` | 9 | §9 Fall C mit zwei tb_data-Speichern |
| `test_cli.py` | 7 | §12 über den echten Eingang |
| `test_settings.py`, `test_isolation.py` | 8 | §11, §3 |
| `conftest.py`, `test_testeingang.py` | – | Bereich `com`, eigener Prozess, langsame Tests in `SLOW` |

## 2. Prüfungen

| | Ergebnis |
|---|---|
| **V1** rot ohne tb_com | 140 von 140. Ursache fast überall `tb_com has no attribute 'open'`, sonst fehlender Befehl `tb com`. Keine Sammelfehler |
| **V2** erfüllbar | 140 grün gegen einen Entwurf außerhalb des Repos, auch über `tb --test com` |
| **V3** Gegenprobe | 54 von 54 Fehlern erkannt, Tabelle §4. Beim ersten Lauf blieben 7 unentdeckt: 5 Tests wurden geschärft, 2 Fehlerproben waren falsch gebaut. Zwei fehlende Tests (Prüfsumme, doppelter Auftrag) fielen schon beim Schreiben der Liste auf |
| **V4** Laufzeit | rund 60 s mit 4 Workern. Was über 1,3 s braucht, steht in `SLOW` |
| **V5** übrige Tests | `tb --test` vorher und nachher: **neu rot 0**. Hauptlauf je 166 failed / 5468 passed / 13 errors, Listen identisch. Umgebung ohne MinIO, Browser und API-Schlüssel |
| **V6** Lücken | §5 |

## 3. Was der Entwurf dabei gelernt hat

Diese Fehler zeigten sich erst im Dauerlauf unter Last. Jeder hätte im Alltag selten und unerklärlich zugeschlagen:

| Fund | Folge für Phase 6 |
|---|---|
| Stirbt der Vermittler genau beim Verbinden, wartete ein `send` für immer | nichts im Bus blockiert mehr beim Senden |
| Jeder 64. Node-Schlüssel beginnt mit `-`; `tb com relay allow` hielt ihn für eine Option | behoben, eigener Test |
| Eine Einladung wurde ausgegeben, bevor der Node am Relay erreichbar war | `invite` wartet darauf |
| Eine verlorene Statusfrage wurde erst nach vollen 1,7× wiederholt | nach 1 s erneut |
| Das Ergebnis kam vor der Meldung „Platz frei“ an, die nächste Aufgabe ging an den falschen Prozess | Reihenfolge gedreht |
| `close()` brauchte 5 s | unter 2 s, geprüft |

## 4. V3: eingebauter Fehler → roter Test

| Fehler | rot |
|---|---|
| Vermittler liefert nicht an sich selbst (F1) | `hub`: `test_everybody_hears_everybody_also_the_hub` |
| Prozess verbindet nach Vermittler-Tod nicht neu (F2) | `hub`: `test_hub_killed_twice` |
| Wiederholtes nach Wechsel wird doppelt zugestellt | `hub`: `test_repeated_message_arrives_once` |
| missed wird nie gesetzt | `channels`: `test_slow_receiver_gets_missed_and_nobody_waits` |
| Senden wartet auf langsamen Empfänger | `channels`: `test_slow_receiver_gets_missed_and_nobody_waits` |
| Vermittler lauscht immer auf allen Adressen | `hub`: `test_only_loopback_is_open_by_default` |
| Monitor bleibt offen, Schliessen hängt | `hub`: `test_clean_end_and_new_start` |
| `hidden` wirkt nicht | `channels`: `test_hidden_channel_is_in_no_list_but_works` |
| Hörer-Ebene wird ignoriert | `channels`: `test_listener_level_prozess` |
| Prüfsumme des Stroms wird nicht geprüft | `streams`: `test_wrong_checksum_is_an_error_on_both_sides` |
| Kein Fenster: Sender wartet nicht | `streams`: `test_one_gib_fast_and_small_memory` |
| Fortsetzen ignoriert offset | `streams`: `test_receiver_killed_then_continue` |
| Zuteilung immer an denselben | `tasks`: `test_exactly_one_runs_and_work_is_spread` |
| Doppelt zugestellte Aufgabe läuft doppelt | `tasks`: `test_same_task_delivered_twice_runs_once` |
| ProcessLost fehlt | `tasks`: `test_process_dies` |
| retry ohne Kennzeichen | `tasks`: `test_retry_only_if_marked` |
| retry ohne Grenze | `tasks`: `test_retry_only_once` |
| Status schon nach 1,0-facher Zeit | `tasks`: `test_status_after_17_times_the_expected_time` |
| Zeittabelle wird nicht benutzt | `tasks`: `test_measured_time_replaces_the_start_value` |
| limit_s wirkt nicht | `tasks`: `test_limit` |
| Abbrechen erreicht die async-Funktion nicht | `tasks`: `test_cancel_async_really_stops` |
| task.cancelled wird nie wahr | `tasks`: `test_cancel_plain_function` |
| parallel wird ignoriert | `tasks`: `test_parallel` |
| Rechnender Prozess gilt nach dead_s als tot | `tasks`: `test_busy_process_is_not_dead` |
| Jeder Schlüssel darf herein | `security`: `test_own_key_gets_in_everybody_else_not` |
| Fremder Node wird als lokal behandelt | `security`: `test_block` (+10) |
| Recht `run` wird nicht geprüft | `security`: `test_run` |
| Recht `stream` wird nicht geprüft | `security`: `test_stream` |
| Recht `channel` wird beim Empfang nicht geprüft | `security`: `test_channel` |
| Sender-Angabe eines Nodes wird geglaubt | `security`: `test_sender_cannot_be_forged` |
| Funktions-Ebene gilt für Fremde nicht | `security`: `test_right_does_not_widen_the_reach_of_a_function` |
| Einladung mehrfach nutzbar | `security`: `test_works_only_once` |
| Einladung läuft nie ab | `security`: `test_expired` |
| Rechte gelten beidseitig | `security`: `test_invite_and_join_write_the_manifest` |
| Sperren schließt den Link nicht | `security`: `test_block` |
| Kaputter Schlüssel wird still ersetzt | `security`: `test_broken_or_open_key_file_is_loud` |
| Schlüsseldatei für alle lesbar | `security`: `test_key_file` |
| Pfade im Fehlertext an Fremde | `security`: `test_error_text_hides_local_paths` |
| Audit enthält das Geheimnis | `security`: `test_audit` |
| Lokaler Bus ohne Verschlüsselung | `security`: `test_nothing_readable_on_the_wire` (+1) |
| Relay-Weg zählt als `netzwerk` | `link`: `test_level_netzwerk` |
| Relay prüft den Schlüsselbeweis nicht | `link`: `test_forged_node_key_is_refused` |
| Relay lässt jeden herein | `link`: `test_relay_only_for_known_nodes` |
| Direkter Weg wird nie versucht | `link`: `test_normal_nat_ends_up_direct` |
| NodeLost kommt nie | `link`: `test_node_dies` |
| com.task fragt nicht nach | `link`: `test_look_again_after_node_lost` |
| Kein Neuverbinden nach Verlust | `link`: `test_look_again_after_node_lost` |
| Import löst neue Runde aus (Echo) | `share`: `test_no_echo` |
| Kein Abgleich nach Wiederverbinden | `share`: `test_changes_while_the_other_was_away` |
| Marke gilt je Gerät statt je Namensraum | `share`: `test_second_namespace_with_same_node_is_complete` |
| Entferntes Manifest darf Nodes zulassen | `settings`: `test_remote_manifest_cannot_let_anybody_in` |
| Knoten schreiben löscht Manifest-Rest | `settings`: `test_writing_nodes_keeps_the_rest_of_the_file` |
| Import lädt sofort zmq | `isolation`: `test_import_is_lazy` |
| tb com: Fehler als Traceback | `cli`: `test_errors_are_one_line_and_exit_1` |

## 5. V6: was diese Tests **nicht** zeigen

| Lücke | Wo es geprüft wird |
|---|---|
| Windows und macOS: alles lief unter Linux | Phase 7/9 bei dir |
| echte Router, zwei echte Rechner. `NatTest` baut Router nach und braucht Linux mit root, sonst wird er sichtbar übersprungen | Phase 9 |
| Zielwert 1/5 ms Umlauf: hier gilt das Doppelte, weil andere Tests danebenlaufen | Phase 7, allein gemessen |
| blinde Nodes (E7): tb_com gibt den Paket-Schlüssel nie von selbst heraus, außer in `share`. Ein Test dafür wäre ein Test von tb_data | tb_data `test_package.py` |
| Terminal-Seite „Nodes“ (§12) liegt in `tb_core/localCLI` | Phase 6, eigener Test dort |
| Umstellung §13 | Phase 8 |

**Bindung an das Innenleben:** Vier Dateien benutzen das Nachrichtenformat zwischen Prozess und Vermittler direkt (`HELLO`, `knock`). Anders lässt sich nicht prüfen, was ein fremdes Programm am Port darf. `test_security.py` und `test_link.py` lesen dazu `tb_com.json` und `tb_com_relay.json`.

## 6. Befehle

```bash
tb --test com
```

Ab der Freigabe sind die Tests eingefroren. Ein Test wird danach nur geändert, wenn er selbst nachweislich falsch ist, und dann mit deinem Ja.

## 7. Fund außerhalb des Auftrags (nicht behoben)

`tb --test data` hat hier 23 rote Tests, vorher wie nachher. Alle betreffen das Übernehmen alter Daten. Commit `58667b8` (bench, auth, cli) hat die Vorlagen unter `tb_data/tests/fixtures/legacy/` verändert, `offline.db` und `evil/blobs.db` sind seither 0 Byte groß. Den alten Stand (`28cace6`) zurückzuholen behebt nur 2 der 23 Fehler; die Vorlagen müssen also wohl neu und zusammenhängend erzeugt werden. Ob das auch bei dir rot ist, zeigt `tb --test data`.
