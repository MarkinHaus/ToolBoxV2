# tb_com — Phase 6 (Implementierung): Bericht

Stand 2026-12-28 · Branch `claude/sleepy-feynman-h61qha` · gebaut nach [`specs.md`](specs.md) · Bedienung: [`README.MD`](../README.MD)

**Ergebnis:** tb_com ist gebaut. Alle 140 eingefrorenen Tests sind grün, keine dieser Testdateien wurde geändert. Das bestehende System benutzt tb_com noch **nicht**; das ist Phase 8.

## 1. Gebaut

| Datei | Aufgabe |
|---|---|
| `client.py` | `open()`, Kanäle, Verbindung zum Vermittler, Wiederverbinden |
| `hub.py` | Vermittler: ein Thread je `TB_HOME`, leitet weiter, liest nie den Inhalt |
| `tasks.py` | Funktionen anmelden, zuteilen, Status, Abbrechen |
| `streams.py`, `share.py` | große Daten · tb_data-Namensräume abgleichen |
| `link.py`, `relay.py`, `nodes.py` | Wege zu anderen Rechnern · eigenes Relay · Schlüssel und Einladungen |
| `settings.py`, `cli.py`, `errors.py` | Manifest-Block `com:` · `tb com` · Fehlertypen |

Zusammen 3 088 Zeilen in 12 Dateien, ohne Tests. Außerhalb des Pakets: `schema.py` (Block `com:`), `pyproject.toml` (Workspace-Mitglied), `cliAdapter/tools/com.py` (Befehl `tb com` und Seite „Nodes“), eine Hilfezeile in `__main__.py`, Beispiel-Manifest und Doku.

Die alten Notizen in `README.MD` sind durch die Anleitung ersetzt. Sie stehen in der Git-Historie (`86eeafe`).

## 2. Prüfungen

| | Ergebnis |
|---|---|
| **V1/V2** `tb --test com` | 143 grün (140 + 3 neue), fünfmal hintereinander, je rund 60 s |
| **V3** Gegenprobe | 54 von 54 eingebauten Fehlern machen den zuständigen Test rot |
| **V5** `tb --test` vorher/nachher | **neu rot 0**. Hauptlauf 166 failed (dieselben wie vorher), 5470 passed (+2). `data` weiter 23 rot, siehe P5 §7 |
| **Wheel** | gebaut, in frischer Umgebung (Python 3.13) aus fremdem Ordner gestartet: `tb com status`, Exit-Codes und eine Aufgabe laufen. Tests sind nicht im Wheel |
| **Umlaufzeit** allein gemessen, 3 × 5 000 | Mitte 0,69 ms, 99 % unter 0,97 ms (Ziel 1 / 5 ms) |

Der erste Gesamtlauf zeigte 26 neue rote Tests. Ursache war die Testumgebung: Sie zeigte auf einen gelöschten Ordner. Nach der Korrektur wurde der ganze Lauf wiederholt, daraus stammen die Zahlen oben.

### Anpassung an den Master `d37cb14`

Die Zahlen oben gelten für den alten Stand `9dc0b50`. Danach kam der Master mit neuer CLI und `cliAdapter`. Die Seite „Nodes“ ist deshalb neu gebaut, als Werkzeug des Adapters; In tb_com selbst kam nur die Korrektur am Ende dieses Abschnitts dazu.

| Prüfung | Master | Master mit Patches |
|---|---|---|
| Hauptlauf | 172 failed, 5669 passed, 24 errors | 173 failed, 5673 passed, 24 errors |
| `data` | 213 passed | 213 passed |
| `com` | 140 failed (nur Tests, kein Code) | 144 passed, zweimal hintereinander |

Der eine neue rote Test war `test_a_similar_name_never_starts_unasked`: Er tippt „hallo“ und erwartet `hello_home` als ähnlichsten Treffer. Seit es `com allow` gibt, liegt das näher. Der Test tippt jetzt „hallo_home“ und ist grün (3 ×, einzeln). Das Verhalten der CLI ist unverändert.

**Fehler gefunden und behoben:** Der Gesamtlauf unter doppelter Last machte `test_close_channel` einmal rot. Schloss jemand einen Kanal direkt nach einer Nachricht, ging sie verloren, obwohl `send()` sie als zugestellt gezählt hatte. `closechannel` meldet sich jetzt erst beim Vermittler ab und entfernt dann den Callback. Neuer Test `CloseTest`: ohne die Korrektur 3 von 3 rot, mit ihr 3 von 3 grün.

**Nach dieser Korrektur** liefen `com`, `localui` und `manifest` erneut, der übrige Hauptlauf nicht. Zwei Läufe von `com` gleichzeitig auf 4 Kernen reißen Zeitvorgaben (Umlauf, MiB/s, bestätigte Menge). `test_list_of_tools_with_their_level` war im Sammellauf einmal rot und einzeln 4 von 4 grün: Er liest manchmal ein halb gezeichnetes Bild.

## 3. Beim Bauen gefunden

| Fund | Lösung | Test |
|---|---|---|
| Die Schlüsselprüfung von pyzmq braucht asyncio, unter Windows zusätzlich `tornado` | eigener kleiner Thread (`Door` in `hub.py`) | `test_works_without_zmq_asyncio` |
| Kaputtes oder leeres Manifest im Betrieb hätte den Vermittler gestört | Fehler ins Log, die **letzten gültigen Rechte gelten weiter**, bis die Datei wieder stimmt | `test_broken_manifest_does_not_stop_the_bus` |
| Belegter `com.port` gab eine unverständliche Meldung | Meldung nennt die Einstellung | `test_taken_port_names_the_setting` |
| `tb com relay allow` neben laufendem Relay konnte einen Eintrag verlieren | Datei-Sperre | kein eigener Test |
| Windows verweigert das Ersetzen einer Datei, die gerade gelesen wird; `Strg+C` am Relay kam nicht an | kurz wiederholen · Wartezeit begrenzt | **ungeprüft**, hier gibt es kein Windows |

**Folge der zweiten Zeile:** Wer einen Node im Manifest sperrt und dabei einen Tippfehler macht, hat ihn noch nicht gesperrt. `tb com block` prüft das sofort.

Neue Tests: `tests/test_p6.py` (4) und `tb_core/cliAdapter/tests/test_com_tool.py` (5, davon einer mit zwei echten Terminals: einladen und beitreten). In `conftest.py` stehen die langsamen davon in `SLOW`.

## 4. Offen

| Punkt | Phase |
|---|---|
| Windows und macOS | 7/9 |
| zwei echte Rechner, echte Router (hier nur nachgebaut) | 9 |
| altes System umstellen, alten Bus löschen (specs §13) | 8 |

## 5. Ausprobieren

```bash
tb com status
```

```bash
tb com
```
