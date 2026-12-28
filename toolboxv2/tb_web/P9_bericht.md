# tb_web — Phase 9 (Validieren): Bericht

Stand 2026-12-28 · geprüft gegen [`specs.md`](specs.md), neu dort: §22 · vorher: [`P8_bericht.md`](P8_bericht.md)

**Ergebnis:** @@ERGEBNIS@@

Drei Prüfer mit frischem Kontext haben den Stand nach Phase 8 unabhängig geprüft: Sicherheit, Umstellung, Specs mit Abnahme. Jeder behobene Fehler hat einen Test, der ohne die Behebung rot ist, außer wo es dabeisteht.

## 1. Sicherheit

| Fund | Jetzt |
|---|---|
| Live-Ansicht der Agentenläufe und isaa-Chats waren im Netz ohne Anmeldung offen, weil ihr WS-Pfad mit `open` begann | Anmeldung nötig, Pfade heißen `/ws/live_obs` und `/ws/chat`. Ein Test verbietet solche Pfade für alle Module |
| `tb isaa ui` schaltete die Prüfung mit `auth = False` ganz ab (E23) | Zeile entfernt (ohne eigenen Test) |
| `/tray/command` startete Programme für jeden angemeldeten Nutzer im Netz | nur noch von diesem Rechner |
| `compose.yaml` lief mit dem öffentlich bekannten Geheimnis `change-me-in-production` | startet erst, wenn `.env` eines setzt (ohne eigenen Test) |
| Live-Seite: „+“ stoppte Worker, Namen fremder Knoten kamen ungefiltert ins HTML | zählt web und bg richtig, alles maskiert (im Browser geprüft, kein Dauertest) |
| Kursseite für Teilnehmer lud ihr Skript nicht | lädt |
| Minu sammelte unbegrenzt Sitzungen; Port eines Cluster-Knotens ging ungeprüft in die nginx-Datei; `validate_session` ohne Token zeigte einen internen Fehlertext | begrenzt, geprüft, saubere Antwort |

## 2. Umstellung

| Fund | Jetzt |
|---|---|
| Desktop-Worker startete als gepacktes Programm nicht; `launch_ui` übersprang die installierte Desktop-App still | beides geht; ein Fehler wird genannt |
| **Agentenläufe:** Zwei Läufe einer Sitzung vermischten sich, Abbrechen des einen traf den anderen | laufen nacheinander, jeder mit eigenem Stand |
| Abgebrochene Modellverbindung galt als „fertig“ | `fehler` mit Grund |
| Doppelklick auf „zurückholen“ legte alle Chats des Agenten lahm | einer gewinnt, die anderen bekommen 409 |
| Antwort war beim Abgeben schon fertig, der Worker rechnete trotzdem noch einmal | 409 |
| `tb workers update` verlor hinter nginx Anfragen | echt gemessen, 2 Worker: vorher 96 von 538 Anfragen 502, jetzt 0 von 536; mit nur einem Worker 0 von 538 |
| Ohne nginx tat das Update nichts, meldete aber Erfolg | localUI wird erneuert |
| Alte nginx-Datei schickte `/ws` ins Leere, ohne Hinweis | `tb workers` meldet es als Fehler, die Doku nennt den Befehl |
| Verbindungsaufbau von `interface_registry` und Konto-Abgleich waren nicht gegen Gleichzeitigkeit geschützt | geschützt |

@@SPECS@@

## 4. Geprüft

| Prüfung | Ergebnis |
|---|---|
| Ganze Suite gegen den Stand vor tb_web | @@ZAHL@@ |
| Agentenläufe mit echten Prozessen | 7 grün |
| `tb workers` mit echten Prozessen | 9 grün |
| Gegenprobe der neuen Tests auf dem Stand vor den Behebungen | alle rot, wie es sein soll |

**Geänderte Tests:** `test_workers` prüft beim Update zusätzlich localUI und den einzelnen Worker. `test_start` startet den Desktop-Worker auch als Skript. In `test_live_ui_owner` und `test_agent_runs` heißt der WS-Pfad neu. `test_websocket` benutzt Port 8000.

## 5. Offen

| Was | Warum nicht behoben |
|---|---|
| **isaa-Chats haben keinen Besitzer.** Wer sich an einer isaa UI im Netz anmelden darf, sieht alle Chats | war schon so; braucht eine Entscheidung, ob isaa UI für mehrere Nutzer gedacht ist |
| ContainerManager hat den bekannten Vorgabe-Schlüssel `admin-change-me`, LLM-Gateway einen ähnlichen | eigener Bereich, viele Tests hängen daran |
| Agentenlauf abgeben und zurückholen hat noch keinen Knopf | nur die Adressen waren verlangt |
| Zurückholen geht nur in dem Prozess, bei dem der Chat verbunden ist | isaa UI läuft als ein Prozess |
| `flows/isaa/atomic_icli.json` nennt alte Pfade | erzeugte Datei |

**Nicht geprüft:** Windows, macOS, Docker, gebaute Desktop-App, Rust-Übersetzung, echte Anmeldung bei Discord und Google.
