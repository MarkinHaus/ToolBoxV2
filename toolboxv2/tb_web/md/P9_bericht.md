# tb_web — Phase 9 (Validieren): Bericht

Stand 2026-12-28 · geprüft gegen [`specs.md`](specs.md), neu dort: §22 · vorher: [`P8_bericht.md`](P8_bericht.md)

**Ergebnis:** tb_web ist fertig, alle neun Phasen sind durch. In der ganzen Suite ist kein Test neu rot. Ein paar Punkte brauchen deine Entscheidung (Abschnitt 5).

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

## 3. Specs und Abnahme

| Fund | Jetzt |
|---|---|
| **Eigene App hinter nginx:** Dateien der Hauptseite verdeckten ihre Adressen, `/` zeigte die falsche Seite | bei einer eigenen App geht jede Adresse an sie |
| Minu zeigte Fremden bei einem Fehler Traceback und Pfade | nur noch diesem Rechner und Admins |
| `minu.public` und `ws_public` wirkten nur auf localhost | wirken überall. Ohne Angabe gilt die FastTB-Regel: localhost oder Anmeldung |
| Hot-Reload blieb auf dem Server an, wenn nur das Manifest `production` sagte | aus |
| Ein abgebrochener Dienst startete nach `keep_days` wieder | bleibt aus |
| Formularwerte kamen trotz `n: int` als Text an | werden umgewandelt |
| Einrichtungsassistent nutzte in `tb_core` den alten Speicher (`BlobFile`), Fehler aus Phase 8 | speichert in tb_data. Ein angefangener Entwurf von früher geht verloren |
| Von 39 eingebauten Fehlern bemerkten die Tests 21 nicht | neue Tests, siehe Abschnitt 4 |
| Doku nannte falsche Adressen, alte Dienste und keinen Weg zu HTTPS | berichtigt |
| 13 Funktionen ohne Aufrufer, tote Teile der Live-Seite | gelöscht |

**Leistung:** Hält der Aufrufer die Verbindung offen, ist ein Worker etwa so schnell wie waitress; so arbeitet nginx. Mit einer neuen Verbindung je Anfrage ist er langsamer: 758–1143 gegen 1393–1648 Anfragen/s. Die Zusage in §16 gilt also nur für den ersten Fall, das steht jetzt in §22.

Damit der langsame Fall nicht vorkommt, hält nginx jetzt bis zu 256 statt 64 Verbindungen je Prozess offen. Gemessen mit 200 gleichzeitigen Aufrufern: 200 Verbindungen für 6 000 Anfragen, vorher 246 bis 455.

## 4. Geprüft

| Prüfung | Ergebnis |
|---|---|
| Ganze Suite gegen den Stand vor tb_web | neu rot: 0. Rund 6 200 grün; rot bleibt, was vorher schon rot war (257 in isaa, etwa 30 sonst). `tb_com/test_link` war unter Last einmal rot, allein dreimal grün; tb_com ist unverändert |
| Agentenläufe mit echten Prozessen | 7 grün |
| `tb workers` mit echten Prozessen | 14 grün |
| Wheel in einer eigenen Umgebung, Python 3.11 | App antwortet, Hintergrundaufgabe läuft |
| Gegenprobe zu Abschnitt 1 und 2: neue Tests auf dem alten Stand | alle rot, wie es sein soll |
| Gegenprobe zu Abschnitt 3: 28 Fehler einzeln eingebaut | alle 28 bemerkt |

**Geänderte Tests:** `test_workers` prüft beim Update zusätzlich localUI und den einzelnen Worker. `test_start` startet den Desktop-Worker auch als Skript. In `test_live_ui_owner` und `test_agent_runs` heißt der WS-Pfad neu. `test_websocket` benutzt Port 8000. In `test_runs` darf der alte Worker mit `RunLost` oder durch Abbruch enden: Beides ist richtig, der Test kannte nur eines und war deshalb wackelig. In `test_robust` wartet die Prüfung auf Reste kurz, weil ein Dienst gerade starten kann.

## 5. Offen

| Was | Warum nicht behoben |
|---|---|
| **isaa-Chats haben keinen Besitzer.** Wer sich an einer isaa UI im Netz anmelden darf, sieht alle Chats | war schon so; braucht eine Entscheidung, ob isaa UI für mehrere Nutzer gedacht ist |
| ContainerManager hat den bekannten Vorgabe-Schlüssel `admin-change-me`, LLM-Gateway einen ähnlichen | eigener Bereich, viele Tests hängen daran |
| Es gibt keinen Weg, API-Schlüssel anzulegen; geprüft werden sie | nicht verlangt |
| Manifest-Felder ohne Wirkung: `static_enabled`, `ssl_enabled`, `listen_ssl_port`, `live_dashboard_key`, `ws_require_auth`, `ws_allow_anonymous` | Löschen ändert das Manifest für alle |
| `cookie_secure` steht auf `false`; für HTTPS selbst einschalten | sonst geht die Anmeldung ohne HTTPS nicht |
| Kein Test, dass eine abgegebene Antwort beim Weiterschreiben im Chat nicht doppelt läuft | von Hand am Code geprüft |
| Agentenlauf abgeben und zurückholen hat noch keinen Knopf | nur die Adressen waren verlangt |
| Zurückholen geht nur in dem Prozess, bei dem der Chat verbunden ist | isaa UI läuft als ein Prozess |
| `flows/isaa/atomic_icli.json` nennt alte Pfade | erzeugte Datei |

**Nicht geprüft:** Windows, macOS, Docker, gebaute Desktop-App, Rust-Übersetzung, echte Anmeldung bei Discord und Google.
