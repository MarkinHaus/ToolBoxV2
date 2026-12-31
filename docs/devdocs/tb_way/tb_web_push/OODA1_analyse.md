# OODA 1 – Analyse: `web.push … MessageTooLarge`

Stand: `38c0538`. Nur Analyse, kein Code geändert. **Beantwortet: F1 c, F2 c, F3 a. Es gilt [`specs.md`](specs.md).**

**Kern:** Die OBS-Live-Ansicht schickt am Ende jedes Agentenlaufs den **ganzen Lauf mit allen Prompts** an alle Prozesse. Ab 1 MiB lehnt tb_com ab. Die Meldung stört nur im Log: Der Agentenlauf und die gespeicherten Daten sind nicht betroffen. Dahinter liegt aber ein größerer Fehler: Die Live-Ansicht bekommt **überhaupt keine** Live-Nachrichten, auch keine kleinen.

## 1. Weg der Nachricht

```
Agent end_run ─► LiveObsHub.hub_end ─► ws_broadcast ─► Hub.push ─┬─► eigene Browser      (keine Grenze)
                 run.to_dict() ganz                              └─► tb_com „web.push“   (max 1 MiB ✗)
```

„calling blitz“ gehört nicht zum Fehler. Es ist die Anzeige des Narrators, der im selben Prozess läuft.

## 2. Messung

Zwei echte Prozesse, ein `TB_HOME`, echter WebSocket, `ObservabilityLayer` ohne Modell. Skript: [`messung.py`](messung.py).

| Versuch | Ergebnis |
|---|---|
| Lauf mit 40 Schritten | Datei auf Platte 178 KB, Nachricht `run_end` **3,4 MB**, auf dem Kanal 4,1 MB → genau deine Fehlermeldung |
| `run_end` ohne Prompts | **16 KB** (rund 200-mal kleiner) |
| einzelner Schritt 1 / 10 / 20 / 40 | 8 / 45 / 84 / 161 KB, wächst mit dem Verlauf |
| Browser auf `/ws/live_obs`, kleiner Lauf im **selben** Prozess | **0** Nachrichten, Kanalliste leer |
| derselbe Versuch, Verbindung von Hand in den Kanal gesetzt | alle 5 von 5 |
| Agent im fremden Prozess **ohne** eigenen Webserver, Verbindung im Kanal (eigener Durchlauf, nicht im Skript) | **0** |
| derselbe Versuch, Brücke von Hand eingesetzt | klein 5 von 5; groß: alle 40 Schritte, `run_end` fehlt |
| `send_stream` mit 8,6 MB | 35–45 ms |

## 3. Befunde

| # | Befund | Beleg | Folge |
|---|---|---|---|
| B1 | `run_end` trägt den ganzen Lauf. `get_run` setzt dabei in jeden Schritt den vollen Prompt ein, die Größe wächst **quadratisch** | gemessen; `live_obs_server.py:123-148` | die Fehlermeldung |
| B2 | Auch `step` trägt den vollen Prompt | gemessen; `live_obs_server.py:92-93` | bei sehr langem Verlauf derselbe Fehler, vorher unnötige Last |
| B3 | **Niemand tritt dem Kanal `/ws/live_obs` bei.** Weder `LiveHandler` noch tb_web rufen `ws_join_channel` auf | gemessen | Ansicht zeigt nur den Stand beim Öffnen. B1 verschickt Megabytes an niemanden |
| B4 | Ein Prozess ohne Webserver sendet nichts. `App` hat noch `ws_send`/`ws_broadcast` der alten Rust-Brücke; `_ws_bridge_target` fragt nur `hasattr` und setzt deshalb die neue nie ein | gemessen; `fasttb.py:575`, `toolbox.py:2696-2731` | Läufe aus so einem Prozess kommen nie live an. In `OFFEN.md` §4 steht der Code nur als „unbenutzt“, er schadet aber |
| B5 | `Hub.push` hat für große Nachrichten keinen Weg | gemessen; `ws.py:234-243` | trifft jeden, der über 1 MiB an fremde Verbindungen sendet, z. B. aus dem bg-Worker |
| B6 | Die Meldung nennt weder Kanal noch Art | gelesen | Quelle nur durch Suchen zu finden |
| B7 | Nach B3 und B4 kämen Schritte **doppelt**: vom Agentenprozess und vom Disk-Scanner des Webservers. Der Browser prüft `step_id` nicht | gelesen, nicht gemessen | muss zusammen mit B3 behoben werden |

**Sicherheit der Zuordnung:** Dein Log nennt den Absender nicht. Alle anderen Nutzer von `ws_broadcast` (Chat, Minu, ModManager, Hot-Reload) senden kleine Einzelmeldungen; Größe und Zeitpunkt passen zu `run_end`.

## 4. Vorschlag

| # | Änderung | Behebt |
|---|---|---|
| V1 | `run_end` schickt nur die Zusammenfassung. Ist der Lauf im Browser offen, holt dieser ihn mit dem vorhandenen `get_run` | B1 |
| V2 | `step` ohne Prompt; der Browser lädt ihn erst beim Aufklappen | B2 |
| V3 | `LiveHandler` tritt beim Verbinden dem Kanal bei; Browser verwirft bekannte `step_id` | B3, B7 |
| V4 | Alte Rust-Methoden in `toolbox.py` löschen, dann greift die neue Brücke | B4 |
| V5 | Fehlermeldung nennt Kanal und Art | B6 |
| V6 | Weg für große Nachrichten, siehe F2 | B5 |

**Nicht empfohlen:** `com.max_message` erhöhen. Der Fehler käme bei längeren Läufen wieder, und jeder Prozess bekäme Megabytes, die niemand anzeigt.

## 5. Fragen an dich

| # | Frage | Optionen | Empfehlung |
|---|---|---|---|
| F1 | Umfang | **a** nur V1, V2, V5 (Meldung weg, Live-Ansicht bleibt tot) · **b** alles außer V6 · **c** alles | **c** |
| F2 | Große Nachrichten in tb_web (V6) | **a** weiter ablehnen · **b** in Stücken über denselben Kanal, Reihenfolge bleibt · **c** `send_stream` je Prozess, kleine könnten große überholen | **b** |
| F3 | Prompts in der Live-Ansicht | **a** erst beim Aufklappen laden · **b** gar nicht mehr live, nur bei fertigen Läufen | **a** |

## 6. Danach

| Schritt | Inhalt |
|---|---|
| 2 Specs | Antworten als Entscheidungen, Größen je Nachricht festlegen |
| 3 Tests | Browser bekommt Schritte (eigener und fremder Prozess, genau einmal); 200 Schritte ohne Fehler im Log; 8,6 MB kommen an. Je eine Gegenprobe |
| 4 Bauen | V1–V6 |
| 5 Betrieb | echter Lauf mit icli und OBS im Browser |

## 7. Nicht geprüft

Dein laufendes System, ein echter Modell-Lauf, Windows. `tbjs/dist` war hier nicht gebaut; für die Messung lag dort eine leere CSS-Datei, inzwischen wieder entfernt. B4 gilt für Prozesse ohne eigenen Webserver, deiner hat einen: Sonst käme diese Meldung nicht.
