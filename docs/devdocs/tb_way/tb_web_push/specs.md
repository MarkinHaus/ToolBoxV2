# Specs: große WS-Nachrichten und OBS-Live-Ansicht

Schritt 2. **Entwurf, wartet auf Freigabe.** Grundlage: [`OODA1_analyse.md`](OODA1_analyse.md). Nach der Freigabe gilt diese Datei; `tb_web/md/specs.md` §4 bekommt beim Bauen einen Verweis hierher.

## 1. Entscheidungen

| # | Entscheidung | Von |
|---|---|---|
| E1 | Alles wird behoben: Meldung, Live-Ansicht, Rust-Reste, große Nachrichten | F1 c |
| E2 | Große Nachrichten gehen per `send_stream` zu jedem Prozess | F2 c |
| E3 | Prompts lädt der Browser erst beim Aufklappen | F3 a |
| E4 | Der Strom wird beim Empfänger **geparkt**, eine kleine Nachricht auf `web.push` gibt ihn frei. So bleibt die Reihenfolge | Vorschlag, gemessen (§2) |
| E5 | Obergrenze 32 MiB je Nachricht, wie `MAX_WAITING` je Verbindung | Vorschlag |
| E6 | `tb_com` und `com.max_message` bleiben unverändert | Vorschlag |

## 2. Große Nachrichten (`tb_web/ws.py`)

```
klein   ─► web.push {…}
> 1 MiB ─► send_stream „web.push.big“ (id + Inhalt) an jeden Prozess ─► geparkt
        ─► web.push {id, big: true}                                  ─► in der Reihe zugestellt
```

Messung, langsamer Empfänger, 10 kleine Nachrichten vor einer mit 8,6 MB:

| Weg | Ankunft |
|---|---|
| `send_stream` allein | 0, 1, **groß**, 2 … 9 ✗ |
| geparkt und angekündigt | 0 … 9, **groß**, 10 ✓; zwei Empfänger zusammen 90 ms |

| Punkt | Regel |
|---|---|
| Schwelle | `com.max_message`, gemessen an der fertigen Nachricht |
| Empfänger | alle lokalen Prozesse aus `com.status()` außer dem eigenen. Wer den Strom nicht anbietet, wird still übersprungen |
| Reichweite | nur `lokal`, wie `web.push` |
| Ein Empfänger bricht ab | Fehler im Log mit Prozess, die übrigen bekommen die Nachricht |
| Ankündigung ohne Inhalt | Fehler im Log, nichts geht an den Browser |
| Inhalt ohne Ankündigung | nach 60 s verworfen |
| Über 32 MiB | nicht an andere Prozesse; Fehler im Log |
| Eigene Verbindungen | wie bisher direkt, ohne Umweg |
| `ws_send` an eigene Verbindung | geht nie über tb_com, wie bisher |
| Rückgabe | `True`, wenn mindestens ein Prozess erreicht wurde, wie bisher |
| Fehlertext | nennt `op`, Kanal oder Verbindung, `type` der Nachricht und Größe. **Nie** den Inhalt |

## 3. Nachrichten der Live-Ansicht (`live_obs_server.py`)

| Nachricht | Inhalt neu | Ziel |
|---|---|---|
| `run_start` | wie heute | < 64 KB |
| `step` | ohne `llm.input_messages`, dafür `llm.prompt_count` | hängt nicht mehr vom Verlauf ab |
| `run_end` | `summary()` ohne Schritte | hängt nicht mehr von der Zahl der Schritte ab, außer der Liste geänderter Dateien |
| `snapshot`, `run_detail` | Schritte ohne Prompts | – |
| `get_prompt` → `prompt` (neu) | `agent_name`, `run_id`, `step_id`, `t_start` → `input_messages` dieses Schritts | nur an den Fragenden |

Gilt für beide Quellen: Agent im Prozess und Disk-Scanner. Datei-Inhalte in `vfs_deltas` bleiben im `step`, Undo und Diff brauchen sie. Große Dateien gehen über §2.

## 4. Browser

| Punkt | Regel |
|---|---|
| Kanal | `LiveHandler.on_connect` tritt `/ws/live_obs` bei. Danach holt die Seite wie heute den `snapshot` |
| Doppelte Schritte | gleicher Lauf, gleiche `step_id` und `t_start` → verworfen |
| Zweites `run_start` | füllt nur leere Felder, löscht nie Schritte |
| `step` nach `run_end` | belebt den Lauf nicht wieder |
| `run_end`, Lauf ist offen | Seite holt ihn mit `get_run` |
| Prompt | Platzhalter mit Anzahl; beim ersten Aufklappen `get_prompt`, danach gemerkt |
| Texte | neue Texte in Deutsch und Englisch (Regel 15) |

## 5. Brücke

| Punkt | Regel |
|---|---|
| Löschen | `_set_rust_ws_bridge`, `ws_send`, `ws_broadcast` in `utils/toolbox.py`, `_rust_ws_bridge` in `types.py` |
| Folge | `_ws_bridge_target` setzt die Brücke von tb_web ein; Prozesse ohne Webserver erreichen die Browser |
| Mods mit `hasattr(app, "ws_…")` | alle Stellen beim Bauen prüfen: Ohne tb_web fehlt die Methode jetzt wirklich |

## 6. Tests (Schritt 3)

Echte Prozesse, echter WebSocket, Browserregeln in echtem Chromium.

| # | Prüfung | Gegenprobe |
|---|---|---|
| T1 | 8,6 MB per `ws_broadcast` und `ws_send` kommen beim fremden Prozess unverändert und genau einmal an | Strom aus → rot |
| T2 | klein, groß, klein bei langsamem Empfänger in Reihenfolge | ohne Parken → rot |
| T3 | Ein Empfänger stirbt mitten im Strom, der andere bekommt alles | – |
| T4 | Über 32 MiB: Fehler mit Kanal und Größe, ohne Inhalt | – |
| T5 | Browser sieht Lauf aus eigenem und aus fremdem Prozess **ohne** Webserver, jeden Schritt genau einmal, auch mit Disk-Scanner | Beitritt oder Entdoppeln aus → rot |
| T6 | 200 Schritte: kein `step` und kein `run_end` über 64 KB (ohne Dateiänderungen), kein Fehler im Log | Prompt wieder hinein → rot |
| T7 | Aufklappen zeigt den richtigen Prompt, bei laufendem und fertigem Lauf | – |
| T8 | vorhandene Tests von `tb_web`, `tb_com` und isaa: neu rot 0 | – |

Neue Tests liegen außerhalb des eingefrorenen Ordners `tb_web/tests`.

## 7. Nicht enthalten

Rechte (wer angemeldet ist, sieht wie heute alle Läufe, `OFFEN.md` §2), `obs_viewer.py`, Verteilung an andere Rechner.
