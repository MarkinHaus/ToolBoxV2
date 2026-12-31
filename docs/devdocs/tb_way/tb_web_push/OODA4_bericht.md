# OODA 4 – Bericht Bauen

**Gebaut nach [`specs.md`](specs.md), alle Tests grün, neu rot: 0.** Die Fehlermeldung aus dem Log tritt im nachgestellten Fall nicht mehr auf. Schritt 5 (echter Betrieb) steht aus.

## 1. Vorher und nachher ([`messung.py`](messung.py), Lauf mit 40 Schritten)

| | vorher | nachher |
|---|---|---|
| `run_end` | 3,4 MB, abgewiesen | **0,6 KB** |
| Schritt 40 | 161 KB | **0,5 KB** |
| Browser, Agent im selben Prozess | 0 Nachrichten | alle |
| Browser, Agent im fremden Prozess ohne Webserver | 0 Nachrichten | alle |
| `MessageTooLarge` im Log | 1 je langem Lauf | 0 |

## 2. Geändert

| Wo | Was |
|---|---|
| `tb_web/ws.py` | über 1 MiB: Strom `web.push.big`, geparkt, dann Ankündigung an jeden Empfänger einzeln (höchstens 30 s warten). Fehler nennen Ziel, Art und Größe |
| `tb_web/fasttb.py` | neu: `app.ws_join_channel(conn_id, channel)` |
| `live_obs_server.py` | Beitritt zum Kanal, Nachrichten ohne Prompts, `get_prompt`; Seite entdoppelt und lädt Prompts beim Aufklappen. `get_run` findet auch Agenten, die der Scanner noch nicht gesehen hat |
| `utils/toolbox.py`, `types.py` | alte Rust-Brücke gelöscht |
| `en.json` | ein neuer Text, zweisprachig |

Mods mit `hasattr(app, "ws_…")`: `Minu/shared.py`, `Minu/shared_api.py`, `isaa/ui/app.py`. Alle haben einen Ersatzweg; bei Minu griff er bisher nie, weil die alte Methode immer da war.

## 3. Beim Bauen gefunden

**Gleichzeitige Nachrichten gingen verloren.** `tb_com` nummeriert eine Nachricht, bevor es sie abgibt. Überholt ein Faden den anderen, hält der Empfänger die frühere Nummer für eine Wiederholung und wirft sie weg. Bei 300 gleichzeitigen `ws_broadcast` fehlten in beiden Versuchen einzelne Nachrichten.

| | |
|---|---|
| Behoben für tb_web | `web.push` sendet eine nach der anderen (`Hub._sending`) |
| Neuer Test | `test_ws_push_many.py`, ohne Sperre 2 von 2 rot, mit Sperre 4 von 4 grün |
| **Offen** | Die Ursache steckt in `tb_com` und trifft jeden anderen Kanal. Nicht angefasst (E6), eingetragen in `OFFEN.md` §4 |

## 4. Tests, Vergleich mit `38c0538`

| Auswahl | vorher | nachher | neu rot |
|---|---|---|---|
| neue Tests | – | 17 grün (4 davon in Chromium) | – |
| `--test web` | 327 grün, 12 rot | 340 grün, dieselben 12 rot | **0** |
| `--test com` | 147 grün | 147 grün | **0** |
| `--test isaa` | 3379 grün, 430 rot | 3380 grün, 429 rot | **0** |
| `--test core localui isaa isaa_ui` | 3666 grün, 430 rot | gleich (vor der Sperre aus §3, ohne `numpy`) | **0** |

Die roten Tests gab es schon vorher. Ein Teil liegt an dieser Umgebung (Netz gesperrt, optionale Pakete fehlen), nicht einzeln untersucht. Diese Stellen sind hier also nicht abgesichert.

## 5. Nicht geprüft

| Punkt | |
|---|---|
| Echter Agentenlauf mit Modell, icli und Desktop-App | Schritt 5 |
| Verwerfen nach 60 s, Warten bis 30 s bei hängendem Prozess | gebaut, ohne Test |
| Windows, macOS, Wheel, Docker | Schritt 5 ([`OODA5_bericht.md`](OODA5_bericht.md)) |

**Beim Aktualisieren:** Alle ToolBox-Prozesse neu starten. Ein alter Prozess versteht die Ankündigung großer Nachrichten nicht.
