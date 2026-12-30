# OODA 3 – Tests

**Wartet auf Freigabe, danach eingefroren.** Grundlage: [`specs.md`](specs.md) §6. Am Produkt ist nichts geändert.

| Datei | Stufe | Prüft |
|---|---|---|
| `toolboxv2/tests/test_web/test_ws_push.py` | fast / slow | T1–T6, T7 ohne Oberfläche |
| `toolboxv2/tests/test_web/test_obs_browser.py` | online | T5 und T7 in Chromium |
| `toolboxv2/tests/test_web/obs_util.py` | – | gemeinsame Prozesse und der nachgespielte Lauf |

`conftest.py`: nur neue Einträge in `SLOW` und `ONLINE`.

## Ergebnis

Damit die Tests nachweislich erfüllbar sind, liefen sie auch gegen einen Wegwerf-Prototyp außerhalb des Repos.

| Stand | `test_ws_push` (12) | `test_obs_browser` (4) |
|---|---|---|
| heutiger Code | 12 rot | 4 rot |
| Prototyp | 12 grün | 4 grün |

| Gegenprobe am Prototyp | Rot |
|---|---|
| Strom aus (T1) | 4 Tests für große Nachrichten |
| ohne Parken, sofort zustellen (T2) | Reihenfolge |
| kein Beitritt zum Kanal (T5) | Live-Schritte, eigener und fremder Prozess |
| Browser entdoppelt nicht (T5) | doppelte Schritte |
| Prompt wieder im `step` (T6) | langer Lauf |

## Dabei gelernt, gilt fürs Bauen

| Punkt | Folge |
|---|---|
| `run_end` kommt auch doppelt (tb_com und Disk-Scanner) | die Seite darf nur einmal neu laden, sonst klappt ein offener Prompt zu |
| Ein eingefrorener Prozess hält `send_stream` auf | je Empfänger ein eigener Faden und eine eigene Ankündigung mit `to=`, höchstens 30 s warten |

## Nicht geprüft

| Punkt | Grund |
|---|---|
| Verwerfen nach 60 s ohne Ankündigung | Test müsste 60 s warten oder ins Innere greifen |
| Empfänger, der zugleich Vermittler von tb_com ist, stirbt | Sache von tb_com, eigene Tests dort |
| T8, vorhandene Tests | Vergleich gegen `38c0538` gehört zu Schritt 4 |
| Empfänger stirbt, unter Windows | `SIGSTOP` gibt es dort nicht, Test wird übersprungen |
| Texte in zwei Sprachen | beim Bauen, vorhandener Wächter zu Regel 15 |
