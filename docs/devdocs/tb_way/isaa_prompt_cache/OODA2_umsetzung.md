# Isaa V3: Prompt-Cache – Umsetzung

Basis: master `38c0538`. Lesezeit: etwa 3 Minuten.

**So sind die Prozente zu lesen:** 50 % heißt, die Hälfte der Tokens, die das Modell gelesen hat, kam aus dem Cache. Höher ist besser. Das gilt hier und in allen Oberflächen.

## 1. Die zwei Patches

| Patch | Inhalt |
|---|---|
| `OODA16_isaa_prompt_cache_anzeige.patch` | Rang 1 und 5: Cache bei Anthropic und MiniMax repariert, Anzeige in icli, icli2 und Isaa UI |
| `OODA17_isaa_offene_dateien.patch` | Rang 2: offene Dateien nur bei Änderung ganz senden |

Jeder passt allein auf master. Zusammen gehen sie in beliebiger Reihenfolge, das Ergebnis ist gleich.

## 2. Aus dem Cache gelesen

| Ablauf | Anthropic vorher | Anthropic jetzt | MiniMax vorher | MiniMax jetzt |
|---|---:|---:|---:|---:|
| `self`: Chat, 6 Aufträge | 32 % | **76 %** | 60 % | **76 %** |
| `self`: lesen und schreiben | 50 % | **75 %** | 67 % | **76 %** |
| 10 Dateien öffnen | 11 % | **50 %** | 23 % | **51 %** |
| 10 Dateien öffnen, mit beiden Patches | 11 % | **74 %** | 23 % | **74 %** |
| 30 Schritte, jeder 5. schreibt | 71 % | **86 %** | 77 % | **87 %** |
| 30 Schritte, jeder 10. schreibt | 76 % | **85 %** | 83 % | **86 %** |
| `self`: nur lesen | 79 % | 76 % | 87 % | 76 % |
| 41 Schritte, nur lesen | 88 % | 87 % | 93 % | 87 % |
| 2 Werkzeuge nachladen | 58 % | 51 % | 67 % | 55 % |

**Schlechter wird es, wenn sich im Lauf keine Datei ändert.** Der aktuelle Stand (Dateibaum, Werkzeuge) steht jetzt hinter dem Verlauf und wird jeden Schritt neu gelesen. Dafür verliert eine Änderung nicht mehr den ganzen Verlauf. In langen Läufen lohnt sich das ab etwa einer Änderung je 10 Schritte.

Bei den automatischen Anbietern (zglm/GLM, OpenAI-Art) ändert Patch 16 nichts, dort war der Aufbau schon richtig. Patch 17 hebt „10 Dateien öffnen“ auch dort von 51 auf 74 %.

## 3. Offene Dateien (Patch 17)

| Vorher | Jetzt |
|---|---|
| Jede offene Datei steht bei jedem Schritt ganz im Prompt, zusätzlich zur Antwort von `vfs_view` im Verlauf | Steht der aktuelle Inhalt schon im Verlauf, kommt nur `[Pfad] (lines 1-164, total=164): open, unchanged since your last vfs_view above` |

Beim Ablauf „10 Dateien öffnen“ liest das Modell insgesamt 182 000 statt 268 000 Tokens, also ein Drittel weniger.

Der volle Inhalt kommt automatisch wieder, wenn

- die Datei geändert wurde, auch zurück auf einen älteren Stand,
- die Antwort ausgelagert, verdichtet oder nach einem Neustart nicht mehr da ist,
- jemand anderes die Datei geöffnet hat.

`active_rules.md` kommt immer ganz, ebenso Ausschnitte unter 200 Zeichen. Es gibt keinen gespeicherten Zustand: Der Prompt-Bau vergleicht jedes Mal mit dem Verlauf.

## 4. Anzeige (Patch 16)

| Ort | Was dort steht |
|---|---|
| Isaa UI, Laufbalken | `Cache 74 %` neben dem Kontext, Erklärung beim Darüberfahren |
| Isaa UI, Handy | Eigene ruhige Zeile: Schritt links, Kontext in der Mitte, Cache rechts. Geprüft bei 390 und 320 px |
| Isaa UI, Details eines Schritts | dieser Aufruf und ganzer Lauf. Schmalere Beschriftung und einheitliche Schriftgröße |
| icli | Statuszeile, Aufgaben-Overlay, `/context` |
| icli2 | Fußzeile und `/context` |

![Handy](laufbalken_handy.png)

![Breit](laufbalken_breit.png)

Meldet ein Anbieter keine Cache-Zahlen, steht dort nichts statt einer falschen 0. Das betrifft auch den Weg über litellm.

## 5. Geprüft

- **Neu rot: 0.** Patch 16 gegen master: alle Isaa-Tests, rund 2 400. Danach kamen nur noch Handyansicht und Texte dazu, geprüft mit den neuen Tests und im Browser. Patch 17 und beide zusammen: alle Agent- und VFS-Tests.
- 22 neue Tests. **25 Gegenproben**, jede wurde rot (Patch 16: 18, Patch 17: 7).
- Laufbalken im echten Browser: Deutsch und Englisch, 1200, 390 und 320 px.

**Nicht geprüft:**

- Die Prozente sind aus den echten Anfragen berechnet (Zeichen / 4), nicht beim Anbieter abgelesen. Das Modell war ersetzt.
- Ob ein echtes Modell mit dem Kurzhinweis aus Patch 17 genauso gut arbeitet. Dafür sollte einmal der Bench laufen.

## 6. Nebenbei gefunden, nicht geändert

- 120 Isaa-Tests sind auf master in dieser Umgebung schon rot. Bei einem Teil fehlen hier Netz oder Pakete, die Ursachen habe ich nicht einzeln geprüft.
- `calculate_llm_cost` kennt keinen Cache-Preis. Bei Anthropic ist die Kostenanzeige zu niedrig, weil nur ungecachte Tokens zählen.
- Im fortgesetzten Chat steht die letzte fertige Antwort als `[interrupted before this tool returned …]` im Verlauf.
