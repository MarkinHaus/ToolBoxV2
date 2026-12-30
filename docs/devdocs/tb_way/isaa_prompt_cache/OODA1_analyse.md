# Isaa V3: Prompt-Cache – Analyse

Stand: master `b718fb2` (30.12.2026). Nur Analyse, kein Code geändert. Lesezeit: etwa 5 Minuten.

## 1. Kurz

- **Anbieter mit automatischem Cache** (zglm/GLM = Standard, OpenAI-Art, Groq, Gemini …): Der Aufbau ist gut. Etwa **75 %** der Eingabe-Tokens sind wiederverwendbar. Schwach wird es bei offenen Dateien (50 %) und beim Nachladen von Werkzeugen (55 %).
- **Anthropic**: gut, solange der Agent nur liest (79 %). Sobald sich Dateien ändern, fällt es auf 50 %, im Chat auf **32 %**. Der Grund ist ein Fehler im Aufbau, keine Notwendigkeit.
- **Größter Bruchpunkt**: der dynamische Block (Werkzeug-Slots, Dateibaum, offene Dateien). Er wird jeden Schritt neu gebaut und landet bei Anthropic und MiniMax *vor* dem Verlauf statt dahinter.

**Cache-Regel:** Wiederverwendet wird nur der byte-gleiche Anfang. Ab der ersten Änderung zählt alles dahinter als neu.

## 2. Wie viel wird heute gecacht?

„Kosten“ = Eingabekosten im Vergleich zu ganz ohne Cache (100 %), niedriger ist besser.

| Szenario | Anthropic gelesen | Anthropic Kosten | Automatisch gelesen | Automatisch Kosten | MiniMax gelesen |
|---|---:|---:|---:|---:|---:|
| `self`: 10 Dateien lesen | 79 % | 32 % | 76 % | 31 % | 87 % |
| `self`: lesen und schreiben | 50 % | 66 % | 76 % | 32 % | 67 % |
| `self`: Chat, 6 Aufträge | **32 %** | **83 %** | 76 % | 31 % | 60 % |
| 10 Dateien öffnen (`vfs_view`) | **11 %** | **111 %** | **50 %** | 55 % | 21 % |
| 2 Werkzeuge nachladen | 58 % | 56 % | 55 % | 50 % | 67 % |
| Langer Chat nach Neustart | 36 % | 73 % | 55 % | 50 % | 62 % |
| Langer Lauf, 41 Schritte | 87 % | 23 % | 87 % | 22 % | 93 % |
| 3 Sub-Agenten | 50 % | 65 % | 60 % | 46 % | 71 % |

111 % heißt: Der Cache kostet hier mehr als er bringt. Er wird jeden Schritt teuer geschrieben und fast nie gelesen.

**Eine Anfrage von `self` in der Mitte eines Laufs (Schritt 6):** Werkzeuge 3 100, fester Prompt 5 200, Verlauf 8 600, dynamischer Block 2 200 Tokens.

## 3. Die Bruchpunkte

Wichtigkeit = für den Agenten. Wirkung = auf den Cache.

| # | Bruchpunkt | Warum gibt es ihn? | Wichtig | Wirkung | Was geht verloren? |
|---|---|---|---|---|---|
| 1 | **Dynamischer Block** (`_build_dynamic_system_prompt`) | Agent sieht jeden Schritt den aktuellen Stand: Dateien, Slots, Skills | hoch | Automatisch: klein. **Anthropic/MiniMax: sehr groß** | Automatisch: nur der Block selbst, meist 11–22 % der Eingabe. Anthropic: bei jeder Änderung fester Prompt **und ganzer Verlauf** |
| 2 | **Offene Dateien** in Block 1 (`_build_vfs_state_block`) | Agent arbeitet immer auf dem neuesten Inhalt | mittel | **sehr groß**, überall | 10 Dateien zu je 6 000 Zeichen: Block wächst von 2 000 auf 17 000 Tokens, jeden Schritt voll bezahlt. Der Inhalt steht zusätzlich schon im Verlauf (Antwort von `vfs_view`) |
| 3 | **Werkzeuge laden** (`load_tools`, `_get_tool_definitions`) | Nur passende Werkzeuge, kleiner Prompt | hoch | **groß**, überall | Werkzeuge stehen ganz vorn: Cache komplett weg, 9 000–12 500 Tokens je Laden |
| 4 | **Recall an Position 1** (`_setup_init`) | Erinnerung an frühere Aufträge und Dateien | hoch | groß, nur bei neu aufgebautem Verlauf | Der ganze alte Chat, rund 7 000 Tokens je Auftrag |
| 5 | **Gleitendes Fenster**: letzte 25 Nutzer-Nachrichten | Begrenzt den Verlauf | mittel | wie 4, erst ab 25 Nachrichten | Vorn fällt eine Nachricht weg, alles rückt nach |
| 6 | **System-Hinweise im Lauf**: Schleifenwarnung, Task-Map | Holt den Agenten aus Schleifen, gibt Erfahrung mit | hoch | Automatisch: keine. Anthropic/MiniMax: groß, je Hinweis einmal | Anthropic: gelesen fällt für einen Schritt von 14 300 auf 2 900 Tokens |
| 7 | **Verdichten** bei 60 000 Tokens (`_maybe_compact_history`) | Schützt vor vollem Kontext | **sehr hoch** | einmalig groß, **lohnt sich** | 42 000 Tokens neu, dafür schrumpft die Anfrage von 62 000 auf 19 000 |
| 8 | **Fokuswechsel** (`shift_focus`) | Agent räumt selbst auf | hoch | einmalig mittel, etwa neutral | Rund 7 000 Tokens Verlauf, der danach auch nicht mehr mitgeschickt wird |
| 9 | **Auslagern alter Ausgaben** (`_retroactive_offload`) | Platz für große Ausgaben | mittel | selten | Kam in keinem Lauf vor, das Verdichten greift vorher |
| 10 | **Modellwechsel** (fast/complex, Ausweichmodell) | Qualität und Ausfallsicherheit | hoch | komplett, selten | Jedes Modell hat einen eigenen Cache |
| 11 | **Mehrere API-Schlüssel** (`balance`, der Vorgabewert) | Verteilt die Last | mittel | hängt vom Anbieter ab | Liegen Schlüssel in getrennten Konten, trifft der Cache nur zufällig |
| 12 | **5 Minuten Haltbarkeit** (Anthropic) | Vorgabe des Anbieters | – | alles nach längerer Pause | Zum Beispiel wenn der Nutzer später antwortet |

**Kein Bruch** (gemessen): Zurufe an den laufenden Agenten, der nächste Auftrag im selben offenen Chat und die Uhrzeit in der Nachricht. Diese Stellen sind gut gebaut.

**4 und 5 gehören zusammen.** Im langen Chat bringt es nichts, nur eines zu beheben (50–51 %). Beides zusammen senkt die Kosten auf 35 %.

## 4. Drei Fehler bei Anthropic

| Fehler | Stelle | Folge |
|---|---|---|
| Alle System-Texte wandern nach vorn ins `system`-Feld, auch der dynamische Block | `adapters/anthropic.py`, `_convert_messages` (MiniMax ebenso: `_sanitize_messages`) | Bruchpunkte 1 und 6 treffen den ganzen Verlauf |
| Die Marke sitzt auf dem **letzten** System-Text, also dem dynamischen. Der Kommentar im Code sagt „static system prompt“ | `cache_control.py`, Schritt 1 | Der feste Prompt hat keine eigene Marke. Von 4 erlaubten Marken sind nur 3 benutzt |
| Die Marke auf einer Nutzer-Nachricht geht beim Umwandeln verloren | `_convert_user_content` | Der Verlauf wird direkt nach jeder Nutzer-Nachricht nicht gecacht |

Was die Korrekturen bringen (Eingabekosten, berechnet aus denselben Anfragen):

| Szenario | Heute | Eigene Marke für festen Prompt | Nutzer-Marke repariert | Dynamisches hinter den Verlauf |
|---|---:|---:|---:|---:|
| `self`: Chat | 83 % | 61 % | 76 % | **34 %** |
| `self`: lesen und schreiben | 66 % | 48 % | 66 % | **35 %** |
| Dateien öffnen | 111 % | 100 % | 111 % | **57 %** |
| `self`: nur lesen | 32 % | 32 % | 32 % | 34 % |

## 5. Empfehlung

| Rang | Maßnahme | Gewinn | Risiko für den Agenten |
|---|---|---|---|
| 1 | Anthropic und MiniMax: dynamischen Block und Hinweise hinter dem Verlauf lassen, Marken richtig setzen | Anthropic 83 → 34 % | gering, andere Anbieter bekommen es heute schon so |
| 2 | Offene Dateien nur einmal schicken: ganz bei Änderung, sonst nur Name und Zeilen | bei offenen Dateien am größten, für alle Anbieter | mittel, muss mit dem Bench geprüft werden |
| 3 | Recall hinter den Verlauf **und** Fenster in Sprüngen kürzen (z. B. 35 → 25) | langer Chat 50 → etwa 35 % | gering |
| 4 | Werkzeuge gesammelt am Anfang laden statt einzeln | 50 → 37 % im Beispiel | gering |
| 5 | Cache-Trefferquote in der UI anzeigen | macht alles hier im Betrieb messbar | keins |

**So lassen:** Verdichten, Fokuswechsel, Modellwechsel. Sie sparen mehr oder schützen mehr, als sie kosten.

## 6. Nebenbei gefunden

- **Trefferquote ist unsichtbar.** Die Zahlen kommen an und werden im Router gezählt, aber nirgends angezeigt.
- **Tokens bei Anthropic zu niedrig.** Gezählt werden nur die ungecachten Tokens. Die Kostenschätzung kennt keinen Cache-Preis.
- **Falscher Text im fortgesetzten Chat.** Die letzte Antwort des Agenten steht beim nächsten Auftrag als `[interrupted before this tool returned …]` im Verlauf, obwohl sie fertig war.

## 7. Wie gemessen

- **Echt**: V3-Engine, Dateisystem, `self`-Agent, Umwandlung für Anthropic und MiniMax. **Ersetzt**: das Sprachmodell (feste Schritte) und die Einbettung. 15 Szenarien.
- **Berechnet, nicht beim Anbieter abgelesen**: Trefferquote und Kosten. Tokens = Zeichen / 4. Preise: lesen 0,1×, schreiben 1,25× (Anthropic), beim automatischen Cache nur lesen 0,1×. Neuere Claude-Modelle lesen noch billiger, andere Anbieter geben oft weniger Rabatt.
- **Automatischer Cache = Obergrenze.** Anbieter garantieren keine Treffer.
- **Annahme**: Die Marke innerhalb eines Werkzeug-Ergebnisses wirkt bei Anthropic. Wenn nicht, sind die heutigen Anthropic-Werte schlechter.
- **Nicht gemessen**: Zeilen 9 bis 12 der Tabelle, sie stammen aus dem Code. Einige Claude-Modelle (Opus 4.6, Haiku 4.5) cachen erst ab 4 096 Tokens, dort steigt `self`-Chat von 83 auf 95 %.
- **Update `07a8eda` → `b718fb2`**: Auf den Cache wirkt nur der Fokuswechsel. Vorher blieb der alte Verlauf im Messlauf stehen, jetzt wird er wirklich geleert. Es wird anteilig weniger gecacht (64 statt 72 %), aber auch deutlich weniger geschickt (109 000 statt 143 000 Tokens). Alle anderen Werte bleiben gleich.
