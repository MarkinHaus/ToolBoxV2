# OODA 5: Betrieb (isaa bench)

Umgebung: Linux-Container, Python 3.12, kein litellm installiert, kein Zugang zu LLM-Anbietern.

## Echt ausgeführt

| Was | Ergebnis |
|---|---|
| 26 mitgelieferte Aufgaben × row, agent, stream, page (Schein-Modell) | 4 Berichte, 0 technische Fehler, 70 s mit 2 Prozessen |
| `tb -c isaa benchUI` | startet auf 127.0.0.1:8791; fremder `Host` → 403 |
| Web-UI in Chromium: starten, zusehen, bewerten, Bericht öffnen | geht; hell, dunkel und 390 px breit angesehen |
| Dashboard-Datei: bewerten → `reviews.json` → `bench review` | Scores im Browser und in den Berichten gleich |
| `calibrate` mit schlechtem Judge | 67 / 50 / 33 % → disqualifiziert |
| npm-Startdatei `pi.cmd`, mit npms eigenem `cmd-shim` erzeugt | JS-Pfad richtig erkannt |

Der Browser fand zwei Fehler, die behoben sind: Die Vorbelegung überschrieb schon getippte Modelle, und unter den Details stand „false“.
Ein flackernder Test fand einen dritten: Ein Auftrag galt als fertig, bevor sein Prozess beendet war, und ließ seinen Agent-Ordner liegen.
Der erste Fix reichte nicht (1 von 12 Wiederholungen rot): psutil meldet einen Prozess schon als tot, während seine Threads noch enden.
Jetzt entscheidet `poll()`. Danach 90 Wiederholungen von `test_agent` und `test_stream` und 3 volle Bench-Läufe (je 181 Tests) ohne Fehler.

## Baseline

`tb --test isaa`, vorher (`5d46d987`) gegen nachher: **neu rot: 0**. Vorher wie nachher dieselben 177 Einträge rot
(167 Fehlschläge, der Rest Fehler und Untertests), alle außerhalb des Bench.

## Blockiert (nicht geprüft)

| Was | Grund | So prüfst du es |
|---|---|---|
| Echte Modelle und echter Judge | Anbieter vom Netzwerk gesperrt, keine Schlüssel | `bench calibrate`, dann `bench run --model <modell> --suite toolboxv2/mods/isaa/base/bench/tasks/chain/quick.yaml` |
| Echtes `pi` und `hermes` | nicht installiert; Aufrufe folgen der Doku | `bench run --adapter pi --model <modell>`; bei Fehler `command` in `harness.yaml` anpassen |
| Windows | kein Windows hier | Web-UI starten, einen Lauf abbrechen |
| Wheel und Installer | nicht gebaut. Das Feature-Zip packt `mods/isaa/*` rekursiv, also auch HTML, CSS und Prompts | nächster Release-Lauf |
| Qualität der zwei Prompts | brauchen deine Daten und Websuche. Geprüft ist nur, dass ihre Beispiele `bench validate` bestehen | Prompt 1 lokal ausführen |

(`bench` = `python -m toolboxv2.mods.isaa.base.bench`)

## Grenzen

- Externe Programme laufen mit den Rechten und Schlüsseln des Nutzers. Der leere Arbeitsordner ist keine Sandbox.
- Die heruntergeladene Dashboard-Datei zeigt keine Modellnamen bei der Bewertung, enthält sie aber im Quelltext.
- Fund außerhalb des Auftrags: F1–F3 in [`OODA1_analyse.md`](OODA1_analyse.md). F3 bewirkt, dass manche Anbieter bei `stream` und `page` 0 Tokens melden.
- Keine Patch-Dateien: Jeder Schritt ist ein eigener Commit auf dem Branch.

## Nachtrag: Judge im Rate-Limit

Auftrag: Judge nachträglich ansetzen (je Frage oder alle), Rückfall über das vorhandene System. Regeln: S28–S32 in [`specs.md`](specs.md).

**Ursache der Ausfälle:** Der Bench baute je Frage einen neuen Limiter. Der vergaß jedes Limit und fragte das gesperrte Modell immer wieder.

**Fehler im Fallback-System von isaa** (gemessen, behoben, gilt auch für FlowAgent):

| Fehler | Jetzt |
|---|---|
| Anderer Anbieter bekam nach 429 den Schlüssel des ersten | jeder Anbieter bekommt nur seinen |
| Nach dem ersten Fallback ging es nicht weiter | die Kette läuft bis zum letzten Modell |
| Fallback-Modelle wurden klein geschrieben | Schreibweise bleibt |
| Schlüssel ungültig oder Guthaben leer beim Fallback beendete die Kette | das nächste freie Modell kommt dran |

Gegenprobe: 11 Stellen gebrochen, alle erkannt (eine durch Hängen statt durch rot).
Nicht geprüft: echte Anbieter. Ihre 429-Meldung kann anders aussehen; ohne lesbare Wartezeit gilt eine kurze, wachsende Sperre.

**Kalibrieren in der Web-UI:** meldete „nicht erreichbar: InternalError“, obwohl der Judge antwortete. FastTB beendet jede Anfrage nach
15 s, die Kalibrierung dauerte länger. Sie läuft jetzt im Hintergrund, mit Fortschritt. Im Test nachgestellt (vorher HTTP 500).

**Strg+C:** Das erste wurde verschluckt (`asyncio.run` fängt es ab), bei der Web-UI und bei `run`/`multirun`. Jetzt reicht eins; `run` und
`multirun` brechen den Lauf dabei ab. Geprüft unter Linux mit `bench ui` und `tb -c isaa benchUI`, nicht unter Windows.
**Leere Meldung „FastTB standalone error:“** (gilt für alle FastTB-Apps): nennt jetzt Anfrage und Zeitlimit, die Web-UI zeigt den Text an.

## Nachtrag: Judge im Rate-Limit

Auftrag: Judge nachträglich ansetzen (je Frage oder alle), Rückfall über das vorhandene System. Regeln: S28–S32 in [`specs.md`](specs.md).

**Ursache der Ausfälle:** Der Bench baute je Frage einen neuen Limiter. Der vergaß jedes Limit und fragte das gesperrte Modell immer wieder.

**Fehler im Fallback-System von isaa** (gemessen, behoben, gilt auch für FlowAgent):

| Fehler | Jetzt |
|---|---|
| Anderer Anbieter bekam nach 429 den Schlüssel des ersten | jeder Anbieter bekommt nur seinen |
| Nach dem ersten Fallback ging es nicht weiter | die Kette läuft bis zum letzten Modell |
| Fallback-Modelle wurden klein geschrieben | Schreibweise bleibt |
| Schlüssel ungültig oder Guthaben leer beim Fallback beendete die Kette | das nächste freie Modell kommt dran |

Gegenprobe: 11 Stellen gebrochen, alle erkannt (eine durch Hängen statt durch rot).
Nicht geprüft: echte Anbieter. Ihre 429-Meldung kann anders aussehen; ohne lesbare Wartezeit gilt eine kurze, wachsende Sperre.
