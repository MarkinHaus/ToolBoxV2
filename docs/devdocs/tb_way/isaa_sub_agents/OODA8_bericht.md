# OODA 8 – RAM bei vollem /global, Schalter im Manifest

## 1. RAM bei vollem /global

**Ursache:** Jeder Agent führte eine eigene Liste aller Dateien in `/global`, dazu einen eigenen Dateibaum als Text und eine eigene Liste „schon eingelesen“.

**Jetzt:** Alles drei gibt es einmal je Prozess. Ein Agent hält nur noch, was er selbst geöffnet, geladen oder geändert hat.

| 50 Agenten, 5.000 Dateien in `/global` | vorher | jetzt |
|---|---|---|
| RAM je Agent | 5,31 MB | 0,41 MB |
| RAM je Agent bei nur 10 Dateien | 0,34 MB | 0,33 MB |

| Agenten schreiben laufend nach `/global` (V3) | RAM vorher | RAM jetzt | Aktionen/s vorher | Aktionen/s jetzt |
|---|---|---|---|---|
| 50 | 288 MB | 253 MB | 171 | 161 |
| 100 (im Wechsel gemessen, je 2 Läufe) | 412 MB | 319 MB | 163–165 | 172–183 |
| 250 | 1.102 MB | 592 MB | 128 | 142 |
| 500 | 1.183 MB | 704 MB | 98 | 110 |

Bis etwa 10 % Unterschied bei den Aktionen/s ist Messrauschen.

## 2. Schalter für die Sub-Agents

`tb-manifest.yaml`:

```yaml
isaa:
  engine:
    sub_agent_engine: v3   # oder page
```

| Vorrang | Quelle | |
|---|---|---|
| 1 | `ISAA_SUB_AGENT_ENGINE` | optional, leer = zählt nicht |
| 2 | `amd.sub_agent_engine` | optional, für einen einzelnen Agenten |
| 3 | Manifest | Standard `v3` |

Ein unbekannter Wert ergibt V3 und eine Warnung im Log. Eine Änderung im Manifest gilt ab dem nächsten Start, wie bei den anderen Engine-Feldern.

## 3. Nebenbei behoben

| Fund | Wirkung |
|---|---|
| Löschen von `/global/a.txt` nahm auch `/global/a.txt.bak` aus den Listen aller Agenten | Es verschwindet nur noch die gelöschte Datei (Ordner weiterhin samt Inhalt) |

## 4. Prüfungen

| Prüfung | Ergebnis |
|---|---|
| Zufallsvergleich: gleiche Befehle mit und ohne geteilte Liste | 360 Folgen zu je 40 Befehlen, 0 Abweichungen |
| 19 neue Tests | grün. Gegenprobe: Auf dem alten Code fehlt die geteilte Liste ganz, die 4 übrigen sind rot |
| 5 absichtliche Fehler im neuen Code | 4 erkannt. Der fünfte ändert nur das Tempo, nicht das Ergebnis |
| Alle Isaa-Tests gegen `master` 6a5f940 | neu rot: 0. Schon vorher rot: 181 und 3 Fehler |
| Manifest-Tests | 90 grün |
| Golden-Vergleich (56 LLM-Aufrufe, 294 Ereignisse, 108 Schritte) | 0 Abweichungen |

In `test_vfs_bridge_perf.py` bekam der Test-Ersatz für das Gedächtnis eine Methode `get`, weil der Code sie jetzt aufruft.

## 5. Grenzen

| Grenze | Bedeutung |
|---|---|
| Nur `/global` wird geteilt | `/vault` und `/project` führt jeder Agent weiter selbst |
| 250 schreibende Agenten: 592 MB statt 351 MB mit eigenen Dateien | Der Rest ist überwiegend der Text des Dateibaums: Wer selbst in `/global` schreibt, hält davon eine eigene Fassung und hat sie im Prompt (nachgemessen mit 150 Agenten) |
| Reihenfolge offener Dateien | Eine selbst angelegte Datei kann nach einem Neu-Einlesen an anderer Stelle im Prompt stehen. Der Inhalt ist gleich |
| Nicht geprüft | Windows, Wheel, Docker |
