# OODA 7 – Viele getrennte Agenten: beide Bremsen behoben

## 1. Ursachen

| Bremse | Ursache | Stelle |
|---|---|---|
| `/global` wird von jedem Agenten neu eingelesen | Die Prüfung „schon eingelesen?“ fragt die Spalte `embedding` ab. Die Spalte gab es nicht, die Abfrage scheiterte immer, `except: pass` verschluckte das | `vfs_memory_bridge.py`, `hybrid_memory.py` |
| Zu viele offene Dateien | Jeder Gedächtnis-Speicher hielt seine Datenbank dauerhaft offen (3 Dateien), dazu das Lauf-Protokoll | `hybrid_memory.py`, `observability.py`, `page/store.py` |

Folgefehler: Nach einem Neustart lieferte die Vektorsuche nichts oder den **falschen Text**, weil nur die Vektoren geladen wurden, nicht die Texte dazu. Das fiel nicht auf, weil ohnehin jedes Mal alles neu eingelesen wurde.

## 2. Änderungen

| Was | Wie |
|---|---|
| Vektor steht in der Datenbank | Neue Spalte `embedding`. Alte Datenbanken werden beim Öffnen ergänzt, vorhandene Vektoren übernommen |
| Eine Datei wird einmal eingelesen | Alle Agenten bilden denselben Fingerabdruck aus Größe und Zeit der Datei. Starten sie gleichzeitig, liest nur einer |
| Gleicher Text kostet ein Embedding | Vor dem Embedding wird geprüft, ob der Text schon da ist |
| Höchstens 64 offene Datenbanken je Thread | Die am längsten unbenutzte wird geschlossen und bei Bedarf neu geöffnet. Eine laufende Transaktion wird nie geschlossen |
| Protokolldateien nur beim Schreiben offen | V3-Protokoll, page-Ereignisse, page-Suchindex |

## 3. Ergebnis

| | vorher | jetzt |
|---|---|---|
| 250 V3-Agenten schreiben nach `/global` | 12 Aktionen/s, 5.132 MB geschrieben | 128 Aktionen/s, 355 MB geschrieben |
| Embedding-Aufrufe nach einem Neustart, nichts geändert | jede Datei erneut | 0 |
| V3 mit `ulimit -n 1024` | Abbruch bei Agent 141 | 1.000 laufen |
| page mit `ulimit -n 1024` | Abbruch spätestens bei Agent 100 | 600 laufen |
| RAM, 1.000 V3-Agenten | 1.094 MB | 695 MB |
| RAM, 1.000 page-Agenten | 1.588 MB | 970 MB |

## 4. Prüfungen

| Prüfung | Ergebnis |
|---|---|
| 14 neue Tests (`test_many_agents.py`) | grün. Gegenprobe: 12 der ersten 13 sind auf dem alten Code rot |
| `test_embedding_schema_migration.py` | 4 vorher rote Tests jetzt grün |
| Breite Auswahl gegen `master` 44c75e5 | neu rot: 0 |
| Golden-Vergleich (56 LLM-Aufrufe, 294 Ereignisse, 108 Schritte) | 0 Abweichungen |

## 5. Grenzen

| Grenze | Bedeutung |
|---|---|
| `/global` mit sehr vielen Dateien | Jeder Agent führt die Dateiliste selbst. 250 Agenten in einem gemeinsamen, wachsenden `/global` brauchen 1.102 MB statt 351 MB. Behoben in OODA 8 |
| Datenbank wird größer | Vektoren stehen jetzt in SQLite, etwa 3 KB je Eintrag bei 768 Dimensionen |
| Über 64 offenen Datenbanken schreibt page mehr | 100 page-Agenten: 1.343 statt 894 MB geschrieben, 344 statt 372 Aktionen/s. Schließen und Öffnen kostet etwas |
| page hält 1 Datei und 1 Thread je Agent | Die Sitzungssperre muss offen bleiben |
| Nicht geprüft | echte Embedding-Anbieter, Windows, Wheel, Docker |
