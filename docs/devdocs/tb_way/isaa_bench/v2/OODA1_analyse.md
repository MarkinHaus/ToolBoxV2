# OODA 1: isaa bench v2 (Agent-Aufgaben + Grader)

Stand: `3d023a1` · nur beobachtet und geprobt, kein Produktcode geändert · Fragen beantwortet (§7), weiter in [`specs.md`](specs.md)

**Kernbefund:** Die vier Aufgaben sind machbar und regelbasiert bewertbar (geprobt, §3). Der heutige Bench kann sie aber nicht messen: Der Agent hat kein Shell-Werkzeug, der Endzustand wird nicht erfasst, und nach 120 s ist Schluss.

## 1. Auftrag

| # | Wunsch |
|---|---|
| A1 | Judge ohne LLM: Ein **Grader** prüft konkrete Checks und liefert Score und bestanden / nicht bestanden |
| A2 | **Wichtiger:** Fragen werden zu Aufgaben in einer Sandbox (wie Terminal-Bench). Bewertet wird der Endzustand |
| A3 | 4 Aufgaben aus der echten TB-Entwicklung: schnell, mittel (5–10 min), schwer (15–30 min), besonders schwer |
| A4 | `row` entfällt; kein Unterschied Streaming / ohne Streaming, nur noch Streaming |

## 2. Ist-Zustand: was im Weg steht

| # | Befund | Beleg | Folge |
|---|---|---|---|
| B1 | Der Bench-Agent hat keine Shell | `shell` nur mit `with_dangerous_shell=True`, das setzt nur icli2 (`module.py:1594`, `icli2/backend.py:132`) | kann keine Tests starten |
| B2 | Checks sehen nur den Antworttext | `sandbox_state` füllen nur externe Programme, und nur als Liste von Dateinamen (`harness.py:184`) | Endzustand nicht prüfbar |
| B3 | Ein Zeitlimit für alle Aufgaben, Vorgabe 120 s; der Agent stoppt nach 30 Schritten | `main.py`, `flow_agent.py:2168` | mittel und schwer brechen ab |
| B4 | Timeout oder leere Antwort = 0 Punkte, ohne Checks | `runner.py`, `adapters.py` | fertige Arbeit zählt nicht |
| B5 | Aufträge laufen mit `PYTHONPATH` = Checkout des Bench | geprobt: `python scripts/x.py` in der Arbeitskopie lädt das **Bench**-`toolboxv2` | Agent testet fremden Code und sieht die Lösung |
| B6 | Der Rest hängt am Judge: Kalibrierung, Bewertung von Hand, Profil, Teile von Web-UI, CLI, `runs.py` | 17 von 28 YAML-Dateien unter `tasks/` nutzen ihn | fällt mit A1 weg |

**Baseline Bench-Tests:** 195 grün. Braucht das gebaute `tbjs.css` und `faiss-cpu`; ohne beide 13 rot.

## 3. Die vier Aufgaben (Vorschlag)

| | Aufgabe | Vorbild im Verlauf | Start |
|---|---|---|---|
| **T1 schnell** | Antworten mit Umlauten und Emojis brechen beim Streamen ab. Gemeldet wird nur ein Anbieter | `359ab1e0`, je Stelle eine Zeile | Commit davor |
| **T2 mittel** | Flow mit eigener Web-Oberfläche: Notizen je Nutzer, Login über CloudM | `add2adf6` (Doc-Server), ISAA-UI | `3d023a1` |
| **T3 schwer** | Neuer Mod: API-Funktionen, Daten je Nutzer, Eintrag in der Oberfläche, Deutsch + Englisch | `fd2707bb` (HabitTracker) | `3d023a1` |
| **T4 besonders schwer** | Mods und Flows auch aus `TB_HOME` laden. Reihenfolge Paket → `TB_HOME` → extern, Warnung bei Doppelten | `9dc0b50` (`toolbox.py`, `flows/__init__.py`, neue Datei `code_paths.py`) | Commit davor |

**Warum sie kniffelig sind**

| | Falle |
|---|---|
| T1 | Derselbe Fehler steckt in zwei Adaptern. `errors="ignore"` beseitigt den Absturz, verliert aber Zeichen |
| T2 | FastTB ist auf localhost **ohne** Login offen. Ohne `auth = True` sieht alles richtig aus, schützt aber nichts |
| T3 | Das naheliegende Vorbild (`set_mod_data`) speichert nichts, siehe F1. Gemeinsamer Speicher zeigt Bert die Daten von Anna |
| T4 | Bei Flows überschreibt heute der zuletzt gelesene Ort den vorigen; wer `TB_HOME` nur anhängt, dreht die Reihenfolge um. Der Import muss auch über `toolboxv2.mods.<Name>` gehen |

**Geprobt**, noch mit Wegwerf-Skripten, nicht mit dem fertigen Grader:

| | Startzustand / falsche Lösung | Richtige Lösung |
|---|---|---|
| T1 | beide Adapter `UnicodeDecodeError` | beide liefern den Text vollständig |
| T2 | ohne Login: HTTP 200 | ohne oder mit falschem Token 401, jeder sieht nur seine Notizen |
| T3 | Bert liest die Daten von Anna | über `tb_data` getrennt, ohne Login 401 |
| T4 | Mod und Flow aus `TB_HOME` nicht gefunden | beide gefunden |

**Alternative zu T4:** `cfffca3`, Deadlock im VFS (`__del__` wartet auf eine Sperre). Der Test aus dem Commit: vorher 2 von 4 rot, nachher 4 grün. Kleinere Änderung, schwerer zu finden, aber ohne `toolbox.py`.

**Nicht geprüft:** die Dauer. Hier gibt es keinen Zugang zu Modellen; 5–10 und 15–30 min sind Zielwerte, die erst ein echter Lauf bestätigt.

## 4. Sandbox: die Lösung darf nicht erreichbar sein

| Weg zur Lösung | Gegenmittel |
|---|---|
| Git-Verlauf | Arbeitskopie als Export ohne `.git`, danach ein neuer erster Commit |
| Checkout des Bench auf demselben Rechner | Container sieht nur die Arbeitskopie (geprobt) |
| Öffentliches GitHub-Repo | Container ohne Netz (geprobt), dazu keine Websuche für den Agenten |
| Versteckte Checks | Grader liegt außerhalb und läuft erst nach dem Agenten, in einem frischen Container |

Vorschlag: Der Agent läuft wie bisher auf dem Rechner. Nur seine Werkzeuge (Shell, Dateien) arbeiten im Container. So liegt auch das neuere `toolboxv2` des Agenten nicht in der Sandbox. Der Startzustand braucht das gebaute `tbjs.css`, sonst startet dort keine FastTB-App.

## 5. Gefunden, nicht geändert (außerhalb des Auftrags)

| # | Fund |
|---|---|
| **F1** | **HabitTracker speichert ohne MinIO nichts und meldet trotzdem Erfolg.** `data_set` antwortet mit HTTP 200 und `error: none`, danach ist der Speicher leer. Ursache: Der Bereich `MOD_DATA` schreibt nur nach MinIO (`scoped_storage.py:619`), und MinIO wurde ausgebaut. Betrifft jeden Mod, der `set_mod_data` nutzt |
| F2 | Ein frischer Checkout startet keine FastTB-App: `tb_web/tbjs/dist/tbjs.css` fehlt, bis `npm run build` lief. Die Meldung nennt den Befehl nicht |

## 6. Fragen an den Owner

| # | Frage | Empfehlung |
|---|---|---|
| Q1 | Sandbox: Docker als Pflicht, oder auch ohne? | **Docker Pflicht.** Ohne Container ist die Lösung erreichbar, der Vergleich wertlos |
| Q2 | Alte Fragen, Judge, Kalibrierung und Bewertung von Hand: löschen? | **Alles löschen.** Alte Berichte bleiben lesbar |
| Q3 | T4: Laden aus `TB_HOME`, Deadlock, oder beide? | **Laden aus `TB_HOME`**, es trifft `toolbox.py` |
| Q4 | Gates: jeden Schritt einzeln freigeben oder Specs, Tests und Bauen gesammelt? | **Specs einzeln, danach gesammelt.** An den Specs hängt, was gemessen wird |
| Q5 | Score: wie zählen Checks? | Pflicht-Checks entscheiden über bestanden. Score = Anteil der Punkte, auch bei nicht bestanden oder Timeout |
| Q6 | Welche Adapter bleiben? | `stream` (V3) und `page`, beide Streaming, dazu `pi`, `hermes` und eigene. `row` und `agent` entfallen |
| Q7 | „alles außer Test und Expterit“ bei T3: richtig verstanden? | Der Mod nutzt die TB-Bausteine wie die anderen Mods. Test- und `exotic`-Mods sind kein Vorbild |

Ohne Einwand gelten Q5–Q7 wie empfohlen.

## 7. Entscheidungen (Owner, 2026-12-29)

| # | Entscheidung |
|---|---|
| E1 | Docker, **dazu ein lokaler Modus** ohne Container. Der Bericht markiert ihn als „nicht isoliert“ |
| E2 | Alte Fragen, Judge, Kalibrierung und Bewertung von Hand werden gelöscht |
| E3 | **Beide** besonders schweren Aufgaben: Laden aus `TB_HOME` und der Deadlock. Zusammen fünf Aufgaben |
| E4 | Specs einzeln freigeben, danach Tests, Bauen und Betrieb gesammelt, ein Commit je Schritt |
| E5 | Q5–Q7 wie empfohlen, kein Einwand |
