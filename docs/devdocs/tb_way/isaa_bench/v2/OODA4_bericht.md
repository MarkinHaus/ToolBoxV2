# OODA 4: Bauen (isaa bench v2)

Specs: [`specs.md`](specs.md). Bedienung: [`Readme.md`](../../../../../toolboxv2/mods/isaa/base/bench/Readme.md) im Paket.

## Was wo liegt (`toolboxv2/mods/isaa/base/bench/`)

| Datei | Aufgabe | Specs |
|---|---|---|
| `tasks/<id>/`, `loader.py` | sechs Aufgaben; laden und prüfen | §5, §6, G27–G32 |
| `start.py` | Startstand aus Commit oder `files/`, Diff | G10, G30 |
| `sandbox.py`, `image/` | Docker und lokal, Aufräumen | G3–G9 |
| `adapters.py`, `umgebung.md` | `stream`, `page`; Text über die Umgebung, für alle Modelle gleich | G1, G8, G31 |
| `runner.py`, `runs.py` | eine Aufgabe; Aufträge, je Aufgabe ein eigener Prozess | §1, G33 |
| `grader.py`, `bench_grade.py` | Bewertung; Helfer für `checks.py` | G11–G18 |
| `validate.py`, `vorlage/` | Aufgaben ohne Modell prüfen; Vorlage für `new` | G19, G32 |

Außerhalb des Bench: `ShellSession` in `isaa/module.py` kennt jetzt einen anderen Startbefehl (G7). Ohne Angabe bleibt alles gleich.

**Gelöscht:** alles aus Specs §7, dazu `jsx/bench-configurator.jsx` (Formular für die alten Fragen).

## Drei Messfehler, die erst der Bau zeigte

| Fehler | Jetzt |
|---|---|
| Die Skill-Auswahl des Agenten fragte das `BLITZMODEL` des Nutzers, nicht das gemessene Modell | alle Modell-Rollen zeigen auf das gemessene Modell |
| isaa merkt sich Gelöstes. Der Lösungsweg von Aufgabe 2 stand bei Aufgabe 4 im Kontext | jede Aufgabe bekommt einen eigenen Prozess und ein leeres `TB_HOME` (G33) |
| Ein abgewiesener Schlüssel (401) zählte als Antwort | technischer Fehler (G16) |

## Tests

Ort: `toolboxv2/tests/test_isaa/test_base/test_bench/`. Einziges Double: der LLM-Anbieter (HTTP), dazu Schein-Programme für `pi` und `hermes`.

**Nach dem Einfrieren geändert:**

| Test | Änderung | Grund |
|---|---|---|
| `test_bench_sprache.py` | Importpfad | war falsch |
| `test_bench_laeufe.py`, Werkzeuge | `reason` beim Aufruf; erlaubt sind alle festen Werkzeuge der Engine | Specs G8 nennen sie, der Test kannte nur einen Teil |
| `test_bench_docker.py`, `reset-session` | Suche fand sich selbst | Test war falsch |
| `test_bench_docker.py`, Netz | prüft die Netzwerkkarten | blieb in der Gegenprobe grün |
| `test_bench_laeufe.py`, Prozessbaum | Prozess löst sich vom Elternprozess | prüfte nur eine von zwei Sicherungen |
| Browser, Web, Aufgaben | feste Zahl „5“ entfernt | neue Aufgaben sollen keine Tests brechen |
| neu | Reste nach Absturz, Gedächtnis, Prompt, neue Aufgabe, VFS | Funde und Nachträge |

**Gegenprobe:** 24 Stellen im Code gebrochen, am Ende alle rot. Fünf blieben zuerst grün: Vier Tests wurden geschärft
(Netz, Prozessbaum, VFS ohne Shell, Programm ohne VFS). Beim HTML-Schutz greift eine zweite Sicherung, erst beide zusammen
gebrochen wurde es rot.

**Baseline:** isaa-, Kern- und Web-Tests ohne Bench, vorher (`5bc17aed`) gegen nachher: **neu rot: 0**. Vorher 145 rot. Gemessen
vor den Nachträgen; die ändern nur den Bench und die Übersetzungen, deren Tests liefen danach noch einmal.
Nachher war einmal ein Test mehr rot, `test_b7_job_create_default_is_not_chat_session`. Er hängt an der Reihenfolge und
fällt im alten Stand genauso, wenn isaa vorher im selben Prozess lief.

## Funde außerhalb des Auftrags (nicht behoben)

| # | Fund | Folge |
|---|---|---|
| F1 | `set_mod_data` (z. B. HabitTracker) speichert ohne MinIO nichts, meldet aber Erfolg | Daten weg nach Neustart |
| F2 | Ein frischer Checkout startet keine FastTB-Seite, bis tbjs gebaut ist | die Meldung nennt den Befehl nicht |
| F3 | `[Finalize] commit_run_slow failed: '>' not supported between 'int' and 'str'` nach jedem Agenten-Lauf | nur im Log gesehen, Folge ungeklärt |
| **F4** | **`mv` im VFS meldet Erfolg, ändert in eingehängten Ordnern auf der Platte aber nichts. Ein `rm -r` am neuen Ort löscht danach die Originaldatei** | Datenverlust möglich |

F4 steht im Umgebungstext als Hinweis an alle Agenten, sonst wäre die VFS-Aufgabe unfair. Nach einer Reparatur die Zeile in `umgebung.md` streichen.
