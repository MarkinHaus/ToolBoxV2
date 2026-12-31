# Specs: isaa loop (OODA 2)

> **Source of Truth**, freigegeben 2026-12-30. Grundlage: [`OODA1_analyse.md`](OODA1_analyse.md) und deine Antworten. Stand: Schritt 1 gebaut, siehe [`OODA4_bericht.md`](OODA4_bericht.md).

## 1. Entscheidungen

| # | Entscheidung | Von |
|---|---|---|
| E1 | Kein ML-Training. Gedacht für Projekt-Code auf der CPU, erster Fall ist `tb_data` | Owner |
| E2 | Quelle ist ein Git-Repo, ein **Teil** eines Projekts, ein Ordner ohne Git oder **gar kein Projekt** | Owner |
| E3 | Der Loop baut eigene Agents über den Builder: keine Standard-Tools, nicht in isaa registriert, privates `/global` | Owner |
| E4 | Runden im Gleichschritt. Die Zeiten legt der Generator im Gespräch fest, großzügig; lange Runden sind erlaubt | Owner |
| E5 | Sandbox-Fehler werden in isaa selbst behoben, nicht umgangen (**erledigt**, §9) | Owner |
| E6 | Fremder Stand liegt als `peers/best/` daneben, der Agent entscheidet | Empfehlung, kein Einspruch |
| E7 | `eval.py` ist lesbar, dazu optional ein verborgenes `holdout/` | Empfehlung |
| E8 | Netz im Agent-Container an (abschaltbar), im Eval aus | Empfehlung |
| E9 | Eigener Mod `toolboxv2/mods/IsaaLoop`, startet isaa selbst | Empfehlung |

## 2. Quelle und Git

| # | Regel |
|---|---|
| S1 | Jeder Lauf hat ein **eigenes** Git-Repo im Lauf-Ordner. Deins wird nur gelesen, bis du übernimmst |
| S2 | Git-Repo: Stand ist `HEAD`. Nicht committete Änderungen: Rückfrage, ob sie mit sollen |
| S3 | Teil eines Projekts: `edit` nennt die änderbaren Pfade. Das übrige Repo ist sichtbar (Importe!), Änderungen daran werden verworfen |
| S4 | Ordner ohne Git: Kopie, erster Commit ist der Ausgangsstand. Kein Projekt: `start/` im Paket, darf fehlen |
| S4a | **Leerer Start**: ein Repo ohne Commit oder gar kein Projekt geht auch. `edit: ["."]`, `apply` legt den ersten Commit auf `loop/<name>` an. `eval.py` muss den leeren Stand bestehen lassen (z. B. Score 0) |
| S5 | Je Agent ein Worktree auf dem Host. `.git` kommt nie in den Container, nur der Manager committet |
| S6 | Dateien aus dem Container sind fremde Daten: keine Symlinks, keine Pfade nach außen, Größenlimit |
| S7 | `apply`: Git → Branch `loop/<name>` in deinem Repo, ohne Merge. Sonst → Diff zeigen, nach Bestätigung kopieren |

## 3. Loop-Paket

| Datei | Inhalt |
|---|---|
| `agenttask.md` | Ziel, Hintergrund, änderbare Pfade, Verbote, Ideen, Zeit je Runde |
| `eval.py` | Messung, §5 |
| `env.yaml` | alles, was die Maschine liest |
| `holdout/` | optional, sieht nur das Eval |

```yaml
name: tb-data-speed
source: {path: ~/ToolBoxV2, edit: [toolboxv2/tb_data], forbid: [toolboxv2/tb_data/tests, toolboxv2/tb_data/specs.md]}
image: python:3.13-slim            # Eval; der Agent nutzt die AIO-Sandbox
setup: [pip install cryptography pyyaml pydantic]
limits: {cpus: 2, memory: 4g}
network: true                      # nur Agent
time: {round_min: 60, eval_min: 15}
mode: {agents: 4, share: half, team: off}   # team: off | shared | isolated
score: {direction: max, min_delta: 0.03, repeat: 5}
stop: {rounds: 20, plateau: 5}
seed: 1
```

S8 Unbekannte Felder und fehlende Angaben brechen vor dem Start mit klarer Meldung ab.
S9 Zeiten in `agenttask.md` stammen aus `env.yaml`, damit beide nie auseinanderlaufen.

## 4. Generator

| # | Regel |
|---|---|
| S10 | Liest erst die Quelle (nur lesen), fragt dann nur, was er dort nicht findet: Ziel, Messgröße, Tabus, Zeit je Runde, Stopp, Modus |
| S11 | Schätzt die Eval-Dauer durch einen echten Lauf und schlägt daraus die Zeiten vor. Du bestätigst sie |
| S12 | Mindestens ein Stopp (Runden, Zeit, Tokens, Ziel-Score, Plateau) wird ausdrücklich besprochen |
| S13 | Selbsttest: Ausgangsstand besteht, ein kaputter fällt durch, ein absichtlich langsamerer bekommt weniger Punkte. Sonst kein Start |
| S14 | `min_delta` kommt aus der gemessenen Streuung, nicht aus dem Bauch |
| S15 | Start erst nach deiner Freigabe des Pakets |

## 5. Eval

Ergebnis: `{"pass": true, "score": 1.18, "metrics": {…}, "notes": "…"}`

| # | Regel |
|---|---|
| S16 | Frischer Container je Eval, ohne Netz, Limits aus `env.yaml` |
| S17 | Verbotene Pfade und `eval.py` kommen immer aus dem Original, nie vom Agent |
| S18 | Kandidaten-Code läuft als Unterprozess mit anderem Nutzer. Das Ergebnis geht in eine Datei, die er nicht schreiben kann |
| S19 | Evals laufen **nacheinander**, auch bei n Agents, und nie neben arbeitenden Agents. Sonst messen wir die Auslastung |
| S20 | Behalten: `pass` und Score ≥ eigener Stand + `min_delta`. Neuer Gesamt-Bester wird vor dem Verteilen einmal nachgemessen |
| S21 | Absturz oder Zeitlimit = `fail` mit Log-Ende. Kaputtes Eval (auch der Ausgangsstand fällt durch) = Lauf pausiert, statt weiter zu verwerfen |

**Beispiel `tb_data`** (hier gemessen, 7 Durchgänge, Cloud-Container)

| Punkt | Wert |
|---|---|
| `pass` | die 202 Tests des Bereichs `data` grün (rund 26 s) **und** eine Datenbank des Ausgangsstands bleibt lesbar |
| `score` | geometrisches Mittel des Tempos gegen den Ausgangsstand: `set`, `get`, `update_json`, `list`, 1-MB-Werte |
| Streuung | je Wert 2–12 %, Gesamtscore 5 % → Alt und Neu **abwechselnd im selben Lauf** messen |
| Auffällig langsam | `set` mit 1 MB: 26 ms, `get` mit 1 MB: 0,8 ms |
| Tabu | Verschlüsselung, Dateiformat, `tests/`, `specs.md` |

## 6. Agent

| # | Regel |
|---|---|
| S22 | `FlowAgentBuilder` mit `with_only_custom_tools(keep=[…])`, `with_private_global(<Lauf-Ordner>)`, `with_sandbox(import_dirs=[], export_dirs=[], …)`. Nur `build()`, nie `register_agent` |
| S23 | Tools: `sandbox_shell`, `_edit`, `_view`, `_code`, `_browser`; dazu eigene: `web_search`, `look` (nur Bilder aus der Sandbox), `submit` |
| S24 | **Nicht** dabei: `vfs_shell` (`exec` startet Dateien auf dem Host), `look_at` (liest Host-Pfade), `sandbox_connect`, `_import`, `_export` |
| S25 | Das Modell läuft auf dem Host, kein API-Schlüssel im Container |
| S26 | Der Loop kopiert den Stand hinein und holt ihn ab. Der Agent hat darauf keinen Einfluss |
| S27 | Jede Runde beginnt mit frischem Kontext: Aufgabe, eigener Stand, letzte Versuche (auch gescheiterte), `peers/best/` falls erhalten |

**Zeit, damit nichts verloren geht**

| Wann | Was passiert |
|---|---|
| `submit(idee)` | Agent ist fertig, Runde endet für ihn früher |
| 80 % der Rundenzeit | Hinweis: zum Abschluss kommen |
| 100 % | Der aktuelle Stand wird **bewertet**, nicht weggeworfen |
| Modell-Fehler, Rate-Limit | zählt nicht als Rundenzeit; warten, dann weiter |

## 7. Modi

| # | Regel |
|---|---|
| S28 | Runde: Austausch → alle arbeiten → Evals → behalten oder verwerfen → Protokoll |
| S29 | Neuer Gesamt-Bester: `floor(n/2)` der anderen erhalten ihn. Zuerst, wer am längsten nichts verbessert hat; Gleichstand per Seed. `n = 2`: nur jede zweite Runde |
| S30 | Wer nichts erhält, erfährt nichts: kein Score, kein Commit, kein Hinweis |
| S31 | `share: half`, `all` oder `none` |
| S32 | Reine Übernahme heißt `adopted` und zählt nicht als Verbesserung |
| S33 | `team: shared`: Sub-Agents im selben Ordner. `isolated`: je Sub eine Kopie, der Orchestrator wählt. Bewertet wird nur sein Ergebnis |

## 8. Manager, CLI, Web

| # | Regel |
|---|---|
| S34 | Läuft über `tb_web.runs`: Pause, Abbruch, Fortsetzen nach Absturz bei der letzten **fertigen** Runde |
| S35 | `results.jsonl`: Runde, Agent, Commit, Score, Metriken, `keep`/`discard`/`crash`/`adopted`, Idee, Tokens, Dauer |
| S36 | Vorprüfung nennt alles Fehlende auf einmal: Docker, `agent-sandbox`, Image, Modell, RAM für n Container |
| S37 | Am Ende und bei Abbruch werden alle eigenen Container entfernt |
| S38 | CLI: `new`, `check`, `start`, `status`, `pause`, `resume`, `stop`, `apply`. Web kann dasselbe, nur `127.0.0.1`, fremder `Host`/`Origin` → 403 |
| S39 | Web: Generator-Dialog, Score-Verlauf je Agent, Austausch-Baum, Live-Log, Diff, Screenshots |
| S40 | Alle Texte deutsch und englisch (`T(…)`) |

## 9. Voraussetzungen in isaa

| Stand | Punkt |
|---|---|
| ✅ | Import-/Export-Sperre greift, folgt Symlinks, ganze Ordner erlaubbar: `with_sandbox(import_dirs=[…])` |
| ✅ | `with_only_custom_tools(keep=[…])`, `with_private_global(…)`, auch für Sub-Agents |
| ✅ | Privates `/global` ist im Container nur lesbar. Sonst könnte er per Symlink Host-Dateien über das VFS öffnen |
| ✅ | `with_sandbox(alone=True)`: Agents erreichen die Container der anderen nicht, das Internet schon |
| ✅ | CPU-/RAM-Limit, Port nur an `127.0.0.1`, sicherer Parallelstart |
| ✅ | `with_docker()`, `with_lsp()`, `with_sub_agents()` wirken |
| offen | Netz aus für den Agent-Container: `--network none` trennt auch die Sandbox-API, braucht eine eigene Lösung |
| erledigt, S5 | Sub-Agents im selben Sandbox-Ordner: `AIOSandboxBackend.beside(name)`, eigene Shells im selben Container |

## 10. Reihenfolge

| Schritt | Inhalt | Fertig, wenn |
|---|---|---|
| 1 | Paket, Eval-Runner, Agent, `single`, CLI | ein Lauf auf `tb_data` mit handgeschriebenem Paket findet oder verwirft Versuche korrekt |
| 2 | Generator | er erzeugt das `tb_data`-Paket selbst, und je eines für „kein Projekt“ und „Ordner ohne Git“ |
| 3 | `parallel` mit Austausch | 4 Agents, Verteilung nach S29 im Protokoll nachweisbar |
| 4 | Web-UI | Lauf komplett über den Browser |
| 5 | Team | beide Arten in beiden Modi |

## 11. Festlegungen aus den Tests (OODA 3, Schritt 1)

Tests: `toolboxv2/mods/IsaaLoop/tests`, Aufruf `tb --test isaa_loop`. Echt laufen Befehl, isaa-Agent, Git und Dateien. Ersetzt sind LLM-Anbieter und das Programm `docker`; mit `TB_LOOP_DOCKER=1` auch echte Container.

| # | Festlegung |
|---|---|
| T1 | Aufruf: `tb -c IsaaLoop <funktion>`. Dahinter arbeitet `python -m toolboxv2.mods.IsaaLoop <befehl>`. Ohne Lauf-Angabe gilt der letzte Lauf |
| T2 | `eval.py` nutzt `from loop_eval import NEW, BASE, HOLDOUT, run, result`. `run` startet Kandidaten-Code als anderer Nutzer, `result` beendet das Eval |
| T3 | Offene Änderungen im Repo: `--with-changes` oder `--only-committed`, sonst kein Start |
| T4 | Kein Projekt: das Paket bringt den Ordner `start/` mit (darf fehlen, S4a), `apply` braucht `--to <ordner>` |
| T5 | `source.path` ist der Wurzelordner des Repos. Ein Unterordner wird abgelehnt, mit der richtigen Angabe in der Meldung |
| T6 | `apply` überschreibt nie: Branch schon da oder Datei inzwischen geändert → Abbruch |
| T7 | `pause` wartet das Rundenende ab, Strg+C pausiert sofort (Runde beginnt neu), `stop` beendet endgültig |
| T8 | Docker kaputt oder Modell dauerhaft tot → pausiert mit Grund, die Runde zählt nicht |
| T9 | Nichts geändert → `discard` ohne Eval. Ergebnis über 200 MB → `discard` mit Grund |
| T10 | Runde 0 in `results.jsonl` ist der Ausgangsstand (`base`) |
| T11 | `team: off` heißt: der Agent bekommt kein `spawn_sub_agent`. Dafür braucht der Builder noch einen Schalter |

## 12. Festlegungen aus den Tests (OODA 3, Schritt 2: Generator)

`tests/test_generator.py`. Freigegeben und **eingefroren**. Stand: gebaut, siehe [`OODA4_bericht.md`](OODA4_bericht.md).

| # | Festlegung |
|---|---|
| T12 | Aufruf: `new <paket-ordner> [--source <projekt>] [--model …]`. Ohne `--source` ist es „kein Projekt“ |
| T13 | Dialog im Terminal: erst dein Ziel, dann im Wechsel. Der Generator bekommt mit dem Ziel schon die Dateiliste, damit er nichts fragt, was dort steht |
| T14 | Er ist ein eigener isaa-Agent wie in S22, ohne Sandbox. Werkzeuge: `files`, `read`, `search` (nur Projekt), `write` (nur Paket), `self_test`, `web_search` |
| T15 | Nicht lesbar: alles außerhalb, Links nach außen, von Git ignorierte Dateien, `.env` |
| T16 | `self_test(broken, worse oder better)`: Der Generator liefert die Varianten, das **Programm** misst sie im Eval-Container. Beim leeren Start gibt es nichts Schlechteres, dann muss `better` mehr Punkte bekommen |
| T17 | Ausgangsstand 5× messen. `min_delta` ist nie kleiner als die Streuung, das Programm trägt es ein |
| T18 | `eval_min` muss mindestens das Dreifache der längsten Messung sein, sonst nicht bestanden |
| T19 | Erst nach bestandenem Test zeigt das Programm die Zusammenfassung und fragt. `j` = freigeben, jede andere Antwort geht an den Generator. Jede Änderung am Paket verlangt einen neuen Test |
| T20 | Ohne Freigabe bleibt ein Entwurf: `start` lehnt ihn ab, `new <paket-ordner>` setzt das Gespräch fort |
| T21 | Ein Ordner mit fremden Dateien wird nicht angefasst. Unterordner eines Repos: Das Programm trägt selbst die Wurzel ein (T5) |

## 13. Festlegungen aus den Tests (OODA 3, Schritt 3: `parallel`)

`tests/test_parallel.py`. Freigegeben und **eingefroren**. Stand: gebaut, siehe [`OODA4_bericht.md`](OODA4_bericht.md).

| # | Festlegung |
|---|---|
| T22 | Jeder Agent hat eigenen Container, eigenes `/global` und eigenen Stand. `keep` heißt: besser als der **eigene** Stand. Alle arbeiten gleichzeitig, die Evals danach einzeln |
| T23 | Der fremde Stand liegt als `.peers/best/` im Arbeitsordner, dazu Score und Idee im Auftrag. Er gehört nie zum Ergebnis, auch bei `edit: ["."]` |
| T24 | Verteilt wird am **Anfang** einer Runde, frühestens in Runde 2 und nur, was noch nicht verteilt wurde |
| T25 | `n = 2`: verteilt wird nur in den Runden 3, 5, 7 … Der andere bekommt den besten Stand, den es dann gibt |
| T26 | Vor dem Verteilen einmal nachmessen (S20), der schlechtere Wert gilt. Ist danach ein anderer Stand der beste, geht der hinaus (auch nachgemessen) |
| T27 | `adopted`: das Ergebnis gleicht einem schon gemessenen fremden Stand. Es wird nicht neu gemessen, wird aber der eigene Stand |
| T28 | Plateau zählt den **Gesamt-Besten**. Verbessert sich nur ein schwächerer Agent, läuft der Zähler weiter |
| T29 | Absturz, Strg+C oder totes Modell bei **einem** Agent: Die ganze Runde zählt nicht und beginnt für alle neu, jeder mit seinem Stand |
| T30 | `exchange.jsonl` im Lauf-Ordner: Runde, von wem, an wen, Commit, Score. Nur für dich, die Agents sehen es nicht |
| T31 | `status` zeigt den Besten und dazu jeden Agent mit seinem Score |

## 14. Festlegungen aus den Tests (OODA 3, Schritt 4: Web-UI)

`tests/test_web.py` (über HTTP), `tests/test_web_browser.py` (Klicks im echten Browser), `tests/test_web_language.py`.

| # | Festlegung |
|---|---|
| T32 | `ui [--port 8792]`. Die UI zeigt und startet nur. Jede Arbeit macht der normale Befehl als eigener Prozess: **Läufe laufen weiter, wenn die UI endet**, Terminal und UI sehen dieselben Läufe |
| T33 | Nur `127.0.0.1`; fremder `Origin` → 403, fremder `Host` → 401 (gilt nicht als dieser Rechner, so prüft es `tb_web`). Unbekanntes → 404, falsche Eingabe → 400 mit demselben Text wie im Terminal |
| T34 | Offene Änderungen im Projekt: Die UI fragt „mit diesen Änderungen“ oder „nur letzter Commit“, vorher startet nichts |
| T35 | Startet ein Lauf nicht, steht der Grund bei „Lauf starten“, bis man ihn wegklickt |
| T36 | Generator-Dialog: eine Antwort darf mehrere Zeilen haben. Freigeben ist ein Knopf. Unterbrechen räumt auf, der Entwurf bleibt und geht mit demselben Namen weiter. Endet die UI, endet das Gespräch genauso |
| T37 | Neue Pakete liegen unter `<Daten>/isaa_loop/packages/<name>`, oder am angegebenen ganzen Pfad |
| T38 | Live-Log: je Agent und Runde jeder Werkzeug-Aufruf mit Eingabe und Antwort (gekürzt auf 2000 Zeichen), dazu die Bilder, die der Agent angesehen hat (höchstens 30 je Runde). Liegt im Lauf-Ordner unter `agent-<n>/log/`, der Agent sieht es nicht |
| T39 | Diff je Ergebnis: gegen den Stand davor oder gegen den Anfang |
| T40 | `apply` im Browser: Git → Branch, kein Projekt → Zielordner nötig, Ordner ohne Git → erst nach Rückfrage |

## 15. Festlegungen aus den Tests (OODA 3, Schritt 5: Team)

`tests/test_team.py`.

| # | Festlegung |
|---|---|
| T41 | Mit `team: shared` oder `isolated` bekommt der Agent ein Werkzeug `team(tasks)`: je Aufgabe ein Helfer, höchstens 4 gleichzeitig. Es kehrt zurück, wenn alle fertig sind, mit der Antwort von jedem. Beliebig oft je Runde |
| T42 | Helfer haben dieselben Sandbox-Werkzeuge, `look` und `web_search`, aber weder `submit` noch `team`. Ihr Gespräch beginnt leer: Projektaufgabe, eigene Teilaufgabe, änderbare Pfade |
| T43 | `shared`: alle arbeiten im selben Ordner, jeder mit eigenen Shells. Was sie schreiben, ist sofort im Ergebnis |
| T44 | `isolated`: jeder Helfer bekommt eine Kopie des Stands, wie er beim Aufruf ist. Der Agent erfährt die Ordner und übernimmt selbst. Was er nicht übernimmt, zählt nicht |
| T45 | Alle teilen sich **einen** Container, also auch dessen `limits`. Rundenzeit und Tokens gelten für das ganze Team |
| T46 | Scheitert ein Helfer, erfährt es der Agent und macht weiter. Ist das Modell tot, pausiert der Lauf wie sonst |
| T47 | Rundenende beendet auch die Helfer und ihre Shell-Jobs, bevor das Ergebnis geholt wird |
| T48 | Geht in beiden Modi: bei n Agents hat jeder sein eigenes Team |

## 16. Runden einstellen, Mobilansicht (Wünsche nach Schritt 5)

`tests/test_limits.py`, dazu je ein Test in `test_web.py` und zwei in `test_web_browser.py`.

| # | Festlegung |
|---|---|
| T49 | `start` und `resume` nehmen `--rounds N` (insgesamt) und `--minutes M` (je Runde). Geändert wird nur die Kopie des Pakets im Lauf |
| T50 | `resume --rounds` setzt auch einen fertigen Lauf fort. Der Zähler „so lange nichts verbessert“ beginnt dann neu |
| T51 | Ist eine andere Grenze erreicht (Score, Tokens, Stunden), bleibt der Lauf beendet und der Befehl sagt welche. Mit `stop` beendet heißt endgültig |
| T52 | Im Browser: Runden und Minuten beim Start, Runden neben „Weiter“ |
| T53 | Bis 760 px Breite zeigt die Seite **einen** Bereich, die Reiter liegen unten. Tabellen werden zu Karten, nichts ragt seitlich hinaus. Breiter bleibt alles wie vorher |

## 17. Festlegungen aus der Gegenprüfung

`tests/test_findings.py`. Ein Prüfer ohne Vorwissen hat Schritt 1 bis 3 untersucht.

| # | Festlegung |
|---|---|
| T54 | Dateien des Loops in der Sandbox liegen neben dem Projekt, nie darin. Caches und `.git`-artige Namen kommen nie zurück; waren sie committet, bleiben sie, wie sie waren |
| T55 | Kein Weg führt über einen Link: `edit` und `forbid` müssen echte Pfade sein, beim Zurückholen wird nie durch einen Link geschrieben oder gelöscht |
| T56 | Bytes bleiben Bytes: Git-Attribute und Git-Einstellungen des Nutzers ändern im Lauf nichts |
| T57 | Besteht dreimal nacheinander kein Stand, wird der Anfang nachgemessen. Fällt auch er durch, pausiert der Lauf |
| T58 | Nur einmal gemessene Stände werden nachgemessen, bevor sie weitergegeben werden, auch nach einem Rückfall |
| T59 | Dateien, die kein Projekt haben kann, sind `discard` mit Grund, kein Abbruch |
| T60 | SIGTERM und ein geschlossenes Terminal pausieren wie Strg+C |
| T61 | `holdout/` im Projekt, für die Agents sichtbar → das Paket wird abgelehnt |
| T62 | `check` prüft auch das Image der Sandbox (und holt es) und ob `limits.cpus` zum Rechner passt |

## 18. Zwei Modelle (Wunsch)

`tests/test_models.py`, dazu Web und Browser.

| # | Festlegung |
|---|---|
| T63 | Der Agent läuft mit Fast und Complex. `--model` gilt für beide, `--fast` und `--complex` für je eins und gehen vor. Ohne Angabe gelten `$FASTMODEL` und `$COMPLEXMODEL`; fehlt eins, ist es dasselbe |
| T64 | Welches arbeitet, entscheidet isaa wie im Betrieb, der Loop greift nicht mehr ein. Vorher machte immer Complex die Arbeit |
| T65 | Dieselben zwei Felder in der UI bei Gespräch und Start; beim Fortsetzen unter „Modelle ändern“ |
| T66 | Beide werden vor dem Start geprüft. Im Status steht `modell` oder `fast,complex` |

## 19. Festlegungen aus der zweiten Gegenprüfung

| # | Festlegung |
|---|---|
| T67 | Ein leerer `edit`-Ordner ist erlaubt. Fehlt er, weil Git ihn ignoriert oder er nicht committet ist, sagt `start` das |
| T68 | SIGTERM und ein geschlossenes Terminal räumen auch während der ersten Messung und des Selbsttests auf. `nohup` behält seine Wirkung |
| T69 | In einen Ordner ohne Git lässt sich mehrmals übernehmen: Was `apply` selbst kopiert hat, gilt nicht als Änderung des Nutzers |
| T70 | Höchstens 4 Helfer je Agent, auch wenn das Modell `team` mehrfach zugleich aufruft |
| T71 | Kein Agent bleibt nach dem Nachmessen unter dem Anfang |
| T72 | „Unterschied zum Stand davor“ zeigt bei einer Runde ohne Änderung nichts |
| T73 | Mehrere offene Gespräche: Die UI listet sie, man wechselt per Knopf |

## 20. Festlegungen aus der dritten Gegenprüfung

| # | Festlegung |
|---|---|
| T74 | Kein stiller Modellwechsel: Bei 429 wartet der Loop auf das gewählte Modell |
| T75 | Antwortet das Modell eine ganze Runde lang nicht, pausiert der Lauf und nennt es |
| T76 | Was Git ignoriert, zählt nicht, und die Runde sagt das. Ohne Git wirkt `.gitignore` nicht |
| T77 | Was ein hart beendeter Start oder Selbsttest zurücklässt (Ordner, Container), räumt der nächste Start auf |
| T78 | Bricht das Kopieren in einen Ordner ohne Git ab, lässt es sich einfach wiederholen |
| T79 | Geänderte Dateien mit Git-Filter übernimmt `--with-changes` so, wie Git sie speichern würde |
| T80 | Getippte Runden und Modelle bleiben in der UI stehen, bis der Lauf weitergeht |

## 21. Festlegungen aus der vierten Gegenprüfung

| # | Festlegung |
|---|---|
| T81 | Bilder sieht sich Fast an. Nur ein gesetztes `$IMAGEMODEL` geht vor, nie ein Modell aus der isaa-Einstellung |
| T82 | An einem Paket arbeitet immer nur ein Gespräch. Ein zweites wird abgelehnt und nennt den Prozess |
| T83 | `apply` ohne Git ersetzt jede Datei als Ganzes. Auch nach mehreren abgebrochenen oder neuen Ständen gilt nur als Änderung des Nutzers, was wirklich von ihm ist |
| T84 | `--with-changes` übernimmt jede geänderte Datei so, wie Git sie speichern würde, auch bei Zeilenenden (erweitert T79) |

## 22. Festlegungen aus der sechsten Gegenprüfung

| # | Festlegung |
|---|---|
| T85 | Bei `--with-changes` erstellt Git den Ausgangsstand selbst, in einer Kopie seines Index (ersetzt das eigene Kopieren hinter T79 und T84). Index und Dateien des Projekts bleiben unberührt |
| T86 | Weder `start` noch `apply` schreibt oder löscht durch einen Link hindurch |

## 23. Festlegungen aus der siebten Gegenprüfung

| # | Festlegung |
|---|---|
| T87 | Der Loop arbeitet nur in dem Repo, das im Paket steht. Was ein Git-Alias oder Hook an Variablen (`GIT_DIR` und andere) mitgibt, gilt nicht |
| T88 | Was der Nutzer gerade aus Git herausnimmt (`git rm --cached` und ignoriert, etwa `.env`), sieht kein Agent und steht nicht im Branch |
| T89 | Der Generator schreibt nicht durch Links, die der Nutzer ins Paket gelegt hat |

## 24. Festlegungen aus der achten Gegenprüfung

| # | Festlegung |
|---|---|
| T90 | Kann Git ein Repo nicht lesen (fremder Besitzer, verschobener Worktree), startet nichts, und die Meldung von Git erscheint. Es gilt nie als Ordner ohne Git |
| T91 | Volle Platte beim Übernehmen einer Runde: Pause, kein `discard`. Bei `apply` und `--to` bleibt alles Alte, und es lässt sich wiederholen |
| T92 | Ein nie geladenes Submodul gilt als unverändert |
| T93 | In der UI braucht „Übernehmen“ ohne Projekt einen ganzen Pfad; `--to` zeigt den ganzen Pfad |

## 25. Teil der ToolBox

| Nr. | Regel |
|---|---|
| T94 | Ein Mod wie die anderen: `tb -c IsaaLoop <funktion>`, **kein** eigener `tb`-Befehl. `new` und `ui` bekommen das Terminal, ohne Terminal sagt `new`, wo es weitergeht. Hinweise nennen Angaben so, wie man sie hinter `--kwargs` tippt |
| T95 | `module.py` meldet `new`, `check`, `start`, `resume`, `status`, `pause`, `stop`, `apply` und `ui` an. Der Mod-Lader holt sie über `Tools` in `__init__.py`. Ein normaler Import des Pakets legt **keine** App an |
| T96 | Die Funktionen starten die Befehle als eigene Prozesse. Ein Lauf überlebt den, der ihn gestartet hat. Erwartbares kommt als Fehler-`Result` mit Satz |
| T97 | Die App steht in `features/isaa/feature.yaml`. Ihre Adressen beginnen alle mit `/isaaloop`, weil sich gemountete Apps einen Server teilen. Neu gemountet kennt sie Gespräche und Starts noch |
| T98 | Jede Adresse prüft selbst, dass die Anfrage von diesem Rechner kommt. Sonst käme man über einen erreichbaren Server an eine App, die Programme startet |

## 26. Was der Agent gerade macht

| # | Festlegung |
|---|---|
| T99 | Eine ausklappbare Karte zeigt im Gespräch und im laufenden Lauf den Schritt, der gerade läuft: Tätigkeit, Datei oder Befehl, Grund, Sekunden. Ausgeklappt stehen alle Schritte da, jeder mit Eingabe, Ausgabe und Dauer. Bei mehreren Agents gibt es eine Karte je Agent, Helfer sind genannt. Auf oder zu bleibt gemerkt |
| T100 | Jeder Aufruf steht zweimal im Protokoll, am Anfang und am Ende, mit derselben `id`; auch wenn er scheitert oder abgebrochen wird. `begin` und `end` umschließen die Arbeit. Dazu kommt, was das Modell neben den Aufrufen sagt (`think`) und dass es auf den Anbieter wartet (`wait`) |
| T101 | Die Schritte des Generators gibt es nur mit `--json`, getrennt vom Gespräch. Im Terminal ändert sich nichts |
| T102 | Generator, Agents und Helfer haben alle ihre Tools von Anfang an im Schema. Der Prompt nennt sie mit Parametern und sagt nichts über Dinge, die es für sie nicht gibt (Tools laden, VFS-Notizen, Skills). Ein falscher Aufruf bekommt die richtige Form zurück. In isaa ist das der Schalter `with_dynamic_tools(False)`. Ohne ihn lädt jeder Agent seine Tools dynamisch wie bisher |
| T103 | Dauern unter einer Sekunde stehen nicht da. Ab einer Sekunde ist auch das Nachdenken ein Schritt mit Dauer |
| T104 | `web_search` nimmt Perplexity über OpenRouter. Fehlt der Schlüssel oder klappt es nicht, sucht es über SerpAPI, Bing oder DuckDuckGo |
