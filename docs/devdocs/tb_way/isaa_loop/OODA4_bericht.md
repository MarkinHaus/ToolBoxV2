# OODA 4: Bauen (isaa loop, Schritt 1 und 2)

Specs: [`specs.md`](specs.md). Bedienung: [`README.md`](../../../../toolboxv2/mods/IsaaLoop/README.md). Fertig sind **ein Agent, ein Lauf, Kommandozeile** (Schritt 1) und der **Generator** (Schritt 2, unten). Es fehlen: mehrere Agents, Web-UI, Team.

## Was wo liegt (`toolboxv2/mods/IsaaLoop/`)

| Datei | Aufgabe |
|---|---|
| `package.py` | liest und prüft `env.yaml`, nennt alle Fehler auf einmal |
| `source.py` | Git: Ausgangsstand holen, Ergebnis prüfen und committen, `apply` |
| `evalrun.py`, `loop_eval.py` | Eval im frischen Container ohne Netz: Seite des Hosts, Seite im Container |
| `agent.py` | eine Runde: Agent bauen, Stand in die Sandbox, Zeit, Ergebnis holen |
| `loop.py` | Runden, behalten oder verwerfen, Pause, Absturz, Fortsetzen |
| `cli.py` | `check`, `start`, `status`, `pause`, `resume`, `stop`, `apply` |

## Geändert in isaa

| Änderung | Grund |
|---|---|
| `with_sub_agents(False)`, `with_docker(False)`, `with_lsp(False)` | Sub-Agents ließen sich nicht abschalten; die Docker- und LSP-Schalter endeten immer in einem Fehler |
| Mit `keep` behaltene Werkzeuge stehen in jeder Anfrage | der Agent musste sie sonst erst suchen und laden |
| `engine.loop_detection` | isaa verweigert ab dem dritten Mal denselben Befehl; „ist mein Test fertig?“ ist im Loop normal |
| Sandbox: Port zufällig, bei belegtem Port neuer Versuch | zwei Starts zur selben Zeit nahmen denselben Port |
| Sandbox: der Exit-Code entscheidet, ob ein Befehl fertig ist | ohne Init-Prozess im Container galt ein fertiger Befehl als laufend |
| `agent-sandbox` im Extra `isaa` | fehlte in `pyproject.toml` |

## Tests

| Prüfung | Ergebnis |
|---|---|
| Eingefrorene Tests | 52 von 52 grün, dazu 1 mit echtem Docker (siehe unten) |
| Neu: `test_empty_start.py`, `test_provider.py`, zwei in `test_agent_isolation.py` | 8, grün |
| Echtes Docker (`TB_LOOP_DOCKER=1`) | grün: kein Netz, kein `holdout`, kein root, Original und Ergebnis nicht beschreibbar, nichts vom Host sichtbar |
| `tb --test isaa --fast` gegen den Stand davor | neu rot: 0 (fast und slow) |
| Strg+C unter Last | 32 von 32 grün. Vorher blieb manchmal der Container liegen, weil der Runner das Aufräumen abbrach |
| Gegenprobe | 10 Fehler eingebaut, 9 rot. Der zehnte (Wartezeit, wenn der Router aufgibt) hat jetzt `test_provider.py` |

**Freigegeben und korrigiert, Fehler im Test, nicht im Code:** `test_paths_stay_inside_of_the_source` und `test_a_folder_inside_of_a_repository_names_the_right_way` übergaben `source` doppelt an den Helfer `Env.package` (`TypeError`, bevor der Mod aufgerufen wurde). In `loop_env.py` heißt der Parameter jetzt `project`.

## Offen und bekannt

| Punkt | Stand |
|---|---|
| Echtes AIO-Sandbox-Image, echtes Modell | hier nicht geprüft: Das Image war nicht erreichbar, das Modell war ein Schein-Server. Der erste Lauf bei dir ist der Test |
| Windows | nicht geprüft |
| `network: false` für den Agent, `mode.agents > 1`, `team` | werden mit klarer Meldung abgelehnt |
| Kosten | `stop.tokens` wird nach jeder Runde geprüft, nicht mitten darin |
| Container des Agents ist während der Messung pausiert | geht es nicht, steht nur eine Warnung im Log |
| Normales `/global` in isaa (ohne `with_private_global`) | folgt Symlinks nach außen; `vfs_shell` mit `exec` läuft auf dem Host. Betrifft den Loop nicht |

# Schritt 2: Generator

| Datei | Aufgabe |
|---|---|
| `generator.py` | Gespräch, Werkzeuge des Generators, Selbsttest, Freigabe |
| `examples/tb_data/` | Paket für `tb_data` von Hand, als Vorlage |
| `agent.py` | gemeinsam genutzt: Sitzung öffnen, Warten auf den Anbieter, Websuche |

| Prüfung | Ergebnis |
|---|---|
| Eingefrorene Tests (`test_generator.py`) | 20 von 20 grün |
| Neu: `test_generator_breaks.py` (Strg+C im Selbsttest, Strg+C beim Warten, totes Modell) | 3, grün |
| Gegenprobe | 11 Fehler eingebaut, 9 rot. Die 2 übrigen sicherten dasselbe doppelt ab; eine Hälfte ist gestrichen, die andere jetzt rot |
| Echtes `tb_data`, echte Container, vorgegebene Antworten statt Modell | bestanden: Anfang 1,00, gebremstes `get` 0,69, kaputtes fällt durch, Streuung 0,045, längste Messung 84 s, Selbsttest 8 min |

| Offen | Stand |
|---|---|
| Fertig-Kriterium „er erzeugt das `tb_data`-Paket selbst“ | braucht ein echtes Modell, hier nicht erreichbar. Geprüft ist alles, was das Programm tut, nicht wie gut ein Modell fragt und schreibt |
| `setup` in `examples/tb_data/env.yaml` | die Paketliste ist geprüft, der `pip install` im Docker-Build nicht (kein Netz dort) |
| Ein Test von `tb_data` braucht das Programm `minio` | im Eval des Beispiels ausgenommen |
| Unruhiger Rechner | die Streuung bestimmt `min_delta`. Hier liefen Tests nebenher, auf ruhigem Rechner wird es kleiner |
