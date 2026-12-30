# OODA 4: Bauen (isaa loop, Schritt 1 bis 5)

Specs: [`specs.md`](specs.md). Bedienung: [`README.md`](../../../../toolboxv2/mods/IsaaLoop/README.md). Fertig sind **ein Agent, ein Lauf, Kommandozeile** (Schritt 1), der **Generator** (Schritt 2), **mehrere Agents mit Austausch** (Schritt 3), die **Web-UI** (Schritt 4) und **Helfer für einen Agent** (Schritt 5).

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
| `network: false` für den Agent | wird mit klarer Meldung abgelehnt |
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

# Schritt 3: mehrere Agents (`parallel`)

| Datei | Änderung |
|---|---|
| `loop.py` | Runde für n Agents, Austausch, Nachmessen, `exchange.jsonl`. Ein Agent ist derselbe Weg mit n = 1 |
| `source.py`, `agent.py` | `.peers/best/` hinein, nie heraus; Auftrag nennt nur eigene Versuche |
| `cli.py`, `generator.py` | Score je Agent im Status; der Generator kennt und bespricht `mode` |
| isaa `sandbox_backend.py`, `builder.py` | neu: `with_sandbox(alone=True)`, siehe unten |

| Prüfung | Ergebnis |
|---|---|
| Eingefrorene Tests (`test_parallel.py`) | 13 von 13 grün |
| Neu: `test_exchange.py` | 8, grün: Glückstreffer ohne Bestand, „kleiner ist besser“, alte Läufe, Reste einer abgebrochenen Runde |
| Neu: `test_real_parallel.py` (`TB_LOOP_DOCKER=1`) | 3 Agents in echten Containern, grün |
| Gegenprobe | 14 eingebaute Fehler, am Ende alle rot. 4 blieben zuerst grün: 1 war falsch gebaut, 1 war doppelt abgesichert, für 2 fehlte ein Test |

**Beim Bauen gefunden und behoben**

| Fund | Lösung |
|---|---|
| Ein Agent erreichte über Dockers Standardnetz die Sandbox-Steuerung der Nachbarn und konnte dort Befehle ausführen | `alone=True`: eigenes Docker-Netz ohne Verbindung untereinander. Der Loop nutzt es immer. **Andere isaa-Agents bleiben, wie sie waren**; ob sie es auch sollen, entscheidest du |
| Ein Glückstreffer kann nachgemessen schlechter sein als der Stand davor | der Agent geht auf den Stand davor zurück |

**Festgelegt, weil die Specs es offen ließen**

| Punkt | Regel |
|---|---|
| Neuer Gesamt-Bester | erst ab `min_delta` Vorsprung vor dem bisherigen, sonst entscheidet die Messstreuung |
| Übernahme ohne genug Vorsprung | unter `min_delta` besser als der eigene Stand → `discard`, nicht `adopted` |
| `.peers/best/` | enthält nur die `edit`-Pfade, der Rest ist ohnehin gleich |

| Offen | Stand |
|---|---|
| Echte AIO-Sandbox, echtes Modell, Windows | hier nicht prüfbar |
| Anbieter-Limits | jeder Agent wartet für sich, sie stimmen sich nicht ab |
| Docker-Netz `tb-sandbox-alone` | bleibt nach dem Lauf bestehen, leer und wiederverwendet |
| Fund außerhalb des Auftrags, nicht geändert | `test_job_session_isolation.py::…test_b7_job_create_default…` ist rot, wenn `test_icli2_omni_track.py` oder `test_agent_world_model.py` vorher im selben Prozess lief. Auf reinem `master` genauso |

# Schritt 4: Web-UI

| Datei | Aufgabe |
|---|---|
| `web.py` | Server (FastTB). Liest die Läufe und startet für jede Arbeit den normalen Befehl als eigenen Prozess |
| `webapp/index.html`, `en.json` | die Seite und ihr Englisch. Aussehen und Helfer kommen vom isaa bench |
| `agent.py` | neu: Protokoll je Runde (`agent-<n>/log/`) und Bilder |
| `cli.py`, `generator.py` | `ui`, dazu `new --json` für die UI |

| Prüfung | Ergebnis |
|---|---|
| `test_web.py` | 13, von außen über HTTP |
| `test_web_browser.py` (`--online`) | 5, im echten Browser: vom Gespräch bis zum Branch |
| `test_web_language.py` | 4, jeder Text in beiden Sprachen |
| Bilder | hell, dunkel, schmal angesehen |

**Beim Bauen gefunden und behoben**

| Fund | Lösung |
|---|---|
| Aus Schritt 1: Am Rundenende sollte der Loop auf noch laufende Werkzeug-Aufrufe warten, tat es aber nicht. isaa gibt Werkzeuge als Coroutine heraus, der Schutz sah nur deren Anlegen | Der Aufruf läuft jetzt ganz in seinem Thread zu Ende (`test_calls.py`) |

| Offen | Stand |
|---|---|
| Windows | hier nicht prüfbar. Das Unterbrechen eines Gesprächs nutzt dort `CTRL_BREAK` |
| Frischer Klon ohne gebautes `tb_web/tbjs/dist/tbjs.css` | FastTB startet dann gar nicht, auch der bench nicht. Nicht geändert. Bauen: `npm ci && npm run build` in `toolboxv2/tb_web/tbjs` |

# Schritt 5: Team, dazu Runden und Mobilansicht

| Datei | Änderung |
|---|---|
| `agent.py` | Werkzeug `team`, Helfer als eigene, nicht registrierte Agents im selben Container |
| isaa `sandbox_backend.py` | `beside(name)`: derselbe Ordner, eigene Shells |
| `loop.py`, `cli.py`, `web.py` | `--rounds`, `--minutes`, fertige Läufe fortsetzen |
| `webapp/index.html` | Reiter und Karten auf schmalen Bildschirmen |

| Prüfung | Ergebnis |
|---|---|
| `test_team.py` | 8, grün |
| `test_limits.py` | 6, grün |
| `test_web_browser.py` (`--online`) | 7, grün, zwei davon neu |

# Gegenprüfung

Ein Prüfer ohne Vorwissen meldete für Schritt 1 bis 3 **21 Fehler, alle behoben**, Tests in `test_findings.py`. Die schwersten:

| Fund | Lösung |
|---|---|
| Mit `edit: ["."]` verschwand ein Ordner `out/` des Projekts | eigene Dateien liegen neben dem Projekt |
| Ein Link in `edit` oder `forbid` konnte das echte Projekt treffen | echte Pfade verlangt, beim Schreiben geprüft |
| `apply` in Ordner ohne Git brach bei Datei ↔ Ordner mitten im Kopieren ab | erst alles prüfen, dann löschen, dann schreiben |
| Nach einem Absturz sperrten liegen gebliebene `*.lock` den Lauf | werden beim Fortsetzen entfernt |
| Strg+C beim Start des Containers ließ ihn liegen | der Start bricht ab und räumt auf |
| Gestarteter Code konnte `eval.py` Dateien unterschieben | nach jedem `run(…)` wiederhergestellt |

## Zweite Gegenprüfung (alle Schritte)

Ein neuer Prüfer ohne Vorwissen meldete **17 Fehler, keinen schweren, alle behoben**. Die wichtigsten:

| Fund | Lösung |
|---|---|
| `start` brach bei leerem `edit`-Ordner ab | erlaubt, fehlende Ordner werden erklärt |
| Terminal zu während der ersten Messung: Container blieb | alle Signale räumen auf |
| UI: nach Wechsel zwischen zwei Läufen fehlten die Details | werden neu geladen |
| UI: Runde ohne Änderung zeigte die Änderung einer älteren | zeigt jetzt nichts |
| Globale Git-Einstellungen (`excludesFile`, `textconv`) störten | gelten im Lauf nicht |
| LFS-Dateien waren ohne Hinweis nur Platzhalter | `start` nennt sie |

Beim Beheben selbst gefunden: `loop.py` fehlte der Import von `PackageError`.

**Angepasst im Testhelfer** `loop_env.py`: Das Schein-Modell beantwortet Aufrufe ohne Werkzeuge mit „ok“. Seit `--model` für beide Modelle gilt, landen dort auch die Nebenaufrufe von isaa.

## Dritte Gegenprüfung

Wieder ein neuer Prüfer: **13 Fehler, keiner schwer (5 mittel, 8 klein), alle behoben**. Die mittleren:

| Fund | Lösung |
|---|---|
| Nach einem 429 lief der Loop still mit einem anderen Modell weiter | wartet auf das gewählte |
| UI: Abgelehntes „Weiter“ verwarf getippte Runden und Modelle | bleiben stehen |
| Abgebrochenes `apply` ohne Git sperrte jedes weitere | wiederholbar |
| Von Git ignorierte Dateien fielen ohne Hinweis weg | Runde und Agent erfahren es |
| `kill -9` in der ersten Messung ließ Ordner und Container liegen | nächster Start räumt auf |

## Vierte Gegenprüfung

**7 Fehler, keiner schwer (5 mittel, 2 klein), alle behoben**. Die mittleren:

| Fund | Lösung |
|---|---|
| Bilder gingen ohne `$IMAGEMODEL` an ein lokales ollama | Fast sieht sie an |
| Volle Platte bei `apply` ohne Git schnitt die alte Datei ab | die alte bleibt ganz |
| Abgebrochenes `apply`, dann bessere Runde: jedes weitere gesperrt | alle eigenen Stände gelten |
| Zwei Gespräche am selben Entwurf überschrieben sich | nur eins gleichzeitig |
| Zeilenenden (`eol=crlf`) bei `--with-changes` falsch | wie Git sie speichert |

## Fünfte Gegenprüfung

**4 Fehler (1 mittel, 3 klein), alle behoben**. Der Prüfer fuhr neun ganze Abläufe in der CLI und die englische UI durch, alle liefen richtig.

| Fund | Lösung |
|---|---|
| `--with-changes` machte aus CRLF-Dateien ganz LF; eingeführt mit der vierten Runde | Git entscheidet selbst, in einer Kopie seines Index |
| Nach `kill -9` konnten drei gleichzeitige Gespräche an derselben Sperre vorbei | das Betriebssystem hält die Sperre |
| Ohne Git: Wurde aus einem Link ein Ordner, sperrte das `apply` | geht |
| Kleine Ordner blieben nach Gesprächen liegen | werden nach einem Tag entfernt |

## Sechste Gegenprüfung

**8 Fehler (1 schwer, 2 mittel, 5 klein), alle behoben**.

| Fund | Lösung |
|---|---|
| **Schwer:** Ein eingecheckter Link auf einen Ordner war durch einen echten Ordner ersetzt, noch nicht committet. `--with-changes` und der Selbsttest schrieben durch den Link in fremde Dateien | Git erstellt den Stand selbst, nichts wird mehr von Hand kopiert |
| Ohne Git: Wurde aus einer Datei ein Ordner, ging nur das erste `apply` | beliebig oft |
| Ohne Git: `apply` konnte nach einem Abbruch durch einen Link löschen | Links gehen immer zuerst |
| Klein: sparse checkout, split index, `core.fileMode=false` (WSL), Dateinamen mit CR, zwei Prozesse beim Aufräumen | die ersten vier erledigt dieselbe Umstellung |

Zur Kontrolle: Der neue Stand stimmt in 30 Repo-Zuständen (Konflikt, sparse, Submodule, sha256, Zeilenenden und mehr) mit `git add` überein. Einzige Absicht: Fremde, nicht eingecheckte Repos im Projekt bleiben draußen.

## Siebte Gegenprüfung

Auftrag: jede Stelle, die schreibt oder löscht. **8 Fehler (1 schwer, 2 mittel, 5 klein), alle behoben**. Rund 1000 zufällige Folgen von Änderungen und Abbrüchen bei `apply` ohne Git blieben ohne Schaden.

| Fund | Lösung |
|---|---|
| **Schwer:** Aus einem Git-Alias in einem verlinkten Worktree gestartet, arbeitete der Loop im Repo des Nutzers und konnte dort Änderungen verwerfen | geerbte Git-Variablen gelten nicht |
| Eine gerade aus Git genommene `.env` ging mit `--with-changes` an das Modell und in den Branch | bleibt draußen |
| Der Generator schrieb durch einen Link (`holdout`) in Daten des Nutzers | wird abgelehnt |
| Klein: `apply --to .` ersetzte den Ordner, drei Sonderfälle bei `apply`, ein Repo anstelle einer Datei | behoben |

Dazu ist `apply` ohne Git bei vielen Dateien schneller.

**Bekannte Grenze:** Ein Klon mit `--filter` und zugleich sparse checkout geht nicht, weil dem Klon Dateien fehlen. `start` bricht dann mit der Meldung von Git ab.

## Achte Gegenprüfung

Auftrag: Geheimnisse, Datensicherheit, noch nicht geprüfte Abläufe. **7 Fehler (1 schwer, 3 mittel, 3 klein), alle behoben**. `apply` in einer laufenden Runde, vier Läufe zugleich und die Browser-Abläufe mit leerem Repo und ohne Projekt liefen richtig.

| Fund | Lösung |
|---|---|
| **Schwer:** Konnte Git ein Repo nicht lesen, galt es als Ordner ohne Git. Ignorierte Dateien wie `.env` gingen ans Modell | startet nicht, sagt warum |
| Nie geladenes Submodul mit geändertem Zeiger verschwand im Branch | bleibt |
| Volle Platte beim Übernehmen einer Runde zählte als verworfen | Pause |
| Volle Platte bei `apply` ohne Git sperrte jedes weitere | wiederholbar |
| Klein: halbe Kopie bei `--to`, stummes Ende bei voller Platte, relativer Zielordner in der UI | behoben |

## Neunte Gegenprüfung

Auftrag: die letzten Korrekturen, isaa für alle anderen, der erste Tag eines neuen Nutzers nach README. **Urteil: bereit zum Mergen.** 5 kleine Fehler, alle behoben:

| Fund | Lösung |
|---|---|
| Fehlte pytest im Eval-Image, war die Begründung leer | Beispiel nimmt auch die Fehlerausgabe, README nennt `setup` |
| „Weiter mit: new …“ ließ sich nicht einfügen | ganzer Befehl mit Modell |
| Volle Platte beim Übernehmen einer Runde: nicht auf jedem Weg eine Pause | jetzt immer |
| Nach `safe.directory` für ein fremdes Repo kam noch eine zweite Rückfrage | reicht einmal |
| `check` ohne Git: „Unerwarteter Fehler“ | „git ist nicht installiert“ |

**Für die Versionshinweise:** `sandbox_import` und `sandbox_export` erlauben für alle Agents nur noch den VFS-Ordner und `TB_SANDBOX_*_DIRS`. Vorher ging jeder Ordner des Rechners. Die Ablehnung nennt die Einstellung.

## Nachtrag: Teil der ToolBox

Fund des Owners: IsaaLoop hatte keine Exports, `tb -c IsaaLoop …`, Local UI und Local CLI kannten es nicht. Es lief nur über `python -m`. Jetzt nach T94 bis T98 angebunden, Tests in `tests/test_toolbox.py`.

| Dabei gefunden | Stand |
|---|---|
| `tb_core/lang/en.json` auf `master` ohne Komma in Zeile 898: Auf Englisch stürzte jeder Text ab | behoben |
| Lange Docker-Meldung lief aus der Karte | behoben |
| Drei Tests in `test_localui/test_shell.py` sind auf `master` rot (`test_guards`, `cbor2` fehlt, Befehl `broker` gibt es nicht) | offen, nicht Teil des Auftrags |

## Achte Gegenprüfung

Auftrag: Geheimnisse, Datensicherheit, noch nicht geprüfte Abläufe. **7 Fehler (1 schwer, 3 mittel, 3 klein), alle behoben**. `apply` in einer laufenden Runde, vier Läufe zugleich und die Browser-Abläufe mit leerem Repo und ohne Projekt liefen richtig.

| Fund | Lösung |
|---|---|
| **Schwer:** Konnte Git ein Repo nicht lesen, galt es als Ordner ohne Git. Ignorierte Dateien wie `.env` gingen ans Modell | startet nicht, sagt warum |
| Nie geladenes Submodul mit geändertem Zeiger verschwand im Branch | bleibt |
| Volle Platte beim Übernehmen einer Runde zählte als verworfen | Pause |
| Volle Platte bei `apply` ohne Git sperrte jedes weitere | wiederholbar |
| Klein: halbe Kopie bei `--to`, stummes Ende bei voller Platte, relativer Zielordner in der UI | behoben |

## Neunte Gegenprüfung

Auftrag: die letzten Korrekturen, isaa für alle anderen, der erste Tag eines neuen Nutzers nach README. **Urteil: bereit zum Mergen.** 5 kleine Fehler, alle behoben:

| Fund | Lösung |
|---|---|
| Fehlte pytest im Eval-Image, war die Begründung leer | Beispiel nimmt auch die Fehlerausgabe, README nennt `setup` |
| „Weiter mit: new …“ ließ sich nicht einfügen | ganzer Befehl mit Modell |
| Volle Platte beim Übernehmen einer Runde: nicht auf jedem Weg eine Pause | jetzt immer |
| Nach `safe.directory` für ein fremdes Repo kam noch eine zweite Rückfrage | reicht einmal |
| `check` ohne Git: „Unerwarteter Fehler“ | „git ist nicht installiert“ |

**Für die Versionshinweise:** `sandbox_import` und `sandbox_export` erlauben für alle Agents nur noch den VFS-Ordner und `TB_SANDBOX_*_DIRS`. Vorher ging jeder Ordner des Rechners. Die Ablehnung nennt die Einstellung.
