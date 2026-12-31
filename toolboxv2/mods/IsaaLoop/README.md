# IsaaLoop

Ein isaa-Agent verbessert ein Projekt Runde für Runde in einer Sandbox. Ein festes `eval.py` entscheidet, was bleibt. Regeln: [`specs.md`](../../../docs/devdocs/tb_way/isaa_loop/specs.md).

```bash
tb -c IsaaLoop new <paket> --kwargs source=<projekt> model=<anbieter/modell>
```

```bash
tb -c IsaaLoop start <paket> --kwargs model=<anbieter/modell>
```

`tb -c IsaaLoop` allein listet alle Funktionen. Angaben stehen als `name=wert` hinter `--kwargs`.

| Funktion | Angaben | Wirkung |
|---|---|---|
| `new <paket>` | `source` | Gespräch mit dem Generator, im Terminal: Er liest das Projekt, fragt den Rest, schreibt das Paket. Nach bestandenem Selbsttest gibst du es mit `j` frei. Ohne Freigabe bleibt ein Entwurf, derselbe Befehl setzt ihn fort |
| `check <paket>` | | nennt alles, was fehlt; startet nichts |
| `start <paket>` | `rounds`, `minutes`, `changes` | misst den Ausgangsstand, gibt den Namen des Laufs zurück; die Runden laufen im Hintergrund weiter |
| `status [lauf]` | | alle Läufe oder einer |
| `pause` · `stop [lauf]` | | nach der Runde anhalten · endgültig beenden |
| `resume [lauf]` | `rounds`, `minutes` | weiter. Mit mehr `rounds` geht auch ein fertiger Lauf weiter |
| `apply [lauf]` | `to`, `yes` | besten Stand übernehmen: als Branch `loop/<name>`, mit `to=<ordner>` in einen neuen Ordner, bei Projekten ohne Git mit `yes=true` ins Projekt |
| `ui` | `port` | alles davon im Browser, siehe unten |

Ohne Lauf gilt der letzte. `rounds` zählt **insgesamt** und ersetzt die Zahl aus dem Paket, `minutes` ist die Zeit je Runde.

Modelle: isaa arbeitet mit zweien, **Fast** und **Complex**, und entscheidet selbst, welches was macht. Gilt für `new`, `check`, `start` und `resume`:

| Angabe | Wirkung |
|---|---|
| `model=X` | ein Modell für beides |
| `fast=F` · `complex=C` | getrennt; auch einzeln, das andere bleibt |
| nichts | `$FASTMODEL` und `$COMPLEXMODEL`; bei `resume` die Modelle des Laufs |

Bei zwei verschiedenen Modellen kann auch Fast allein arbeiten, im Gespräch sogar `eval.py` schreiben. Soll sicher das starke Modell arbeiten, nimm `model`. Ist ein Modell ausgelastet, wartet der Loop; er wechselt nicht auf ein anderes. Bilder (`look`) sieht sich Fast an, oder `$IMAGEMODEL`, wenn es gesetzt ist.

Quelle (`source` in `env.yaml`):

| Fall | `path` | `edit` | Ergebnis |
|---|---|---|---|
| Git-Repo oder ein Teil davon | Wurzel des Repos | `[src/teil]` | Branch `loop/<name>` |
| frisches Repo nach `git init`, noch ohne Commit | Wurzel | `["."]` | Branch `loop/<name>` mit dem ersten Commit |
| Ordner ohne Git | Ordner | `[teil]` | Dateien nach Rückfrage |
| kein Projekt | weglassen | `["."]`, Startdateien optional in `start/` | `apply` mit `to=<ordner>` |

Beim leeren Start muss `eval.py` auch den leeren Stand bestehen lassen, z. B. `result(True, 0.0)`.

Mehrere Agents gleichzeitig (`mode` in `env.yaml`):

```yaml
mode: {agents: 4, share: half}      # half, all oder none
```

Jeder Agent hat eigenen Container und eigenen Stand. Am Anfang einer Runde bekommt bei `half` die Hälfte der anderen den besten Stand als `.peers/best/`, vorher wird er nachgemessen. Bei zwei Agents geschieht das nur jede zweite Runde. Wer wann was bekommen hat, steht im Lauf-Ordner in `exchange.jsonl`. `limits` gilt je Agent, Tokens fallen für jeden an.

Offene Änderungen im Git-Projekt: `start` verlangt `changes=with-changes` (sie gehören zum Ausgangsstand) oder `changes=only-committed` (sie bleiben außen vor).

Helfer für einen Agent:

```yaml
mode: {team: shared}      # off, shared oder isolated
```

Der Agent verteilt dann Teilaufgaben an bis zu 4 Helfer gleichzeitig. `shared`: alle arbeiten im selben Ordner. `isolated`: jeder bekommt eine Kopie, der Agent übernimmt, was gut ist. Container, Rundenzeit und Tokens teilen sich alle.

## Im Browser

`tb local-ui` zeigt **isaa loop** als App, geöffnet unter `/isaaloop`. Die Funktionen stehen dort auch in der Werkstatt und für Abläufe. Allein, ohne Local UI:

```bash
tb -c IsaaLoop ui
```

Dann `http://127.0.0.1:8792` öffnen. Nur dieser Rechner kommt darauf.

| Bereich | Was du dort machst |
|---|---|
| Neues Paket | Gespräch mit dem Generator, am Ende `Freigeben`. `Unterbrechen` lässt den Entwurf liegen, derselbe Name setzt ihn fort |
| Lauf starten | Paket wählen, Fast- und Complex-Modell (leer = dasselbe), auf Wunsch andere Runden und Minuten. Bei offenen Änderungen im Projekt fragt die Seite nach |
| Lauf | Score je Agent, wer wessen Stand bekam, alle Runden. Pause, Weiter, Beenden, mehr Runden, Modelle ändern, besten Stand übernehmen |
| Runde anklicken | Unterschied zum Stand davor oder zum Anfang, dazu jeder Schritt des Agents und die Bilder, die er sich angesehen hat. Die laufende Runde siehst du live |

Auf schmalen Bildschirmen liegen die Bereiche hinter Reitern am unteren Rand: Neu, Läufe, Lauf, Runden, Details.

Eine ausklappbare Karte zeigt, was der Generator oder der Agent gerade macht, und darunter jeden Schritt mit Eingabe, Ausgabe und Dauer.

Läufe laufen weiter, wenn du die UI beendest. Ein offenes Gespräch endet mit ihr, der Entwurf bleibt. Neue Pakete liegen im Datenordner unter `isaa_loop/packages/`.

## Paket

Beispiel von Hand geschrieben: [`examples/tb_data`](examples/tb_data).

| Datei | Inhalt |
|---|---|
| `agenttask.md` | Aufgabe für den Agent |
| `env.yaml` | Quelle, Image, Zeiten, Score, Ende; Beispiel in den Specs §3 |
| `eval.py` | Messung, siehe unten |
| `holdout/` | optional, sieht nur `eval.py` |
| `start/` | Startdateien, wenn es kein Projekt gibt |

```python
from loop_eval import BASE, NEW, run, result

tests = run(["python", "-m", "pytest", "-q"], cwd=NEW)
result(tests.returncode == 0, score=1.0, metrics={}, notes=(tests.stdout + tests.stderr)[-500:])
```

pytest ist im Image nicht dabei, dafür in `env.yaml`: `setup: [pip install pytest]`.

Projekt-Code immer über `run(…)` starten: Er läuft als anderer Nutzer und kann weder `holdout/` lesen noch das Ergebnis schreiben. Ein `import` des Projekts in `eval.py` hebt diesen Schutz auf.

| Regel für `eval.py` | Grund |
|---|---|
| Nach jedem `run(…)` sind die Pfade aus `forbid` wieder wie im Original, und Links, die aus `NEW` hinausführen, sind weg | gestarteter Code darf sie nicht für `eval.py` verstellen |
| Zeiten mit `run(…).seconds` messen | zählt nur das Programm, nicht das Aufräumen danach |
| Der Agent liest `eval.py`, `holdout/` sieht er nicht | was er nicht wissen soll, gehört nach `holdout/`. Liegt das Paket im Projekt, muss `holdout/` von Git ignoriert sein |

Submodule bleiben für Agents und Eval leer. Dateien mit Git-Filter (LFS) sehen sie so, wie Git sie speichert, bei LFS also nur den Platzhalter. `start` sagt beides. Was `.gitignore` abdeckt, zählt nicht zum Ergebnis; steht so etwas an, sagt es die Runde. In einem Ordner ohne Git hat `.gitignore` keine Wirkung.
