# OODA 1 – Analyse und Designvorschlag: isaa loop

Stand: `ee87732`. Vorbild: [karpathy/autoresearch](https://github.com/karpathy/autoresearch). Beantwortet; es gilt [`specs.md`](specs.md). B1, B3, B4 (Port, CPU/RAM), B6 sind behoben.

**Kern:** Ein Agent ändert Code, ein festes `eval.py` misst, nur Verbesserungen werden committet. Wir ergänzen: ein Agent, der
Aufgabe und Eval mit dir baut, eine echte Sandbox, mehrere Agents mit dosiertem Austausch, CLI und Web-UI.

## 1. Auftrag (deine Skizze)

| # | Wunsch |
|---|---|
| A1 | Generator: Ziel → Rückfragen → präzise `agenttask.md` und `eval.py` |
| A2 | Ausführung: Agents isoliert in der Sandbox, mit Websuche, Vision, UI-Tests |
| A3 | Utils: Agent-Halter und Loop-Manager |
| A4 | Eval liefert pass/fail **und** Score nach Metriken. Arbeit im Worktree, Commit nur wenn besser |
| A5 | Modi: `single`, `parallel` (n Agents, Austausch nur an einen Teil) |
| A6 | Zuschaltbar für beide: Agent ist Orchestrator mit Sub-Agents, gemeinsam oder unabhängig |
| A7 | CLI und Web-UI (FastTB) |

## 2. Was es schon gibt

| Baustein | Ort | Nutzen |
|---|---|---|
| AIO-Sandbox: Shell, Python, Browser, Screenshot | `isaa/base/patch/sandbox_backend.py` | A2, mit Änderungen (§3) |
| `look_at` (Vision), Websuche | `flow_agent.py`, `extras/web_helper` | A2 |
| Sub-Agents V3 mit Token-Budget und Resume | `base/Agent/sub_agent.py` | A6 |
| Läufe mit Pause, Resume, Absturz-Rückkehr, Live-Events | `tb_web/runs.py` | A3, eine Quelle für CLI und Web |
| Web-UI-Muster | `base/bench/webapp` | A7 |
| `GitWorktree` | `CodingAgent/coder.py` | **nicht** geeignet (B5) |

## 3. Befunde, die das Design bestimmen

Belege: „ausgeführt“ = die Klasse einzeln laufen lassen, „gelesen“ = Quelltext. Docker-Daemon lief hier nicht, die Sandbox selbst ist also **ungetestet**.

| # | Befund | Beleg | Folge für uns |
|---|---|---|---|
| B1 | `SandboxPolicy.from_env()` erlaubt immer **jeden** Host-Pfad: `[…].extend(…)` ergibt `None` = „alles“, auch wenn `TB_SANDBOX_IMPORT_DIRS` gesetzt ist | ausgeführt | Agent kann Host-Dateien (z. B. `.env`) in die Sandbox holen |
| B2 | Ein normaler FlowAgent hat Werkzeuge auf dem **Host**: lokaler Code (`WITH_CODE_TOOLS`, Default an), `fs_copy_*`, `vfs_mount`, `web_shell` | gelesen | Loop-Agents brauchen eine feste Erlaubnisliste, sonst ist die Sandbox Dekoration |
| B3 | Alle Container teilen `/work/global` schreibbar | gelesen | „Unabhängige“ Agents wären es nicht |
| B4 | Container ohne CPU-/RAM-Limit, ohne Netzsperre, Port auf allen Schnittstellen (`-p port:8080`) ohne Token | gelesen | n Agents bremsen sich aus (Scores verfälscht), Sandbox im LAN erreichbar |
| B5 | Zwei `GitWorktree` im selben Repo bekommen **denselben** Ordner (`.coder_worktree.json`); `apply_back` mergt ins Original | ausgeführt / gelesen | eigene, kleine Git-Schicht |
| B6 | Portwahl, `containers.json` und Screenshot-Namen (Sekunde) sind bei Parallelstart nicht sicher | gelesen | Start nacheinander, eigene Namen |
| B7 | Agent-Kosten sind ein Pauschalpreis | gelesen, Bench F2 | Budget in Tokens und Zeit, nicht in Euro |
| B8 | `agent-sandbox` steht in keiner Abhängigkeitsliste | gesucht | Vorprüfung mit klarer Meldung |
| B9 | Ein Sub-Agent hat eine eigene Session, also einen eigenen Ordner `/work/<session>` | gelesen | „gemeinsam“ muss den Ordner ausdrücklich teilen |

## 4. Vorschlag: Aufbau

```
Ziel ──► 1 Generator ──► Loop-Paket ──► 2 Loop-Manager ──► Branch mit bestem Stand + Protokoll
             ▲ Dialog      (Freigabe)       │
             └── du                         ├─ Agent-Halter 1 … n : eigener Container, eigener Worktree
                                            └─ Eval-Runner        : eigener, frischer Container
```

| Teil | Aufgabe |
|---|---|
| `generator` | Dialog, schreibt das Paket, **prüft das Eval** (§5) |
| `holder` | ein Agent: FlowAgent (nie `self`), Container, Worktree, Erlaubnisliste, Token-Budget |
| `manager` | Runden, Annahme, Austausch, Stopp, Wiederaufnahme |
| `evalrun`, `gitwork` | Eval ausführen; Worktree, Commit, Zurücksetzen |
| `cli`, `web` | beide nur Ansicht und Steuerung derselben Läufe |

**Loop-Paket** (ein Ordner, versionierbar):

| Datei | Inhalt | Agent darf |
|---|---|---|
| `agenttask.md` | Ziel, änderbare Pfade, Verbote, Ideen, Hinweise zu früheren Versuchen | lesen |
| `eval.py` | Messung | lesen, nie ändern |
| `env.yaml` | Image, Setup, CPU/RAM/GPU, Netz, Zeitlimits, Seeds | lesen |
| `holdout/` (optional) | verborgene Prüffälle | **nicht** sehen |

**Regeln**

- Das Modell läuft auf dem Host, nur die Werkzeuge im Container. So kommt kein API-Schlüssel in die Sandbox.
- `.git` bleibt auf dem Host. Der Agent kann nicht selbst committen; das macht nur der Manager nach dem Eval.
- Dein Branch bleibt unberührt. Ergebnis ist `loop/<name>/best`, Übernahme per Klick oder Befehl.
- UI-Tests laufen im Browser der Sandbox, `look_at` bekommt den Screenshot. Vom Host kommt nur die Websuche.

## 5. Vorschlag: Eval

```json
{"pass": true, "score": 0.873, "metrics": {"accuracy": 0.91, "ms": 42}, "notes": "3 Fälle falsch"}
```

| Punkt | Regel |
|---|---|
| Annahme | `pass` **und** Score besser als der eigene bisherige Stand um mindestens `min_delta` |
| `min_delta` | Das Eval läuft zuerst mehrmals auf dem Ausgangsstand. Aus der Streuung entsteht der Vorschlag. Sonst „gewinnt“ bei vielen Versuchen irgendwann der Zufall |
| Neuer Gesamt-Bester | wird einmal nachgemessen, bevor er verteilt wird |
| Schutz vor Schummeln | Eval in frischem Container ohne Netz. Kandidaten-Code läuft als Unterprozess mit anderem Nutzer, das Ergebnis geht in eine Datei, die er nicht schreiben kann. Änderungen außerhalb der erlaubten Pfade → verworfen |
| Absturz, Zeitlimit | `fail` mit Grund. Der Agent bekommt das Ende des Logs |
| Selbsttest vor dem Start | Ausgangsstand läuft durch, kaputter Stand fällt durch, absichtlich schlechterer Stand bekommt weniger Punkte |

## 6. Vorschlag: Modi

**Runde** = jeder Agent macht einen Versuch im Zeitlimit → Eval → behalten oder verwerfen → Austausch.

**Austausch bei n Agents:** Bester `B`; `floor(n/2)` der anderen bekommen seinen Commit, der Rest erfährt nichts davon.

| Runde | Bester | Bekommen ihn | Bleiben unabhängig |
|---|---|---|---|
| 1 | Agent 1 (+5 %) | 2, 3 | 4 |
| 2 | Agent 4 | 1, 2 | 3 |
| 3 | Agent 3 | 4, 1 | 2 |

| Punkt | Regel |
|---|---|
| Wer bekommt? | zuerst, wer am längsten nichts verbessert hat; bei Gleichstand Zufall mit Seed (wiederholbar) |
| Eigener Stand bleibt | Der fremde Stand liegt zusätzlich, nur lesbar, unter `peers/best/` (Dateien, Diff, Score, Notiz). Der eigene Worktree ändert sich nicht |
| Was tut er damit? | übernehmen, Teile einbauen oder ignorieren. Reines Übernehmen heißt im Protokoll `adopted`, nicht „Verbesserung“ |
| Kein neuer Bester | kein Austausch |
| n = 2 | Austausch nur jede zweite Runde, sonst gäbe es keine Unabhängigkeit |

**Team-Schalter (für beide Modi):** Der Agent bekommt Sub-Agents. `shared` = alle im selben Ordner, der Orchestrator teilt Dateien
zu. `isolated` = jeder in einer Kopie, der Orchestrator wählt aus. Bewertet wird immer nur sein Gesamtergebnis, das Token-Budget gilt für alle zusammen.

**Stopp:** Ziel-Score, Rundenzahl, Zeit, Tokens, oder k Runden ohne Verbesserung – was zuerst kommt.

**Protokoll:** `results.jsonl` je Versuch: Runde, Agent, Commit, Score, Metriken, Status (`keep` `discard` `crash` `adopted`), Idee, Tokens, Dauer.

**Oberflächen**

| CLI | Web-UI (`127.0.0.1`, deutsch und englisch) |
|---|---|
| `new` `check` `start` `status` `pause` `resume` `stop` `apply` | Dialog mit dem Generator, Score-Verlauf je Agent, Austausch-Baum, Live-Log, Diff, Screenshots, Übernehmen |

## 7. Fragen an dich

| # | Frage | Empfehlung | Alternative |
|---|---|---|---|
| Q1 | Wofür zuerst? | beliebiges Git-Repo mit `eval.py`, erster Test: kleine Python-Optimierung auf CPU | gleich ML-Training mit GPU |
| Q2 | Fremden Stand wie geben? | als `peers/best/`, Agent entscheidet | automatisch per `git merge` in den eigenen Stand |
| Q3 | Runden im Gleichschritt? | ja: fair und nachvollziehbar, Zeitlimit gegen Trödler | jeder läuft frei, Austausch bei jedem neuen Besten |
| Q4 | Darf der Agent `eval.py` lesen? | ja, dazu optional `holdout/`, das er nicht sieht | Eval ganz verborgen, er sieht nur Score und Notizen |
| Q5 | Netz in der Agent-Sandbox? | an, abschaltbar; im Eval immer aus | nur Paketquellen |
| Q6 | B1, B3, B4, B6 beheben? | ja, vorab als eigener Commit in `sandbox_backend.py`: hilft allen isaa-Agents | nur eigene Variante für den Loop |
| Q7 | Name und Ort? | eigener Mod `toolboxv2/mods/IsaaLoop`, startet isaa selbst | Teil von isaa: `isaa/extras/loop` |
| Q8 | Reihenfolge? | S1 Sandbox + `single` + CLI → S2 Generator → S3 `parallel` → S4 Web-UI → S5 Team | Web-UI früher |

## 8. Nicht enthalten

Mehrere Rechner, Kosten in Euro, Commits oder Merges in deinen Branch ohne deine Freigabe.
