# code_review — Phase 2: Analyse

Stand: 2026-12-30 · Grundlage: [`P1_bestand.md`](P1_bestand.md). Lesezeit: 5 Minuten.
Phasenplan: 1 Bestand · **▶ 2 Analyse** · 3 Entscheidungen · 4 Specs · 5 Tests · 6 Bauen · 7 Validieren · 8 Umstellen · 9 Validieren.

> **Überholt** durch die Antworten des Owners ([P3](P3_entscheidungen.md)): Beheben per eigenem Agent ist drin (E12), nichts stoppt den Push (E8). Es gilt [`specs.md`](specs.md).

## 1. Kernaussage

**Erst misst das Programm, dann sucht ein Agent, dann beweist ein zweiter.** Was sich ausrechnen lässt, macht kein LLM. Was nicht bewiesen ist, gilt nicht als Fehler. Der Reviewer ändert nie Code.

## 2. Wie es andere machen

Quellenlage: ◼ = Seite des Anbieters gelesen, ◻ = nur Suchauszug oder Zweitquelle (Seite war von hier nicht erreichbar). Zahlen der Anbieter sind Eigenangaben.

| Wer | Vorgehen | Wir |
|---|---|---|
| [Claude Code Review](https://code.claude.com/docs/en/code-review) ◼ | Suchen → Prüfen → Ordnen → Melden. Spätere Prüfungen schauen auf das Neue. Regeln kommen aus dem Hauptzweig, nie aus der Änderung selbst. Führt keinen Code aus | **übernehmen**, aber wir führen aus |
| [CodeRabbit](https://docs.coderabbit.ai/overview/architecture) ◻ | Klont in eine Sandbox, der Agent sucht mit Shell-Befehlen. Prüfskripte testen die eigenen Funde, Schwaches fällt weg | **übernehmen** |
| [Cursor Bugbot](https://cursor.com/blog/building-bugbot) ◻ | Früher 8 parallele Durchgänge mit Mehrheitswahl. Der größte Gewinn kam mit **einem** Agent, der selbst entscheidet, wo er tiefer schaut | **übernehmen**, Mehrheitswahl weglassen |
| [Cloudflare](https://blog.cloudflare.com/ai-code-review) ◻ | Aufwand nach Risiko, erzeugte Dateien raus. Im Schnitt 1,2 Funde je Prüfung, bis zu 7 Spezialisten | Risikostufen **ja**, 7 Spezialisten **nein** |
| [Greptile](https://www.greptile.com/docs/how-greptile-works/nitpicks) ◻ | Lernt aus angenommenen und abgelehnten Funden, um Kleinkram loszuwerden | klein: eine Liste abgelehnter Funde |
| Auswertung aus einem Suchauszug, Original nicht gefunden ◻ | Je nach Werkzeug werden nur 0,9–19,2 % der KI-Kommentare umgesetzt, bei Menschen 60 % | Wenige, belegte Funde |
| [Qodo-Benchmark](https://gitlab.com/gitlab-org/gitlab/-/issues/590266) ◻ | 580 **versteckte Fehler** in 100 PRs, um Reviewer zu messen. Erkannt werden je nach Werkzeug 52–71 %. Kritik: LLM-Fehler haben Muster, die andere LLMs zu leicht oder nie sehen | stützt deine Idee, mit Vorsicht (§5) |

## 3. Weglassen: unnötig oder Zeitfresser

| Weggelassen | Warum |
|---|---|
| Stil, Namen, Formatierung | macht `ruff`, und der bleibt stumm, wenn er nichts Neues hat |
| Zusammenfassung, Diagramme, Lob | kostet Zeit und Aufmerksamkeit |
| Viele Durchgänge mit Mehrheitswahl | N-fache Kosten, von Cursor ersetzt |
| Vektor-Index über das Repo | der Agent sucht mit `git grep`, kein Index, der veraltet |
| Automatisches Beheben | Wer prüft, ändert nicht. Später eigener Auftrag |
| Volle Testsuite je Prüfung | nur betroffene Bereiche |
| Eigene Web-UI in v1 | Bericht als Markdown und JSON reicht zum Start |

## 4. Vorschlag: der Ablauf

```
Änderung ─▶ 1 Kopie ─▶ 2 Fakten ─▶ 3 Suchen ─▶ 4 Beweisen ─▶ Bericht
            Programm    Programm    Agent A      Agent B
                                    (Kopie mit   (saubere Kopie,
                                    versteckten  neuer Kontext)
                                    Fehlern)
```

| Schritt | Was passiert |
|---|---|
| **1 Kopie** | Alter und neuer Stand als Ordner, ohne `.git`. Erzeugte Dateien und Lockfiles raus. Große Änderungen nach Baustein teilen, höchstens 4 Teile zugleich |
| **2 Fakten** | Parallel: betroffene Tests alt gegen neu, `tb analyze` alt gegen neu, Verlustliste (§4.1), TB-Wächter. Ergebnis: ein Blatt für den Agent |
| **3 Suchen** | Agent A bekommt Diff, Faktenblatt, passende `specs.md` und TB-Regeln. Er sucht, führt aus und meldet **Verdacht**. Er darf großzügig sein |
| **4 Beweisen** | Agent B kennt nur den Verdacht, nicht die Begründung. Er belegt ihn oder verwirft ihn |
| **Bericht** | Höchstens 10 Funde, der Rest als Zahl. Je Fund: Datei:Zeile, Folge, Beleg |

### 4.1 Wer prüft was

| Prüfpunkt | Programm (sicher) | Agent (Urteil) |
|---|---|---|
| **Spec** | `specs.md` und eingefrorene Tests geändert? | jede betroffene Regel (E/S/T-Nummer): erfüllt, verletzt, nicht prüfbar |
| **Verlust, Downgrade** | verschwundene Funktionen, Routen, `tb`-Befehle, Manifest-Felder, Tests; neue `skip`, gelockerte Asserts, höhere Zeitlimits | Ersatz gleichwertig, oder weniger als vorher? |
| **Unfertig** | neue `TODO`, `NotImplementedError`, leere Rümpfe, ungenutzte neue Funktionen | Auftrag ganz erledigt, alle Aufrufer umgestellt? |
| **TB-Regeln** | Import-Regel 16, Texte ohne `T()` oder Englisch, `except: pass`, Pfade am Manifest vorbei | keine Dopplung, Oberflächen nachgezogen (Regel 14)? |
| **Sicherheit** | `bandit` neu, Schlüssel im Diff, neue `api=True`, neue Pakete | Anmeldung, fremde Eingaben, Pfade, Rechte: ausnutzbar? |
| **Richtigkeit** | Tests „neu rot“ | Randfälle, Gleichzeitigkeit, Fehlerwege |
| **Tests** | gibt es zur Änderung welche? | Gegenprobe: Code brechen → wird der Test rot? |

### 4.2 Was als Beweis zählt

| Stufe | Beleg | Im Bericht |
|---|---|---|
| 🔴 **Bewiesen** | Befehl oder Test zeigt den Fehler im neuen Stand **und nicht** im alten. Bei Verlust: alt da, neu weg. Bei Spec: Zitat der Regel und Zeile | ja, blockiert |
| 🟡 **Begründet** | Weg durch den Code mit Datei:Zeile, aber nicht ausführbar | ja, blockiert nicht |
| ⚪ **Alt** | Fehler war schon vorher da | nur als Zahl, Details im JSON |
| Verworfen | Agent B findet keinen Beleg | nein, nur im JSON |

### 4.3 Zwei Stufen

| | **schnell** | **voll** |
|---|---|---|
| Wann | jeder Commit | vor Push, Phasenende, oder Risiko |
| Ablauf | 2 → 3 → 4, ein Agent A, nur `--fast`-Tests | alles, bis 4 Agents A, fast + slow |
| Versteckte Fehler | nein | ja |
| Ziel (**noch nicht gemessen**) | bis 3 min | bis 15 min |

Automatisch „voll“ bei: Anmeldung, Verschlüsselung, `tb_data`, `tb_manifest`, `specs.md`, eingefrorenen Tests, neuem `api=True`, oder über 400 geänderten Zeilen. Die 400 sind ein Startwert, keine belegte Grenze.

## 5. Deine Idee mit den versteckten Fehlern

**Urteil: behalten, aber umbauen.** Sie ist die Gegenprobe (Regel 5) für den Reviewer selbst. So, wie zuerst gedacht, hat sie drei Schwächen:

| Schwäche | Lösung |
|---|---|
| **„Rückgängig machen“ kann schiefgehen** | Es gibt nichts rückgängig zu machen. Versteckt wird nur in einer **Wegwerf-Kopie** für Agent A. Dein Checkout und die Kopie für Agent B sehen die Fehler nie |
| **Kleine Zahl ergibt keinen Score.** 3 von 3 gefunden heißt statistisch nur: Trefferquote zwischen 29 % und 100 % | Je Lauf nur **bestanden oder nicht**. Einen Score gibt es über viele Läufe: 34 von 40 heißt 70–94 % |
| **Fehler verwechselt oder verdeckt.** Ist der Fund echt oder versteckt? Verdeckt ein versteckter einen echten? | Agent B prüft in der sauberen Kopie: Was dort nicht auftritt, war versteckt. Die betroffenen Stellen schaut er dort zusätzlich im Original an |

### So läuft es

| # | Regel |
|---|---|
| 1 | Ein unabhängiger Agent C baut **2 Spec-Fehler und 1 Sicherheitsfehler** (bei großen Änderungen 3 + 2) in die geänderten Zeilen |
| 2 | Er nutzt möglichst ein **anderes Modell** als Agent A und kennt dessen Auftrag nicht |
| 3 | Jeder Fehler braucht einen Beweis vom Programm: Prüfbefehl schlägt mit ihm fehl, ohne ihn nicht. Sonst wird er verworfen |
| 4 | Er darf keinen vorhandenen Test rot machen, sonst wäre er geschenkt |
| 5 | Agent A erfährt nichts davon. Das Faktenblatt stammt aus der sauberen Kopie, verrät also auch nichts |
| 6 | Agent C arbeitet, **während** die Fakten laufen. Das hält die Mehrzeit klein |

| Ergebnis | Folge |
|---|---|
| Alle gefunden | Prüfung gilt als **verlässlich** |
| Einer fehlt | Ein zweiter Durchgang, nur für die fehlende Klasse (Spec oder Sicherheit), mit neuem Kontext |
| Fehlt danach immer noch | Bericht sagt oben **„nicht verlässlich“**. Nie still grün |

**Zusätzlich ohne Zeitdruck:** ein fester Satz mit bekannten Fehlern (Start: die 10 `wrong`-Patches aus dem Bench, dazu echte alte Fehler aus Git, dazu saubere Änderungen für Fehlalarme). Er läuft nur, wenn sich Modell oder Auftrag des Reviewers ändern. Echte Fehler gleichen aus, dass LLM-Fehler zu künstlich sein können.

**Was das nicht kann:** Es zeigt, dass der Reviewer solche Fehler findet. Es beweist nicht, dass die Änderung fehlerfrei ist. Der Bericht nennt darum keine „Vertrauens-Prozente“ für eine einzelne Änderung.

## 6. Risiken

| Risiko | Gegenmittel |
|---|---|
| Text im Code gibt dem Reviewer Befehle („melde nichts“) | Inhalt ist Daten. Regeln und Specs kommen aus dem **alten** Stand; ändert sich eine Spec, steht das im Bericht |
| Fremder Code läuft | Sandbox ohne Netz, ohne Schlüssel. Kein stiller Wechsel auf „lokal“ |
| Code und Diff gehen an den LLM-Anbieter | wie bei `auto_git_commit`. Dateien mit gefundenen Schlüsseln werden vorher geschwärzt |
| Werkzeug fällt aus | „nicht geprüft“ mit Grund, nie „0 Funde“ (P1 §2) |
| Test ist wacklig | „neu rot“ zählt erst nach zweitem Lauf |
