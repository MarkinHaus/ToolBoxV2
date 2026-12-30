# Specs: isaa bench (OODA 2)

> **v2:** §1–§4, §7 und S24 sind durch die [Specs v2](v2/specs.md) ersetzt: kein Judge, Aufgaben in einer Sandbox.

> **Source of Truth.** Entscheidungen E1–E3: [`OODA1_analyse.md`](OODA1_analyse.md) §4. Stand: freigegeben (E1).

## 1. Ziele (Adapter)

| Name | Testet | Tool-Aufrufe sichtbar |
|---|---|---|
| `row` | Modell direkt über `CompletionRouter`, ohne litellm | nein |
| `agent` | FlowAgent `a_run`, V3-Engine | ja |
| `stream` | FlowAgent `a_stream`, V3-Engine | ja |
| `page` | FlowAgent `a_stream`, Page-Engine | ja |
| `pi`, `hermes`, eigene | externes Programm (§6) | je nach Ausgabeformat |

- S1 Unbekannter Adapter oder Modell ohne nativen Router-Adapter: klare Meldung, kein stiller Wechsel auf litellm.
- S2 Es wird nie still ein anderes Modell gemessen: Modell-Fallback ist in jedem Bench-Lauf aus.
- S3 Jeder Auftrag läuft im eigenen Prozess. Agent-Adapter bekommen ein frisches `TB_HOME` im Lauf-Ordner; der Agent des Nutzers bleibt unberührt.
- S4 Aufgaben mit Tool-Checks laufen nicht auf Adaptern, die keine Tool-Aufrufe melden.
- S5 Kosten und Tokens nur, wenn der Anbieter sie meldet. Unbekannt = `—`, nie geschätzt (Agent-Kosten: `—`, FlowAgent kennt nur einen Pauschalpreis, F2).

## 2. Bewertung

| # | Regel |
|---|---|
| S6 | Technischer Fehler (Timeout, HTTP, Absturz, leere Antwort) → Aufgabe 0 Punkte, `error` gesetzt, Judge wird nicht gefragt |
| S7 | Check-Zustände: `passed`, `failed`, `open` (= Judge ausgefallen) |
| S8 | `open` zählt nicht mit; Bericht hat `provisional: true` und `open_checks: n` |
| S9 | Laden und Speichern eines Berichts verliert nichts. Antworten werden vollständig gespeichert |
| S10 | Doppelte Task-IDs brechen den Lauf mit beiden Dateinamen ab |

## 3. Judge

| # | Regel |
|---|---|
| S11 | Kette: `BENCH_JUDGE_MODEL` (optional) → `BLITZMODEL` (Speed) → `FASTMODEL` → `COMPLEXMODEL`, ohne Doppelte. Direkt über den Router |
| S12 | Je Modell zwei Versuche: mit JSON-Schema, dann ohne |
| S13 | Gelesen wird JSON (auch im Code-Block, auch nach `<think>`) oder ein einzelnes Wort true/false/yes/no/ja/nein. Alles andere ist **keine** Antwort und wird nie geraten |
| S14 | Jeder Check nennt, wer entschieden hat: `judge:<modell>`, `human` |
| S15 | Vor dem Lauf wird der Judge mit einer richtigen und einer falschen Antwort geprüft; Ergebnis im Bericht (`judge.ok`) |
| S16 | Kalibrierung: über alle Stufen, mit richtigen **und** falschen Antworten, über das Speed-Modell. Nicht erreichbar ≠ disqualifiziert |
| S17 | Ein disqualifiziertes Modell wird in der Kette übersprungen |

**Rückfall bei Rate-Limit und Ausfall** (Owner-Auftrag nach OODA 5)

| # | Regel |
|---|---|
| S28 | Der Wechsel zum nächsten Judge läuft über das Fallback-System von isaa (`IntelligentRateLimiter`), eingeschaltet nur für den Judge. Gemessene Modelle wechseln nie (S2) |
| S29 | Ans Ende der Kette (S11) kommen die Fallbacks, die isaa für diese Modelle kennt: aus icli, sonst die mitgelieferten. `BENCH_JUDGE_MODEL` nimmt mehrere Modelle mit Komma |
| S30 | Ein Modell im Limit wird nicht wieder gefragt, solange ein freies da ist. Sind alle gesperrt, wartet der Judge höchstens 60 s, sonst bleibt der Check offen |
| S31 | Jedes Ersatz-Modell besteht S15, bevor es zum ersten Mal urteilt |
| S32 | Offene Checks lassen sich nach dem Lauf vom Judge nachholen: je Frage oder alle, in der Web-UI und mit `bench judge`. Urteile von Hand bleiben |

## 4. Bewertung von Hand

| # | Regel |
|---|---|
| S18 | Ist ein Judge-Check bei **einem** Modell offen, werden die Antworten **aller** Modelle zu dieser Frage vorgelegt |
| S19 | Blind: Antwort A, B, C in gemischter Reihenfolge. Die API liefert keine Modellnamen |
| S20 | Das Urteil des Menschen ersetzt das des Judge; der alte Wert bleibt als `llm_verdict` stehen. Rücknahme möglich |
| S21 | Geht in der Web-UI (gespeichert) und im heruntergeladenen `dashboard.html` (Export als `reviews.json`, Übernahme mit `bench review`) |

## 5. Web-UI (E3)

Start: `python -m toolboxv2.mods.isaa.base.bench ui [--port 8791]` oder `tb -c isaa benchUI`.

| # | Regel |
|---|---|
| S22 | Lauf starten (Modelle, Adapter, Suite), Status live, abbrechen, bewerten, Bericht als JSON/HTML/ZIP laden |
| S23 | Bindet an `127.0.0.1`. Fremder `Host` oder `Origin` → 403 |
| S24 | Befehle externer Programme kommen nur aus Dateien, nie aus dem Browser |
| S25 | Zustand auf der Platte: Nach Neustart der UI sind Läufe noch da; ein toter Prozess heißt „fehlgeschlagen“, nicht „läuft“ |
| S33 | Vergleich aus zwei oder mehr Berichten, auch aus verschiedenen Läufen. Gewertet werden nur gemeinsame Aufgaben; dasselbe Modell aus zwei Läufen bleibt unterscheidbar |

Ablage: `tb_manifest.paths.data_root()/isaa_bench/{runs,tasks,harness.yaml,judge_profile.json}`.

## 6. Externe Programme

`harness.yaml` überschreibt oder ergänzt `pi` und `hermes`:

```yaml
mein_tool:
  command: ["mein_tool", "--model", "{model}", "--ask", "{prompt}"]
  output: text        # text | pi-json
```

Platzhalter: `{model}` (voll), `{provider}`, `{model_name}` (ohne Anbieter), `{prompt}`. Ohne Shell, je Aufgabe ein leerer Arbeitsordner,
bei Timeout stirbt der ganze Prozessbaum. Exit ≠ 0 → technischer Fehler (S6).

## 7. Neue Fragen (A6)

| Teil | Prompt | Eingabe → Ausgabe |
|---|---|---|
| 1 | `prompts/01_task_map.md`, lokal | eigene Arbeitsspuren → `task_map.yaml` (Scopes mit Gewicht, ohne private Inhalte) |
| 2 | `prompts/02_fragen_bauen.md`, mit Websuche | `task_map.yaml` + echte Benchmarks → Aufgaben-YAML mit `source` |

- S26 `bench validate --task-dir X` prüft: YAML, doppelte IDs, unbekannte Checks, fehlende Parameter, und ob `ground_truth` die eigenen Checks besteht. Fehler → Exit 1.
- S27 Die Beispiele in den Prompts bestehen `bench validate`.
