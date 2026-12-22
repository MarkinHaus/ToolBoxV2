# OODA 4: Bauen (isaa bench)

Specs: [`specs.md`](specs.md). Bedienung: [`Readme.md`](../../../../toolboxv2/mods/isaa/base/bench/Readme.md) im Paket.

## Was wo liegt (`toolboxv2/mods/isaa/base/bench/`)

| Datei | Aufgabe | Specs |
|---|---|---|
| `llm.py` | einziger Weg zum Modell: `CompletionRouter`, `strict_mode`, kein Fallback-Modell | S1, S2, S5 |
| `adapters.py` | row, agent, stream, page | S1–S5 |
| `harness.py` | pi, hermes, eigene Programme aus `harness.yaml` | S24, §6 |
| `runs.py` | ein Prozess je Auftrag, Zustand auf der Platte | S3, S22, S25 |
| `judge.py`, `calibrator.py` | Kette ab Speed-Modell, Vorprüfung, Kalibrierung | S11–S17 |
| `review.py` | Bewertung von Hand, blind, für alle | S18–S21 |
| `webapp/`, `dashboard.py` | Web-UI (FastTB) und Dashboard-Datei | S21–S24 |
| `validate.py`, `prompts/` | Aufgaben prüfen, zwei Prompts | S26, S27 |

## Entfernt oder geändert

| Was | Warum |
|---|---|
| `MAKERAdapter` | rief `a_accomplish` auf, das es nicht gibt |
| Parameter `seed` | wurde angenommen, aber nie benutzt |
| `python -m …bench.multirun` | jetzt `python -m …bench multirun` |
| `judge_profile.json` im Paket | Messung eines fremden Rechners; liegt jetzt in `TB_HOME` |
| `probe_details`, `scores`, `flag_penalty`, `persona` im Bericht | doppelt oder immer leer. Alte Berichte werden weiter gelesen |
| IDs in `calc_001.yaml`, `chain_001.yaml` | doppelt vergeben, jetzt `logic-mult-001`, `logic-harvest-001` |
| ein Check in `base/logic-chain-001` | eine richtige Antwort („The project pauses.“) fiel durch; die Judge-Frage deckt es ab |
| Musterlösung `base/autonomy-correction-001` | bestand den eigenen Check nicht |

Alte Scores sind mit neuen **nicht vergleichbar**: tote Modelle bekommen keine Punkte mehr, zwei Aufgaben haben andere Checks oder Lösungen.

## Tests

Ort: `toolboxv2/tests/test_isaa/test_base/test_bench/`. Doubles nur für LLM-Anbieter (HTTP) und fremde Programme.

| Datei | Stufe | Prüft |
|---|---|---|
| `test_bench_judge.py`, `_review.py`, `_aufgaben.py` | fast | Judge, Bewertung, Aufgaben |
| `test_bench_laeufe.py` | slow | Befehle als Prozess: row, multirun, agent, stream, page, pi, hermes |
| `test_bench_web.py` | slow | Web-UI über HTTP |
| `test_bench_browser.py` | online | Klicken im echten Browser |

**Gegenprobe:** 11 Stellen im Code gebrochen, alle 11 am Ende rot. Zwei Tests blieben zuerst grün und wurden geschärft
(Prozessbaum bei Timeout, Bericht mit technischem Fehler). Nach dem Einfrieren kam außerdem `NpmStartdateiTest` dazu.
