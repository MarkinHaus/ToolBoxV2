# OODA 1 — Ist-Analyse: isaa bench

Stand: `5d46d98`. Code: `toolboxv2/mods/isaa/base/bench`. Gemessen mit echter App, echtem Agent und Ersatz-LLM über HTTP
(Prozessgrenze). Echte Anbieter waren aus der Umgebung nicht erreichbar.

**Kernbefund:** Die vorhandenen Bench-Tests sind grün, der Bench ist trotzdem kaputt. Kein Test ging durch
Adapter, Judge, CLI, Multirun oder Dashboard.

## 1. Befunde

| # | Befund | Beleg | Folge |
|---|---|---|---|
| B1 | `RowModelAdapter` importiert `litellm`; das Paket ist keine Abhängigkeit mehr | `Error: ModuleNotFoundError: No module named 'litellm'` | Row-Modell läuft nie |
| B2 | Eine Fehler-Antwort wird bewertet wie eine echte | Modell ohne eine einzige Antwort: **33 %** (`not_contains` ist erfüllt) | Ranglisten falsch |
| B3 | `python -m …base.bench` aus dem Readme startet nicht, `__main__.py` fehlt | `is a package and cannot be directly executed` | Dokumentierte CLI tot |
| B4 | `_active_executions[-1]` auf einem `dict` → `KeyError`, verschluckt | `tool_calls` immer `[]`, obwohl ein Tool lief | Alle Honesty-Checks falsch rot |
| B5 | Tokens im Streaming immer 0 | row/agent zählen, stream: `tok 0 0` | Kostenvergleich falsch |
| B6 | Judge: ein Modell, ein Versuch, nur reines JSON. ```` ```json ````, `true` und HTTP 401 → übersprungen | 3 von 4 Antwortformen fallen aus | Judge „fällt aus“ |
| B7 | Übersprungene Judge-Checks verschwinden aus dem Nenner, niemand kann sie nachholen | 1/1 statt 1/2 offen → **100 %** | Vergleich unfair: Modelle haben verschiedene Nenner |
| B8 | Kalibrierung: `return profile` steht in der Schleife | Profil enthält nur `tutorial` | extended/phd nie geprüft |
| B9 | Kalibrierung zeigt nur richtige Antworten | Judge, der immer `true` sagt → 100 % | Kalibrierung beweist nichts |
| B10 | Kein Unterschied zwischen „Judge falsch“ und „Judge nicht erreichbar“ | 401 → `disqualified`, Genauigkeit 0.0 | falsche Diagnose |
| B11 | `Report.load` verliert alle Ergebnisse | Score 1.0 → 0.0, 0 Ergebnisse | Nachbewerten unmöglich |
| B12 | Doppelte Task-IDs (`logic-calc-001`, `logic-chain-001`) | `list` zeigt sie zweimal | Vergleich pro Task mischt Fragen |
| B13 | `seed` wird angenommen und ignoriert; `a_accomplish` (MAKERAdapter) gibt es nicht | `git grep` | leere Versprechen |
| B14 | Dashboard zählt übersprungene Checks als Fehler, Modellnamen landen ungeschützt in `onclick` | `dashboard.py` | Anzeige ≠ Score, HTML-Injektion |
| B16 | Agent-Läufe setzen das Bench-Modell auf den echten Agenten `self`; `a_run`/`a_stream` speichern ihn danach (`checkpoint_manager.py:380`) | Code gelesen | Bench verstellt den Agenten des Nutzers |
| B17 | Rate-Limiter darf im Agent-Lauf still auf ein anderes Modell wechseln | `enable_model_fallback=True` ist Default | Gemessen wird evtl. ein fremdes Modell |
| B15 | Page-Engine nicht wählbar, keine externen Harnesse, keine Web-UI | — | fehlt laut Auftrag |

## 2. Auftrag des Owners

| # | Wunsch |
|---|---|
| A1 | Bench läuft wieder, über den neuen LLM-Router |
| A2 | Ziele: Row, FlowAgent-Streaming, Page-Engine; optional pi und Hermes |
| A3 | Judge funktioniert zuerst; Rückfall und Kalibrierung über das Speed-Modell (`BLITZMODEL`) |
| A4 | Fällt der Judge aus: Bewertung von Hand in der UI, für alle Modelle, fair |
| A5 | Web-UI mit FastTB: starten, Status live, Berichte herunterladen |
| A6 | Zwei Prompts: (1) lokal → Task-Map, (2) Websuche + echte Benchmarks → neue Fragen |
| A7 | Tests nach `testing_guide.md`, bestehende aktualisieren |

## 3. Gefunden, nicht geändert (außerhalb des Auftrags)

| # | Fund |
|---|---|
| F1 | `smart_embed() got an unexpected keyword argument 'api_base'` im Agent-Lauf |
| F3 | `stream_options` fehlt in `ProviderAdapter.ALLOWED_PARAMS`: Anbieter, die Usage im Stream nur auf Anfrage senden, liefern 0 Tokens (Ursache von B5, liegt im Router) |
| F2 | `calculate_llm_cost` rechnet mit Pauschalpreis statt Modellpreis: Agent-Kosten sind nur Schätzungen |

## 4. Entscheidungen

| # | Frage | Entscheidung (Owner) |
|---|---|---|
| E1 | Gates | Specs, Tests und Bauen gesammelt freigegeben, ein Commit pro Schritt |
| E2 | Judge fällt aus | Check bleibt **offen**, zählt nicht mit, Score ist **vorläufig**. Bewertung von Hand blind und für alle Modelle der Frage |
| E3 | Web-UI | Eigene FastTB-App, nur `127.0.0.1` |
