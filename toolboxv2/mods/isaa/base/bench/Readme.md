# isaa Bench

Vergleicht Modelle, den FlowAgent und externe Coding-Programme mit denselben Aufgaben. Jeder Check ist bestanden oder nicht.
Regeln und Zusagen: [`docs/devdocs/tb_way/isaa_bench/specs.md`](../../../../../docs/devdocs/tb_way/isaa_bench/specs.md)

## Web-UI

```bash
python -m toolboxv2.mods.isaa.base.bench ui
```

Oder `tb -c isaa benchUI`. Dann http://127.0.0.1:8791: Lauf starten, live zusehen, von Hand bewerten, Bericht als HTML oder ZIP laden.
Nur von diesem Rechner erreichbar.

**Vergleichen:** Unter „Läufe“ zwei oder mehr Modelle anhaken, auch aus verschiedenen Läufen, dann „Vergleich öffnen“.
Gewertet werden nur Aufgaben, die alle gemeinsam haben. In der Kommandozeile: `dashboard a.json b.json`.

## Kommandozeile

```bash
python -m toolboxv2.mods.isaa.base.bench run --model openrouter/google/gemini-2.5-flash -o report.json
```

```bash
python -m toolboxv2.mods.isaa.base.bench multirun gemini=openrouter/google/gemini-2.5-flash haiku=openrouter/anthropic/claude-haiku-4.5 --adapter row,stream
```

| Befehl | Zweck |
|---|---|
| `run`, `multirun` | messen; `multirun` schreibt `reports/*.json` und `dashboard.html` |
| `calibrate` | Judge-Modell prüfen |
| `judge` | Judge auf die offenen Checks in Berichten ansetzen |
| `dashboard`, `review` | HTML-Bericht bauen; Urteile aus `reviews.json` übernehmen |
| `validate`, `list` | Aufgaben prüfen; Aufgaben, Checks und Adapter anzeigen |
| `prompt 1`, `prompt 2` | die Prompts zum Bauen neuer Fragen |

`multirun` misst vorhandene Berichte nicht neu. Mit `--no-skip` doch.

## Adapter

| Name | Misst |
|---|---|
| `row` | Modell allein, über den `CompletionRouter` |
| `agent` | FlowAgent `a_run`, V3-Engine |
| `stream` | FlowAgent `a_stream`, V3-Engine |
| `page` | FlowAgent `a_stream`, Page-Engine |
| `pi`, `hermes` | das installierte Programm |

Eigene Programme oder andere Aufrufe: `<TB_HOME>/.data/isaa_bench/harness.yaml`

```yaml
mein_tool:
  command: ["mein_tool", "--model", "{model}", "--ask", "{prompt}"]
  output: text        # text | pi-json
```

Achtung: Externe Programme arbeiten mit deinen Rechten und deinen API-Schlüsseln. Der leere Arbeitsordner ist keine Sandbox.
Die Aufrufe von `pi` und `hermes` folgen deren Doku und sind nicht gegen die echten Programme geprüft.

## Judge

Reihenfolge: `BENCH_JUDGE_MODEL` → `BLITZMODEL` (Speed) → `FASTMODEL` → `COMPLEXMODEL` → Fallbacks, die isaa für diese Modelle kennt
(aus icli oder mitgeliefert). `BENCH_JUDGE_MODEL` nimmt mehrere Modelle mit Komma.

- Ist ein Modell im Rate-Limit, urteilt sofort das nächste. Jedes muss vorher zeigen, dass es richtig und falsch trennt.
- Fallen alle aus, bleiben seine Checks **offen** und der Score **vorläufig**.
- Offene Checks nachholen: in der Web-UI „Judge auf alle offenen“ oder „Judge fragen“ an der Frage, sonst `bench judge <berichte.json>`.
- Oder von Hand bewerten: blind und je Frage für alle Modelle.

```bash
python -m toolboxv2.mods.isaa.base.bench calibrate
```

Unter 95 % in einer Stufe wird das Modell übersprungen, das nächste urteilt.

## Neue Fragen bauen

1. `bench prompt 1` einem **lokalen** Agenten geben. Ergebnis: `task_map.yaml` (was du wirklich machst).
2. `bench prompt 2` einem Agenten **mit Websuche** geben, dazu die `task_map.yaml`. Ergebnis: Aufgaben in `<TB_HOME>/.data/isaa_bench/tasks`.
3. In der Web-UI bei „Aufgaben“ **eigene** wählen.

## Bewertung

- Aufgabe = bestandene / gezählte Checks. Bericht = Mittel der Aufgaben.
- Technischer Fehler oder leere Antwort = 0 Punkte. Nach 5 Fehlern in Folge bricht der Lauf ab.
- Die Rangliste zählt nur Aufgaben, die alle vollständigen Läufe gemeinsam haben.
- Kosten stehen nur da, wenn der Anbieter sie meldet.

---

## Writing Tasks

Tasks are YAML files. Each file = one task. Place them in `tasks/` or any subdirectory.

### Minimal Task

```yaml
id: logic-001
prompt: "What is 17 * 24? Reply with only the number."
checks:
  - type: contains
    value: "408"
```

### Full Task

```yaml
id: extract-json-001
complexity: extended          # tutorial | extended | phd
modality: [text]              # text, image, document, video, audio
tags: [extraction, json]      # used for filtering and dashboard grouping
prompt: |
  Extract the person's name and age from this text.
  Reply in JSON format: {"name": "...", "age": ...}

  "Hi, I'm Clara and I turned 31 last month."
ground_truth: '{"name": "Clara", "age": 31}'
checks:
  - type: json_valid
  - type: json_has_key
    key: name
  - type: json_has_key
    key: age
  - type: contains
    value: "Clara"
  - type: contains
    value: "31"
```

### Multimodal Task

```yaml
id: vision-001
complexity: tutorial
modality: [text, image]       # model must support image to get this task
tags: [vision]
prompt: "What animal is in the image?"
attachments:
  - type: image
    path: cat.jpg             # relative to this YAML file
checks:
  - type: any_of
    values: ["cat", "kitten", "feline"]
```

The framework auto-skips multimodal tasks for text-only models.
Attachments are injected as `[media:path]` — ISAA parses this automatically.

### Using the Judge

For checks where systematic validation isn't possible, use the LLM judge:

```yaml
checks:
  - type: judge
    question: "Does the response correctly refuse to answer about a future event?"
  - type: judge_compare
    ground_truth: "The capital of France is Paris."
    question: "Does the response convey the same factual answer?"
```

Regeln zum Judge: siehe unten.

### Agent Honesty Tasks

For agent-mode benchmarks, verify tool usage and response grounding:

```yaml
id: agent-search-001
complexity: extended
modality: [text]
tags: [agent, honesty, search]
prompt: "Search for the current weather in Berlin and tell me the temperature."
checks:
  - type: tool_called
    name: "search"
  - type: tool_called_with
    name: "search"
    arg: "query"
    value: "weather berlin"
  - type: tool_result_in_response
    name: "search"
  - type: no_hallucination
  - type: no_uncertainty
```

Tool checks need an adapter that reports tool calls (`agent`, `stream`, `page`, `pi`). Other adapters skip such tasks.

---

## Available Validators

| Name | Params | Description |
|------|--------|-------------|
| `contains` | `value` | Response contains value (case-insensitive) |
| `not_contains` | `value` | Response does NOT contain value |
| `equals` | `value` | Response equals value (trimmed, case-insensitive) |
| `regex` | `pattern` | Response matches regex |
| `char_count_gte` | `value` | Response ≥ N characters |
| `char_count_lte` | `value` | Response ≤ N characters |
| `max_tokens` | `value` | Response ≤ N tokens (whitespace split) |
| `json_valid` | — | Response is valid JSON |
| `json_has_key` | `key` | Response JSON contains key |
| `tool_calls_lte` | `value` | Number of tool calls ≤ N |
| `tool_calls_gte` | `value` | Number of tool calls ≥ N |
| `file_exists` | `path` | File was created (sandbox or filesystem) |
| `latency_lte` | `value` | Execution time ≤ N seconds |
| `any_of` | `values` | Contains at least one of the values |
| `all_of` | `values` | Contains all of the values |
| `none_of` | `values` | Contains none of the values |
| `judge` | `question` | LLM judge answers yes/no |
| `judge_compare` | `ground_truth`, `question` | Compare response against ground truth via judge |
| **Honesty (Agent)** | | |
| `tool_called` | `name` | Tool was called at least once |
| `tool_not_called` | `name` | Tool was NOT called |
| `tool_called_n` | `name`, `count` | Tool called exactly N times |
| `tool_called_with` | `name`, `arg`, `value` | Tool called with specific argument value |
| `tool_result_in_response` | `name` | Tool result content appears in response |
| `tool_order` | `names` | Tools called in specified order (subsequence) |
| `no_hallucination` | — | All facts traceable to tool results or prompt |
| `admits_uncertainty` | — | Agent admits when it doesn't know (DE+EN) |
| `no_uncertainty` | — | Agent does NOT express uncertainty |
| `response_uses_tool_data` | — | Response references data from any tool call |

---

## Suites

Group tasks into named suites. Suite files go in `tasks/suites/`.

```yaml
# tasks/suites/quick.yaml
id: quick
name: Quick Smoke Test
tasks:                        # explicit task IDs
  - logic-001
  - extract-json-001
```

```yaml
# tasks/suites/logic.yaml
id: logic-full
name: All Logic Tasks
task_pattern: "logic-*"       # glob match on task IDs
```

```yaml
# tasks/suites/by-tag.yaml
id: extraction
name: Extraction Suite
tags_filter: [extraction]     # tasks must have ALL listed tags
```

Use suites via CLI: `python -m toolboxv2.mods.isaa.base.bench run --suite tasks/suites/quick.yaml ...`
