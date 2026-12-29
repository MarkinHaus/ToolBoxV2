# Isaa-UI: Agent sehen und steuern – Specs

Auftrag des Owners: drei Fehler beheben, Priorität 1 vollständig, dazu Pause/Fortsetzen, „Weiter“ nach dem Schrittlimit, Steering, Live-Zustand, einzelnen Sub-Agent stoppen, Grund des Notiz-Gates, Engine-Einstellungen.

## Entscheidungen

| | Entscheidung | Warum |
|---|---|---|
| E1 | Frames mit `_sub_agent_id` kommen nicht in den Chat. Sie werden weder gespeichert noch gesendet und beenden nie den Lauf des Chats | sonst vermischen sich Texte; der Verlauf steht ohnehin auf der Platte |
| E2 | Der Browser fragt **eine** Stelle ab: `GET /api/chats/{id}/live`, alle 1,5 s | eine Quelle für Leiste und Aktivität |
| E3 | Rollback: Lauf beenden, Dateien über das VFS-Änderungsprotokoll zurücknehmen, Verlauf der Sitzung aus den verbleibenden Chat-Frames neu aufbauen, Einträge des Langzeitgedächtnisses ab diesem Durchgang entfernen | der Agent weiß danach genau das, was man sieht; der Verlauf klappt auch nach einem Neustart |
| E4 | Steering geht ohne Umweg über ein Modell in eine Warteschlange des Laufs und wird am Anfang des nächsten Schritts eingefügt | direkt in den Verlauf geschrieben, könnte es zwischen Tool-Aufruf und Antwort landen, das lehnen Anbieter ab |
| E5 | War der Lauf schneller fertig als der Hinweis, wird der Hinweis zur nächsten Nachricht | nichts geht verloren |
| E9 | Sub-Agents lassen sich nur fortsetzen, solange der Prozess lebt, und nicht nach einem Rollback vor ihren Start | ihr Kontext liegt im Arbeitsspeicher |
| E10 | Ein Hinweis vor einem Abbruch geht mit der nächsten Nachricht mit | er steht sichtbar im Chat |
| E6 | Pause gilt ab dem nächsten Schritt | so arbeitet die Engine; die UI zeigt „pausiert nach diesem Schritt“ |
| E7 | Python liefert Daten und kurze Codes, Texte entstehen im Browser mit `T` (`i18n.js`), deutsch und englisch | Regel 15 |
| E8 | Notizen: anzeigen, Klick öffnet den vorhandenen Datei-Editor. Quelle bleibt das VFS | |

## Schnittstelle

Fehler: HTTP-Status + `{"error": "<code oder text>"}`. Zeiten: Sekunden seit 1970 (float) oder `null`.

### `GET /api/chats/{chat_id}/live?load=0|1`

Baut den Agenten nur bei `load=1`; sonst nur, was schon geladen ist (dann `loaded: false`, leere Listen; Sub-Agents kommen auch dann von der Platte).

```json
{
  "running": true, "loaded": true,
  "resumable": null,
  "live": {"phase": "tool", "tool": "vfs_read", "thought": "…", "status_msg": "…", "plan": "…",
           "iteration": 4, "max_iterations": 30, "tokens_used": 1200, "tokens_max": 100000, "context_pct": 1.2,
           "skills": ["…"], "persona": "default", "started_at": 1.0, "pausing": false, "steering_waiting": 1},
  "notes": [{"path": "/notes/coding-isaa", "name": "coding-isaa", "done": 3, "total": 7,
             "items": [{"text": "…", "done": true}], "findings": "…", "open": "…",
             "active": "…", "next": "…", "files": {"checklist": "/notes/…/checklist.md", "findings": "…", "open": "…"}}],
  "sub_agents": [{"id": "sub_1a2b", "task": "…", "status": "running", "runtime": "v3", "iterations_used": 3,
                  "max_iterations": 120, "tokens_used": 900, "token_budget": 64000, "started_at": 1.0, "completed_at": null,
                  "narrator_msg": "…", "reason": "", "resumable": false, "files_written": ["…"], "output_dir": "…"}],
  "sub_agents_total": 1
}
```

`live` ist `null`, wenn nichts läuft. `phase`: `start` · `thinking` · `writing` · `tool` · `saving`.
`resumable`: `null` oder `{"run_id": "…", "reason": "paused"|"max_iterations"|"error", "iteration": 12}`. `error`: der Lauf brach mit einem Fehler ab; der Fehler steht als Frame `error` im Chat. Kam die Pause erst während der letzten Antwort, ist der Lauf fertig.
Status eines Sub-Agents: `pending` · `running` · `completed` · `failed` · `max_iterations` · `paused` · `lost` (lief, als der Prozess endete).
`sub_agents`: laufende zuerst, dann die neuesten, höchstens 300; `sub_agents_total` zählt alle.
`notes`: neueste zuerst. `active`/`next` stammen aus den Zeilen `ACTIVE:`/`NEXT:` am Ende von `findings.md`.

### Sub-Agents

| | |
|---|---|
| `GET /api/chats/{id}/sub_agents/{sub_id}?after=0` | alle Felder oben + `result`, `summary` (Markdown), `events` (Zeilen aus `history.jsonl` ab Nummer `after`, höchstens 200, bei `after=0` die letzten 200), `next_after` |
| `POST …/{sub_id}/stop` | `{"ok": true}` · 409, wenn er nicht läuft |
| `POST …/{sub_id}/resume` | Body `{"iterations": 20, "context": ""}` · 409, wenn nicht fortsetzbar |

`events`: `{"step": 3, "type": "task"|"text"|"tool_call"|"tool_result"|"error"|"warning", "content"|"name"|"args"|"result"|"message": …}`

### Jobs

`GET /api/jobs` → Liste; je Job: `job_id, name, agent_name, query, status, trigger, trigger_label, next_run_at, last_run_at, last_result, run_count, fail_count, timeout_seconds, session_id, is_running, live` (`live`: `null` oder `{iteration, last_thought, context_pct, tool_calls, started_at}`)

| | |
|---|---|
| `POST /api/jobs` | Body `name, agent_name, query, trigger_type, interval_seconds, at_datetime, cron_expression, timeout_seconds` → `{"ok", "job_id"}`, sonst 400 |
| `POST /api/jobs/{job_id}/{action}` | `pause` · `resume` · `fire` |
| `DELETE /api/jobs/{job_id}` | |

Fehlercodes: 400 `name_required` · `agent_required` · `query_required` · `unknown_agent` · `invalid_timeout` · `unknown_trigger_type` · `invalid_interval` · `invalid_cron` · `cron_unavailable` · `invalid_datetime` · `datetime_in_past` · `invalid_watch_job_id` · `invalid_watch_path`; 404 `no_such_job`; 409 `not_active` · `not_paused` · `already_running` · `scheduler_stopped`; 503 `no_scheduler`. `at_datetime` ohne Zeitzone gilt als UTC.

icli und UI teilen sich `jobs.json`: Zeit- und Systemauslöser feuert nur der Prozess, der `jobs.json.tick.lock` hält; endet er, übernimmt der andere. In der UI startet der Planer mit der ersten geöffneten Seite. `jobs.live.json` gehört allen Prozessen: Jeder Eintrag trägt die `pid`, Einträge beendeter Prozesse zählen nicht. Ein Job, der woanders läuft, startet nicht noch einmal (`already_running`). Scheitert der Modellaufruf, ist `last_result` = `failed`.

`GET /api/running`: `kind` ist `chat` oder `job`; `started_at` ist immer eine Zahl.

### Einstellungen

`GET /api/settings/engine` → `{"fields": [{"name", "type": "bool"|"int"|"str", "value", "default", "choices": null|[…], "env", "env_value": null|"…", "takes_effect": "now"|"restart"}]}`
`value` = Wert im Manifest. Ist `env_value` gesetzt, gewinnt die Umgebung.
`PUT /api/settings/engine` Body `{"sub_agent_engine": "page"}` → dieselbe Antwort wie GET; 400 bei unbekanntem Feld oder falschem Wert, dann wird nichts geschrieben. 409 `remote_manifest` · `manifest_invalid`.

### WebSocket, neue `op`

| op | Wirkung |
|---|---|
| `pause` | gibt es schon; der Server sendet danach `{"type":"pausing"}` (nicht gespeichert) |
| `resume` | setzt den pausierten oder am Schrittlimit beendeten Lauf fort. Frame `{"type":"resumed"}`. Nicht möglich: `{"type":"notice","code":"not_resumable"}` |
| `steer` `{text}` | Lauf aktiv: Frame `{"type":"steering","text":…}`. Kein Lauf: wie `send` |
| `send` während eines Laufs | wirkt wie `steer` |

### Neue Frames

| Frame | gespeichert | |
|---|---|---|
| `steering` | ja | Hinweis des Nutzers an den laufenden Agenten, `text` |
| `resumed` | ja | derselbe Durchgang geht weiter, `reason` = `paused`/`max_iterations` |
| `warning` mit `reason: "notes_gate"` | ja | `message`, `open_items: […]`: Antwort zurückgehalten, weil diese Punkte offen sind |
| `rollback_done` | nein | dazu `files_reverted` (Zahl oder `null` = nicht möglich, z. B. nach Neustart), `files_failed: […]`, `memory: true\|false` |
| `notice` | nein | `code` |

## Oberfläche

| Bereich | Datei | Inhalt |
|---|---|---|
| Aktivität `#activity`, rechts neben dem Chat | `activity.js`, `activity.css` | Aufgaben, Notizen, Sub-Agents, Jobs. Am Rechner bei offenem Chat standardmäßig offen, Zustand wird gemerkt. Schmal (< 1100 px): liegt über dem Chat, standardmäßig zu |
| Laufleiste `#run-bar`, über der Eingabe | `app.js` | Phase, aktueller Gedanke, Schritt x/y, Füllstand des Kontexts; nach Pause/Schrittlimit Grund und „Weiter“ |
| Eingabe | `app.js` | läuft der Agent: Senden bleibt sichtbar und schickt einen Hinweis; daneben Pause und Abbrechen |
| Einstellungen | `sidebar.js` | Engine-Einstellungen |

Verbindung zwischen den Dateien: `app.js` fragt `/live` ab und ruft `Store.emit('live', data)`. `activity.js` hört darauf. `ISAA.Sidebar.openVfsFile(path)` öffnet den Editor. Regler: `ISAA.App.refreshLive()` fragt sofort ab, `ISAA.App.refreshLive(true)` mit `load=1`.
