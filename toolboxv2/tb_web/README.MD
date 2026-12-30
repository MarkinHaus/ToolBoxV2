# tb_web

Bringt die ToolBox in den Browser: **ein** Worker für HTTP, WS und SSE, darauf **FastTB** für eigene Apps, dazu bg-Worker für alles, was lange dauert. Source of Truth: [`specs.md`](md/specs.md).

## Eine App

```python
from toolboxv2.tb_web import FastTB

app = FastTB("Wetter")

@app.get("/stadt/{name}")
def stadt(name: str, tage: int = 3):        # Pfad, Query, JSON oder Formular
    return {"stadt": name, "tage": tage}

@app.sse("/live")
async def live():
    yield {"grad": 21}

@app.websocket("/ws/chat/{raum}")
class Chat:
    async def on_message(self, payload, conn_id, session, request):
        return {"echo": payload, "raum": session["params"]["raum"]}

app.serve(port=8000)
```

**Wer darf hinein?** Ohne Angabe: jeder von localhost, aus dem Netz nur angemeldete Nutzer. Öffentlich wird eine Route mit `auth=False` oder wenn der Name der Funktion mit `open` beginnt.

## Eine App in einer laufenden

`eltern.mount_app(app, "/apps/wetter", "wetter", contained=True, local_only=True)` hängt alles von `app` unter `/apps/wetter/` ein: Seiten, API, statische Dateien, WebSockets. Seiten brauchen dafür Adressen ohne `/` am Anfang. Ein zweiter Aufruf ersetzt die alte Fassung in einem Schritt. `local_only` antwortet nur dem eigenen Rechner. Ohne `contained` wandert wie bisher nur `/` unter den Präfix.

Eigene Apps in `TB_HOME/apps/<name>/app.py` prüft und veröffentlicht `tb_core/localUI/own_apps.py`.

## Lange Aufgaben

```python
@app.background("bericht")                   # läuft im bg-Worker, lokal im selben Prozess
async def bericht(run, thema):
    kapitel = run.state or 0                 # nach Absturz oder Pause: letzter Stand
    while kapitel < 5:
        ...
        kapitel += 1
        await run.save(kapitel)
        run.progress(kapitel / 5, f"Kapitel {kapitel}")
    return "fertig"

@app.service("waechter")                     # 24/7, genau einmal, startet nach einem Absturz neu
async def waechter(run): ...

@app.post("/bericht")
async def neu(thema):
    run = await app.runs.start("bericht", thema=thema)
    return {"id": run.id}
```

| Aus jedem Prozess | |
|---|---|
| `app.runs.get(id)` | `status`, `progress`, `text`, `state`, `result`, `error`, `user` |
| `async for e in run.events()` | erst der Stand, dann live |
| `await run.wait(timeout)` | Ergebnis oder Fehler |
| `run.cancel()`, `pause()`, `resume()` | Pause wirkt beim nächsten `save()` |
| `app.runs.adopt("bericht", stand, thema=…)` | laufende Arbeit abgeben |

Ohne FastTB-App, etwa in einem Mod: `tb_web.runs.register("bericht", bericht)`.

## Auf dem Server

```bash
python -m toolboxv2.tb_web web meinmodul:app --port 5000
```

```bash
python -m toolboxv2.tb_web bg meinmodul:app
```

Mehrere davon gleichzeitig sind normal: Sitzungen, Schlüssel und Läufe liegen in tb_data, Rundrufe gehen über tb_com. `tb_web.nginx` schreibt die passende nginx-Datei.

## Einstellungen (Manifest)

| Feld | Bedeutung |
|---|---|
| `mods.open_modules` | Mods ohne Anmeldung, nie `CloudM.*` |
| `mods.admin_modules` | nur für Admins, Vorgabe `ToolBox` |
| `mods.level_requirements` | `"Mod"` oder `"Mod.funktion"` → nötiges Level |
| `workers.background.min` / `max` / `keep_days` | Zahl der bg-Worker, Tage bis fertige Läufe verschwinden |
| `workers.http`, `nginx`, `auth.session` | wie bisher |

## Testen

```bash
tb --test web
```
