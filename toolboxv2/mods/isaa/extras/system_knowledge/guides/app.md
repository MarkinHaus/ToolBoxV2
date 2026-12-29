# Create a web app

A folder `TB_HOME/apps/<name>/` with `app.py`. It runs inside the open UI at `/apps/<name>/`: no own port, no restart.

1. `create_app(name, title)`. An existing one: `tb_search("<name>", "app")`.
2. `vfs_mount("<folder create_app named>", "/<name>")`, then change `app.py` and `static/` with `vfs_shell`:

```python
from pathlib import Path
from toolboxv2.tb_web import FastTB

HERE = Path(__file__).parent
app = FastTB("My notes")
app.mount_static("/static", str(HERE / "static"))

@app.get("/")
def index():
    return (HERE / "static" / "index.html").read_text(encoding="utf-8")

@app.post("/api/notes/{day}")
async def add(day: str, text: str):
    return {"day": day, "text": text}
```

3. `publish_app(name)` checks it and calls its GET pages. Fix what it reports, call it again after every change. A broken version never replaces the running one.
4. Give the user the link it returns.

| Topic | Rule |
|---|---|
| Addresses in pages | no leading `/`: `fetch('api/notes')`, `static/app.js` |
| WebSocket | `@app.websocket("/ws/live")` on a class with `on_message`; page: `new WebSocket(new URL('ws/live', location.href).href.replace('http', 'ws'))` |
| Stream | `@app.sse("/events")` on an async generator |
| More files | `from . import helper` |
| ToolBox | `await get_app().a_run_any(("Mod", "fn"), get_results=True, kwargs_={…})` |
| Data | `toolboxv2.tb_data` or `data_root()` of `toolboxv2.tb_manifest`, not the app folder |
| Over 15 s | `@app.background("name")`, `app.runs.start("name")` |
| Never | `app.serve()`, waiting while loading, foreign code: it has the rights of the UI |
