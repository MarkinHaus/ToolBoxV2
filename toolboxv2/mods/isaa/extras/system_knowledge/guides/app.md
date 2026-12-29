# Create a web app

A web app is a folder `TB_HOME/apps/<name>/` with `app.py`. It runs inside the open UI at `/apps/<name>/`: no own port, no restart.

1. `create_app(name, title)` makes a small one that works. An existing one: `tb_search("<name>", "app")`.
2. `vfs_mount("<folder create_app named>", "/<name>")`, then change `app.py` and `static/` with `vfs_shell`:

```python
from pathlib import Path
from toolboxv2.tb_web import FastTB

HERE = Path(__file__).parent
app = FastTB("My notes")                          # has to be called app
app.mount_static("/static", str(HERE / "static"))

@app.get("/")                                      # start page, required
def index():
    return (HERE / "static" / "index.html").read_text(encoding="utf-8")

@app.post("/api/notes/{day}")                      # path, query and JSON values by name
async def add(day: str, text: str):
    return {"day": day, "text": text}
```

3. `publish_app(name)`. It loads the app and calls every GET page without parameters, first in a process of its own. Fix what it reports, call it again. A broken version never replaces the running one.
4. Give the user the link it returns, not the code.

| Topic | Rule |
|---|---|
| Addresses in pages | without a leading `/`: `fetch('api/notes')`, `static/app.js`. `/api/notes` would leave the app |
| WebSocket | `@app.websocket("/ws/live")` on a class with `on_connect`, `on_message`, `on_disconnect`; in the page `new WebSocket(new URL('ws/live', location.href).href.replace('http', 'ws'))` |
| Stream | `@app.sse("/events")` on an async generator; `new EventSource('events')` |
| More files | `from . import helper` for `helper.py` beside `app.py` |
| ToolBox functions | `from toolboxv2 import get_app`, then `await get_app().a_run_any(("Mod", "fn"), get_results=True, kwargs_={…})` |
| Keep data | `toolboxv2.tb_data` or files below `data_root()` from `toolboxv2.tb_manifest`; never in the app folder |
| Long work | more than 15 s: `@app.background("name")` and `app.runs.start("name")` |
| Start | no `app.serve()`, no code that waits while loading |
| Who | only this machine; the app has the rights of the UI process, so no foreign code |
| Texts for people | in the language of the user |
