# FastTB

FastAPI-like routing on [`tb_web`](index.md): HTTP, WebSocket, SSE, static files and background runs in one app.

## Quick start

```python
# my_app.py
from toolboxv2.tb_web import FastTB

app = FastTB(title="MyService")

@app.get("/hello/{name}")
async def open_hello(name: str):        # name starts with open: public
    return {"message": f"Hello {name}"}

@app.post("/items")
def create_item(request, session, title: str, price: float = 0.0):
    return 201, {"title": title, "price": price, "user": session.user_name}

if __name__ == "__main__":
    app.serve(host="127.0.0.1", port=8000)
```

`python my_app.py` serves everything on one port and also runs the background tasks. On a server: `tb workers start --app my_app:app`.

## Parameters

Filled by name, in this order:

| Source | Match |
|---|---|
| request, session | named `request` / `session`, or type `ParsedRequest` / `SessionData` |
| path | `{name}` in the route |
| query, JSON body, form | field of the same name |
| default | Python default; without one the call fails with 500 |

Path, query and form values are converted to `int`, `float` or `bool` as annotated. JSON fields arrive as they are.

## Answers

| Return | Response |
|---|---|
| `dict`, `list` | JSON |
| `str` starting with `<` | HTML |
| `bytes` | binary |
| `(status, body)`, `(status, headers, body)` | as given |
| `Result` | like a mod function |

Errors show their text only to localhost and admins. Everybody else gets a number that is in the log.

## Login

| Setting | Effect |
|---|---|
| nothing | localhost, or function name starts with `open`; otherwise login |
| `@app.get("/x", auth=False)` / `auth=True` | public / always login |
| `app.auth = True` / `False` | the same for every route without its own setting |

## Slow work

A route has 15 s. Longer work belongs into a background run. It starts at once, survives the browser and, with `save()`, a crash of its worker:

```python
@app.background("report", parallel=2)       # on demand, ends by itself
async def report(run, topic):
    state = run.state or {"chapter": 0}     # after a crash or a pause: the last save()
    for n in range(state["chapter"], 5):
        ...
        await run.save({"chapter": n + 1})
        run.progress((n + 1) / 5, f"chapter {n + 1}")
    return "done"

@app.service("watcher")                     # 24/7, exactly one per TB_HOME, starts again after an error
async def watcher(run): ...

@app.post("/report")
async def start(topic: str):
    return {"id": app.runs.start("report", topic=topic).id}

@app.get("/report/{id}")
def look(id: str):
    run = app.runs.get(id)
    return {"status": run.status, "progress": run.progress, "result": run.result}
```

| Call | Meaning |
|---|---|
| `runs.start(name, **args)` | start; arguments are JSON |
| `runs.get(id)`, `runs.list(user=…)` | from any process, also after a restart |
| `await run.wait()`, `async for e in run.events()` | result; progress live |
| `run.status` | `wartet`, `läuft`, `pausiert`, `fertig`, `fehler`, `abgebrochen` |
| `run.cancel()`, `run.pause()`, `run.resume()` | a pause takes effect at the next `save()` |
| `runs.adopt(name, state, **args)` | hand running work over to a worker |

Use `await app.run_cpu(fn, *args)` for a short calculation that would block.

An isaa agent run works the same way: `toolboxv2/mods/isaa/agent_run.py`.

## WebSocket

```python
@app.websocket("/ws/openChat")
class Chat:
    async def on_connect(self, conn_id, session): ...
    async def on_message(self, payload, conn_id, session, request):
        return {"echo": payload}            # goes back to the sender
    async def on_disconnect(self, conn_id, session): ...
```

Messages of one connection arrive in order. `await app.ws_send(conn_id, data)` and `await app.ws_broadcast(channel, data)` also reach connections of other workers.

## SSE

```python
@app.sse("/ticks")
async def open_ticks():
    for i in range(10):
        yield {"event": "tick", "data": {"i": i}}
```

The generator ends when the browser closes.

## Files and pages

- `app.mount_static("/assets", "./assets")` serves a folder.
- `request.files["name"].save_to(path)` keeps an upload. Without it the file is gone after the answer.
- In development the page reloads on change. `app.hot_reload = False` turns it off, `app.watch("./templates")` adds folders.
- `app.mount_app(other, "prefix", source="name")` puts another app under this one.

## One port for several programs

If the port is taken, `serve()` decides:

| Situation | What happens |
|---|---|
| `standby=True` | waits and takes over when the owner ends |
| `module_path="my_mod.app"` | the owner loads this app as well |
| otherwise | next free port; `allow_specialist=False` raises instead |
