# ToolBoxV2 → FastTB → Minu — Unified Stack Documentation

## 1. System overview

ToolBoxV2 is a modular Python platform. Its web layer consists of three tiers that build on each other — each tier reuses the one below it, nothing is reimplemented.

```
┌────────────────────────────────────────────────────────────┐
│  Minu UI Framework                                         │
│  Reactive Python views → JSON → MinuRenderer.js            │
│  @minu.view("/dashboard") generates GET + POST + WS        │
├────────────────────────────────────────────────────────────┤
│  FastTB                                                     │
│  @app.get/post/put/delete/websocket decorators             │
│  Parameter injection · mount_static · Result.sse/stream    │
├────────────────────────────────────────────────────────────┤
│  tb_web worker                                              │
│  HTTP · WS · SSE on one port · sessions · auth · /api/*    │
└────────────────────────────────────────────────────────────┘
```

The routes of the app come first, then the built-in paths (`/auth/*`, `/health`, `/api/*`), then static files, then 404.

MinuBridge does not replace FastTB — it uses FastTB's decorator system to generate routes from MinuView classes, and uses the existing MinuRenderer.js from the TBJS bundle for client-side rendering.

---

## 2. Request lifecycle

```
browser ──▶ (nginx) ──▶ tb_web worker ──▶ route of the app ──▶ handler ──▶ answer
                                     └──▶ /auth, /health, /api, static file, 404
```

### Minu view lifecycle (HTML mode)

```
1. Browser navigates to /counter (via TBJS Router)
2. Router fetches /counter as AJAX
3. FastTB GET handler:
   - Creates MinuView instance
   - Registers in MinuSession
   - Calls view.to_dict() → JSON
   - Returns HTML fragment (not full page)
4. Router injects fragment into #MainContent
5. Inline <script> runs immediately (TBJS already loaded):
   - new MinuRenderer()._renderView(viewData) → DOM
   - Patches renderer._send to use HTTP POST
6. User clicks button:
   - MinuRenderer._bindEvent fires
   - _triggerEvent → patched _send
   - POST /counter/event {viewId, handler, data}
7. Server:
   - Finds view by viewId (searches all sessions)
   - Calls view.increment(event_data)
   - Returns {ok, patches, view}
8. Client:
   - _applyPatches for state changes
   - _renderView for full re-render
```

---

## 3. FastTB

### Route decorators

```python
from toolboxv2.tb_web import FastTB

app = FastTB(title="MyApp")

@app.get("/users/{user_id}")
async def get_user(user_id: int, verbose: bool = False):
    return {"id": user_id, "verbose": verbose}

@app.post("/items")
async def create_item(name: str, price: float = 0.0):
    return (201, {"name": name, "price": price})

@app.route("/echo", methods=["GET", "POST"])
async def echo(request: ParsedRequest):
    return {"method": request.method, "body": request.json_data}
```

### Parameter injection

The handler's signature is inspected. Parameters are resolved in this order:

| Priority | Source | Match rule |
|----------|--------|-----------|
| 1 | ParsedRequest | Named `request` or type-hinted `ParsedRequest` |
| 2 | SessionData | Named `session` or type-hinted `SessionData` |
| 3 | Path params | `{param}` in URL template |
| 4 | Query params | `?key=value` |
| 5 | JSON body | Fields in `request.json_data` |
| 6 | Form data | Fields in `request.form_data` |
| 7 | Default | Python default value |

`*args` and `**kwargs` are skipped. Types `int`, `float`, `bool` are auto-coerced from strings.

### Response formatting

Return whatever is natural — auto-converted:

| Return type | HTTP response |
|-------------|---------------|
| `dict` / `list` | JSON 200 |
| `None` | `{"status": "ok"}` 200 |
| `str` starting with `<` | HTML 200 |
| `str` (other) | `{"result": "..."}` 200 |
| `bytes` | octet-stream 200 |
| `(status, dict)` | JSON with custom status |
| `(status, headers, body)` | Full passthrough |
| `Result.sse(...)` | SSE stream |
| `Result.stream(...)` | Generic stream |

### Static file mounting

```python
app.mount_static("/dist", "/path/to/dist")
app.mount_static("/web", "/path/to/web")
```

Path traversal blocked via `os.path.normpath` + prefix check. Hashed filenames (`main-5d3f7ed2.js`) get `Cache-Control: immutable`.

### WebSocket handlers

```python
@app.websocket("/ws/echo")
class EchoHandler:
    async def on_connect(self, conn_id, session):
        return {"type": "connected"}

    async def on_message(self, payload, conn_id, session, request=None):
        return {"type": "echo", "message": payload.get("message")}

    async def on_disconnect(self, conn_id, session):
        pass
```

The same worker serves them, on the port of the page. `app.ws_send` and `app.ws_broadcast` also reach connections of other workers.

### SSE (Server-Sent Events)

```python
@app.get("/sse/clock")
async def clock(request: ParsedRequest):
    async def ticks():
        for i in range(30):
            yield {"event": "tick", "data": {"time": time.strftime("%H:%M:%S")}}
            await asyncio.sleep(1)

    return Result.sse(stream_generator=ticks())
```

Client:
```javascript
const es = new EventSource('/sse/clock');
es.addEventListener('tick', e => console.log(JSON.parse(e.data)));
es.addEventListener('stream_end', () => es.close());
```

`Result.sse()` wraps via `SSEGenerator.create_sse_stream()` — handles async/sync generators, lifecycle events (`stream_start`/`stream_end`), errors, cleanup functions.

---

## 4. MinuBridge

### View decorator

```python
from toolboxv2.mods.Minu.minu_bridge import MinuBridge
from toolboxv2.mods.Minu.core import MinuView, State, Column, Text, Button

app = FastTB(title="MyApp")
minu = MinuBridge(app)

@minu.view("/counter")
class CounterView(MinuView):
    count = State(0)

    def render(self):
        return Column(
            Text(str(self.count.value)),
            Button("+", on_click="increment"),
        )

    async def increment(self, event):
        self.count.value += 1
```

This registers:

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/counter` | Render view (HTML fragment or JSON) |
| POST | `/counter/event` | Event dispatch |
| WS | `/ws/counter` | Live updates (production only) |

### Auth-gated views

```python
@minu.view("/admin", require_auth=True)
class AdminPanel(MinuView):
    def render(self):
        return Text(f"Welcome {self.user.name}, level {self.user.level}")
```

Anonymous requests get 401. Authenticated users get `self.user` populated from SessionData.

### HTML output

The GET handler returns an **HTML fragment** (not a full page). This is critical — TBJS Router fetches it via AJAX and injects it into `#MainContent`. The fragment contains:

1. `<div id="minu-root"></div>` — mount target
2. `<script>` block that:
   - Stores the serialized view as `window.__MINU_BRIDGE__`
   - Creates `new TB.ui.MinuRenderer()` (already loaded by TBJS)
   - Calls `_renderView()` for initial render
   - Patches `_send()` to dispatch events via HTTP POST

No `<!DOCTYPE>`, no `<html>`, no `web_context()` — TBJS is already running in the parent page.

### Event dispatch

Without a WebSocket, events are dispatched via HTTP POST:

```
MinuRenderer._bindEvent        (unchanged — from MinuRenderer.js)
  → _triggerEvent              (unchanged)
    → _send                    (PATCHED to use fetch())
      → POST /counter/event
        {viewId, handler, data}
      ← {ok, patches, view}
        → _applyPatches()      (unchanged — from MinuRenderer.js)
        → _renderView()        (unchanged — full re-render)
```

Only `_send` is replaced (one method, transport layer). All rendering, event binding, patching, and component logic comes from the existing `MinuRenderer.js` — single source of truth.

With a WebSocket, `MinuRenderer.mount()` opens a WebSocket to `/ws/Minu/ui` and events flow over WS with live push. The HTTP POST path is the fallback.

## Styling: Automatic Paper CSS Injection

FastTB automatically injects the Paper design system (neo-brutalist style from
`nbpaper_style.md`) into any HTML response that doesn't already have TBJS loaded.

### How it works

When a handler returns raw HTML (string starting with `<`), FastTBHandler checks:

1. Does the HTML contain TBJS markers (`tbjs`, `TB.init`, `web_context`)? → **skip** (TBJS has its own styles)
2. Does the HTML already have substantial `<style>` content (>200 chars)? → **skip** (user styled it)
3. Neither → **inject** IBM Plex fonts + Paper CSS before `</head>`

This means unstyled HTML handlers look identical to the `/docs` page and
welcome screen — without any manual CSS work.

### Opting out

```python
app = FastTB(title="MyApp")
app.inject_style = False   # No auto-injection on any route
```

### Mixing styled and unstyled routes

Routes that use `get_app().web_context()` (Minu views, TBJS-powered pages)
are never affected — the injection detects TBJS and skips automatically.

```python
# Auto-styled (Paper CSS injected)
@app.get("/about")
async def about():
    return """<html><head><title>About</title></head>
    <body><div class="container">
        <h1>About Us</h1>
        <p>This gets Paper styling automatically.</p>
    </div></body></html>"""

# TBJS-styled (no injection — web_context detected)
@app.get("/dashboard")
async def dashboard():
    return get_app().web_context() + """
    <div id="app">TBJS handles styling here</div>
    """ + app.hot_reload_script()

# Self-styled (no injection — <style> block detected)
@app.get("/custom")
async def custom():
    return """<html><head><style>
        body { background: black; color: lime; font-family: monospace; }
    </style></head><body><h1>Custom</h1></body></html>"""
```

### Available CSS classes (Paper)

The injected CSS provides these classes matching `nbpaper_style.md`:

| Class | Usage |
|-------|-------|
| `.container` | Centered content column (max 740px) |
| `.card` | Bordered surface with offset shadow, hover lift |
| `.btn` | Neo-brutalist button (uppercase mono, offset shadow) |
| `.btn-primary` | Accent-colored button |
| `.badge` | Uppercase mono label |
| `.grid` | 2-column grid (stacks on mobile) |
| `.subtitle` | Uppercase mono secondary text |
| `.footer` | Top-ruled footer area |
| `code` | Inline code with ink border |
| `pre` | Code block with offset shadow |

All styles use CSS custom properties (`--ink`, `--paper-bg`, `--paper-surface`,
`--font-display`, `--font-body`) and support dark mode via
`prefers-color-scheme: dark` automatically.

---

## User system


The bridge wires `SessionData` → `request_data` → `MinuUser.from_request()` → `self.user`:

```python
@minu.view("/profile")
class Profile(MinuView):
    def render(self):
        if self.user.is_authenticated:
            return Column(
                Text(f"Name: {self.user.name}"),
                Text(f"UID: {self.user.uid}"),
            )
        return Text("Not logged in")

    async def on_mount(self):
        user = await self.ensure_user()
        if user.is_authenticated:
            data = await user.get_mod_data("Profile")
```

### Shared sections (multiplayer)

```python
@minu.view("/game")
class GameView(MinuView):
    players = State([])

    async def on_mount(self):
        self.game = await self.join_shared("lobby")
        if self.game:
            self.players.value = self.game.get("players", [])
            self.game.on_change("players", self._sync)

    def _sync(self, change):
        self.players.value = self.game.get("players", [])

    async def join(self, event):
        await self.game.append("players", {
            "id": self.user.uid, "name": self.user.name
        }, author_id=self.user.uid)
```

---

## 5. Running

```python
# myapp.py
app = FastTB(title="MyApp")
minu = MinuBridge(app)
# ... register views ...

if __name__ == "__main__":
    app.serve(host="127.0.0.1", port=8000)
```

On a server: `tb workers start --app myapp:app`. More in `docs/runtime/`.

---

## 6. File layout

| Path | What |
|---|---|
| `tb_web/` | FastTB, worker, sessions (`specs.md`) |
| `mods/Minu/minu_bridge.py` | `@minu.view()`, event dispatch |
| `mods/Minu/saved.py` | view state in tb_data |
| `mods/Minu/core.py`, `user.py`, `shared.py` | views and components, user, shared sections |
| `tb_web/tbjs/src/ui/components/Minu/MinuRenderer.js` | the one renderer |

---

## 7. Key design decisions

**No second renderer.** MinuRenderer.js is the single source of truth for all component rendering. The bridge patches only `_send()` (transport layer) — all rendering, event binding, and patching logic is reused unchanged.

**Fragment, not full page.** The GET handler returns an HTML fragment that TBJS Router injects into `#MainContent`. No `<!DOCTYPE>`, no `web_context()`. This prevents double-rendering when the Router re-fetches the URL.

**State outside the process.** Views are found by session in tb_data. A view of somebody else is never handed out.

---

## 8. Tests

`tb --test web` covers `tb_web/tests` and `mods/Minu/tests`.
