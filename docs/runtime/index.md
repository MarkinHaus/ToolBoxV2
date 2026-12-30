# Web Runtime (`tb_web`)

> **Location**: `toolboxv2/tb_web/` · **Source of truth**: `toolboxv2/tb_web/specs.md`

`tb_web` brings the ToolBox into the browser: **one** worker answers HTTP, WebSocket and SSE on one port. [FastTB](fasttb.md) sits on top for your own apps. Everything that takes long runs in background workers.

```
             local                                server
  python app.py / localUI            nginx (80/443, limits, headers)
            │                          │            │
      web + background            web worker 1 … web worker N     answer at once
       in one process                  │            │
            │                          └── tb_com ──┤             wake up, broadcast
            │                                       │
            │                          background worker 1 … M    long runs, services
            └──────────────── tb_data ──────────────┘             sessions, runs
```

| Where | Start | Who gets in |
|---|---|---|
| Local, one app | `app.serve(host="127.0.0.1", port=8000)` | localhost without login, the network only with login |
| Local UI | `tb local-ui` or `tb gui` | localhost |
| Server | `tb workers start` | login, except public routes |

## Server: `tb workers`

```bash
tb workers start                    # nginx config, web and background workers, localUI
tb workers start --app my_mod:app   # serve your own FastTB app instead of the main site
tb workers status
tb workers update                   # new code, one worker after the other, no outage
tb workers stop
tb workers live                     # dashboard /live (localhost or admin)
tb workers debug --app my_mod:app   # one app in the foreground, reloads on change
```

`restart` loads new code too, but the site is gone for a moment.

Start it in the folder of your app, or put that folder on `PYTHONPATH`.

For a public server: `app.environment: production` and `auth.session.cookie_secure: true` in the manifest, then `sudo certbot --nginx -d your.domain` for HTTPS. After `nginx-config --force` run certbot again.

| Process | Command | How many |
|---|---|---|
| web | `python -m toolboxv2.tb_web web <module>:<app>` | `workers.http[0].workers`, one port each |
| bg | `python -m toolboxv2.tb_web bg <module>:<app>` | between `workers.background.min` and `max`, by load |
| ui | `python -m toolboxv2.tb_core.localUI.desktop` | one answers on 8467, the others stand by |

Without nginx (`nginx.enabled: false`) there are no web workers for the main site: localUI answers and runs the background tasks itself. A crashed worker is replaced. All of them end with the manager.

nginx: `tb workers nginx-init` adds the include once, `nginx-config --force` rewrites the site file, `nginx-check` shows every path, `nginx-reload` tests and reloads.

## Settings (`tb-manifest.yaml`)

```yaml
workers:
  app: toolboxv2.tb_web.default_app:app   # what the workers serve
  http:
    - {host: 127.0.0.1, port: 8000, workers: 2, timeout: 30}
  background: {min: 1, max: 4, keep_days: 7}
nginx: {enabled: true, server_name: example.org, max_http_workers: 8}
mods:
  open_modules: []                        # public without login, never CloudM.*
  admin_modules: [ToolBox]
  level_requirements: {"MyMod.report": 2}
```

There is no `config.yaml` any more. `workers.websocket`, `nginx.max_ws_workers` and `services.zmq` are ignored with a hint in the log.

## Paths of a web worker

| Path | What |
|---|---|
| routes of the app | see [FastTB](fasttb.md); they come first |
| `/api/<Mod>/<function>` | function of a mod with `api=True` |
| `/sse/<Mod>/<function>` | the same as event stream |
| `/ws` | general connection, receives broadcasts |
| `/ws/<Mod>/<handler>` | WebSocket handler of a mod |
| `/auth/…`, `/health` | login, alive or not |
| `/live`, `/metrics` | localhost or admin only |

## Who may do what

- A function whose name starts with `open` is public. Everything else needs a login, `admin_modules` an admin.
- Behind nginx nobody counts as localhost.
- A client without cookies offers its token as WebSocket subprotocol: `["tb", "tb.token.<token>"]`. Tokens in the address are ignored.
- Requests that change something are refused when they come from a foreign page, over HTTP and WS.
- `tb workers` creates the secret for logins on first start and keeps it in `<TB_HOME>/.env`.

## Moving from `utils/workers`

| Before | Now |
|---|---|
| `utils.workers.fast_tb.FastTB` | `toolboxv2.tb_web.FastTB` |
| `FastTBHandler(app).as_wsgi_app(enable_ws=True)` + waitress | `app.serve(...)`; `as_wsgi_app()` stays, without WS |
| `server_worker.ParsedRequest`, `session.SessionData` | `tb_web.request`, `tb_web.session` |
| HTTP worker and WS worker, two ports | one worker, one port |
| ZeroMQ broker, `event_manager`, `ws_bridge` | `toolboxv2.tb_com`, nothing to start |
| `tb broker`, `tb session`, `tb ws_worker` | dropped; `tb http_worker` starts one web worker |
| nginx site from before | sends `/ws` to a dead port. Once: `tb workers nginx-config --force`, then certbot again if it had changed the file |
| `config.yaml` | `tb-manifest.yaml` |

## Related

- [FastTB](fasttb.md) — routes, WebSocket, SSE, background runs
- [ServiceManager](service_manager.md) — autostart and restart
- [tbjs](../frontend/tbjs.md) — the browser side
