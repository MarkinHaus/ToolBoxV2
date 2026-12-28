"""localUI: FastTB-App und `tb local-ui` (specs §5–§7)."""
import argparse
import asyncio
import json
import re
import socket
import sys
import threading
import time
import urllib.request
from pathlib import Path

from toolboxv2.utils.workers.fast.live_proxy import _ensure_local
from toolboxv2.utils.workers.fast_tb import FastTB
from toolboxv2.utils.workers.server_worker import ParsedRequest

from ..lang import T, language, texts
from . import catalog as C
from . import commands, focus, hub, vault, webrequest
from .problem import Problem
from .service import Service, check_name

STATIC = Path(__file__).parent / "static"
HOST = "127.0.0.1"
_WS_LOCK = threading.Lock()
# Fremdes HTML laeuft im iframe; frame-src haelt es davon ab, von dort ins Netz zu springen.
PAGE_HEADERS = {"Content-Type": "text/html; charset=utf-8", "Cache-Control": "no-cache",
                "Content-Security-Policy": "frame-src 'none'; frame-ancestors 'self'; connect-src 'self'; "
                                           "object-src 'none'; base-uri 'self'"}


def _setup_page():
    """Einrichtung: dieselbe Seite wie in Tauri und SimpleCore Web."""
    from toolboxv2 import tb_root_dir
    from toolboxv2.utils.workers.fast.endpoint import dist_dir
    found = [d / "web" / "installer" / "index.html" for d in (dist_dir(), tb_root_dir) if d]
    return next((p for p in found if p.is_file()), None)


def _has_login():
    """Is the sign-in page really there? A dist folder alone may be empty."""
    from toolboxv2.utils.workers.fast.endpoint import dist_dir
    d = dist_dir()
    return bool(d and (d / "web" / "assets" / "login.html").is_file())


def _mount(item):
    """FastTB-App in diesen Server haengen; zurueck kommt ihre Adresse."""
    from toolboxv2 import mods
    from toolboxv2.utils.system.code_paths import link_mods
    from toolboxv2.utils.workers.fast import tray_api
    if item.get("registry"):
        r = tray_api._cmd_start_app(item["name"])
    else:
        link_mods(mods)
        r = tray_api._cmd_mount_app(module="toolboxv2.mods." + item["module"], attr=item["attr"],
                                    prefix=item["name"].replace(".", "-"), source="app:" + item["name"])
    if not r.get("merged"):
        raise Problem(400, T("Die App startet nicht: ") + str(
            r.get("error") or T("belegte Adressen {0}", r.get("conflicts"))))
    if r.get("ws_error"):
        raise Problem(500, T("Die App ist da, aber ohne Live-Verbindung: ") + r["ws_error"])
    return r["prefix"]


def _ensure_ws(app):
    """WebSocket-Server starten, falls keiner laeuft (`tb workers` und der Desktop bringen ihren eigenen mit)."""
    handler, config = app._ws_ctx[:2]

    def up():
        with socket.socket() as s:
            s.settimeout(0.3)
            return s.connect_ex((HOST, config.ws_worker.port)) == 0
    with _WS_LOCK:
        if up():
            return
        handler._start_ws_server(config)
        end = time.monotonic() + 10
        while not up():
            if time.monotonic() > end:
                raise RuntimeError(T("Der WebSocket-Server startet nicht (Port {0})", config.ws_worker.port))
            time.sleep(0.1)


def create_app(prefix="main"):
    """(FastTB-App, Service). Zeitplaene laufen, solange der Service offen ist."""
    app, svc = FastTB(title=T("ToolBox lokal")), Service(prefix, schedule=True)
    app.hot_reload = app.inject_style = False
    app.require_device_account = False
    app.serving_port = None
    app.ws_server = lambda: _ensure_ws(app)
    app.mount_static("/localui", str(STATIC))  # eigener Pfad: "/static" gehoert den Apps
    seen = {}
    app.mount_dist()
    svc.app = app

    def route(method, path):
        """Nur Loopback; bei POST nur JSON; Problem -> {"error"}."""
        def wrap(fn):
            async def handler(request: ParsedRequest):
                if blocked := _ensure_local(request):
                    return blocked
                try:
                    who = {"session": request.session} if "session" in fn.__code__.co_varnames[:fn.__code__.co_argcount] else {}
                    if method == "GET":
                        return await fn({k: v[0] for k, v in request.query_params.items()}, **who)
                    if not (request.content_type or "").startswith("application/json"):
                        raise Problem(415, T("Nur JSON"))
                    if not isinstance(request.json_data, dict):
                        raise Problem(400, T("JSON-Objekt erwartet"))
                    return await fn(request.json_data, **who)
                except Problem as e:
                    return e.status, {"error": str(e)}
            seen.setdefault(path, set()).add(method)
            return getattr(app, method.lower())("/api/local/" + path, name=path)(handler)
        return wrap

    @app.get("/")
    async def index(request: ParsedRequest):
        from toolboxv2.utils.system.profile import onboarding_state
        if blocked := _ensure_local(request):
            return blocked
        if onboarding_state().get("first_run", True):
            return 302, {"Location": "/setup"}, b""
        page = (STATIC / "index.html").read_text(encoding="utf-8")
        return 200, dict(PAGE_HEADERS), re.sub(r"\{\{(.+?)\}\}", lambda m: T(m[1]), page).encode()

    @app.get("/lang.js")
    async def lang_js(request: ParsedRequest):
        """The texts of static/*.js in the language of the manifest."""
        body = f"export const LANG = {json.dumps(language())}, TEXTS = {json.dumps(texts('web'), ensure_ascii=False)};\n"
        return 200, {"Content-Type": "text/javascript; charset=utf-8", "Cache-Control": "no-cache"}, body.encode()

    @app.get("/favicon.ico")
    async def icon(request: ParsedRequest):
        """For every page without an icon of its own."""
        return 200, {"Content-Type": "image/x-icon"}, (STATIC / "favicon.ico").read_bytes()

    @app.get("/setup")
    async def setup(request: ParsedRequest):
        page = _setup_page()
        if blocked := _ensure_local(request):
            return blocked
        if page is None:
            return 404, {"error": T("Einrichtungsseite fehlt. Im Terminal geht es mit `tb`.")}
        return 200, {"Content-Type": "text/html; charset=utf-8"}, page.read_bytes()

    @app.get("/account")
    async def account(request: ParsedRequest):
        from toolboxv2.utils.workers.fast.account_page import account_page
        if blocked := _ensure_local(request):
            return blocked
        return 200, {"Content-Type": "text/html; charset=utf-8"}, account_page().encode()

    from toolboxv2.utils.workers.fast.wizard_api import register_wizard_routes
    register_wizard_routes(app)

    later = asyncio.to_thread  # files, store and processes never on the event loop: one slow call would stop them all

    @route("GET", "ping")
    async def ping(q):
        return {"app": "localui"}

    @route("GET", "catalog")
    async def catalog(q):
        return {**await later(svc.catalog), "templates": await later(C.templates)}

    @route("GET", "state")
    async def state(q):
        s = {**await later(svc.state), "login": await later(_has_login)}
        if s["settings"]["isaa"]:
            s["isaa_problem"] = C.isaa_problem()
        return s

    @route("POST", "state")
    async def set_state(d):
        try:
            await later(svc.store.change_state, d)
        except ValueError as e:
            raise Problem(400, str(e)) from None
        return {"ok": True}

    @route("POST", "run")
    async def run(d, session=None):
        if d.get("kind") == "app":
            return {"run_id": None, "url": _mount(svc.item("app", d.get("name")))}
        return {"run_id": await later(svc.run, d.get("kind"), d.get("name"), d.get("args"), d.get("timeout"),
                                      who=webrequest.person(session))}

    @route("POST", "stop")
    async def stop(d):
        await later(svc.stop, d.get("run_id"))
        return {"ok": True}

    @route("POST", "ask")
    async def ask(d):
        return {"run_id": await later(svc.ask, d.get("text"))}

    @route("GET", "runs")
    async def runs(q):
        return {"runs": await later(svc.brief_runs if q.get("brief") else svc.runs)}

    @route("GET", "result")
    async def result(q):
        return await later(svc.run_of, q.get("id"))

    @route("GET", "source")
    async def source(q):
        return await later(svc.source, q.get("kind"), q.get("name"), q.get("file"))

    @route("POST", "source")
    async def save_source(d):
        await later(svc.save_source, d.get("kind"), d.get("name"), d.get("text"), d.get("file"))
        return {"ok": True}

    @route("GET", "mod")
    async def mod(q):
        return await later(svc.mod, q.get("name"))

    @route("POST", "function")
    async def new_function(d):
        return {"name": await later(svc.new_function, *(d.get(k) for k in ("mod", "name", "desc", "params", "code")))}

    @route("POST", "mod")
    async def new_mod(d):
        return {"path": str(await svc.new_mod(d.get("name"), d.get("template", "basic"), d.get("description")))}

    @route("POST", "flow")
    async def new_flow(d):
        return {"path": str(await later(svc.new_flow, d.get("name"), bool(d.get("code")), str(d.get("title") or ""), d.get("copy")))}

    @route("GET", "flow")
    async def get_flow(q):
        return await later(svc.flow_details if q.get("details") else svc.get_flow, q.get("name"))

    @route("POST", "flow/save")
    async def save_flow(d):
        await later(svc.save_flow, d.get("name"), d.get("title"), d.get("blocks"), desc=d.get("desc"), timeout=d.get("timeout"))
        return {"ok": True}

    @route("POST", "flow/undo")
    async def undo_flow(d):
        await later(svc.undo_flow, check_name(d.get("name")))
        return {"ok": True}

    @route("POST", "flow/delete")
    async def delete_flow(d):
        await later(svc.delete_flow, d.get("name"))
        return {"ok": True}

    @route("GET", "triggers")
    async def triggers(q):
        return {"triggers": await later(svc.triggers)}

    @route("POST", "trigger")
    async def trigger(d):
        return {"id": await later(svc.trigger, d.get("action"), d)}

    # ------------------------------------------------ control shell

    def is_admin(session):
        return bool(session and not session.anonymous and session.user_id and int(session.level) == -1)

    @route("GET", "cli")
    async def cli(q, session=None):
        rows, admin, on = await later(commands.entries), is_admin(session), svc.isaa_on()
        feats = await later(commands.features)
        shown = [{**{k: e[k] for k in ("id", "group", "help", "doc", "fields", "free", "danger", "admin")},
                  "feature": e["feature"] and {"name": e["feature"], "on": bool(feats.get(e["feature"], {}).get("enabled"))}}
                 for e in rows if on or e["feature"] != "isaa" and "isaa" not in (e["help"] + e["doc"]).lower()]
        return {"entries": shown, "groups": [*map(T, [*commands.GROUPS, commands.OTHER, commands.DANGER_ZONE])], "admin": admin}

    @route("POST", "cli/check")
    async def cli_check(d, session=None):
        return (await later(svc.cli.prepare, d, is_admin(session)))[1]

    @route("POST", "cli/run")
    async def cli_run(d, session=None):
        return {"run_id": await later(svc.cli.run, d, is_admin(session))}

    @route("POST", "cli/input")
    async def cli_input(d):
        svc.cli.send(d.get("run_id"), d.get("text", ""))
        return {"ok": True}

    @route("GET", "hub")
    async def get_hub(q):
        on = svc.isaa_on()
        return {"apps": await later(hub.apps, app, on), "services": await later(hub.services, on),
                "mods": await later(hub.mods, on)}

    @route("GET", "feature")
    async def feature(q):
        return await later(hub.feature_yaml, q.get("name"))

    @route("POST", "unmount")
    async def unmount(d):
        from toolboxv2.utils.workers.fast import tray_api
        if not tray_api._cmd_unmount_app(str(d.get("source") or "")).get("unmounted"):
            raise Problem(404, T("Diese App läuft nicht"))
        return {"ok": True}

    @route("GET", "incidents")
    async def incidents(q):
        return {"incidents": await later(hub.incidents, svc)}

    @route("GET", "heartbeat")
    async def heartbeat(q):
        return {**await later(hub.heartbeat, svc, app.serving_port), "outdated": await later(hub.outdated)}

    @route("GET", "compass")
    async def compass(q):
        return await later(hub.compass, svc, q.get("mode") or "star", set(filter(None, (q.get("skip") or "").split(","))))

    @route("POST", "compass/do")
    async def compass_do(d):
        return await later(hub.focus, svc, d.get("action"), d.get("id"))

    @route("POST", "compass/flow")
    async def compass_flow(d):
        return await later(focus.as_file, svc)

    @route("POST", "dump")
    async def dump(d):
        return {"note": await later(vault.dump, d.get("text"), d.get("place"))}

    @route("GET", "folders")
    async def folders(q):
        return await later(vault.folders, q.get("path"))

    @route("POST", "vault")
    async def set_vault(d):
        await later(vault.choose, d.get("folder"))
        return {"ok": True}

    @route("GET", "settings")
    async def settings(q, session=None):
        return await later(hub.settings, svc, session)

    @route("POST", "language")
    async def set_language(d):
        return {"language": await later(hub.set_language, d.get("language"))}

    @route("POST", "profile")
    async def profile(d):
        return {"profile": await later(hub.set_profile, d.get("profile"))}

    async def only_post(request: ParsedRequest):
        return 405, {"error": T("Nur per POST")}
    for path in [p for p, methods in seen.items() if "GET" not in methods]:
        app.get("/api/local/" + path, name=path + " GET")(only_post)

    @app.sse("/api/local/events")
    async def stream(request: ParsedRequest):
        loop, queue = asyncio.get_running_loop(), asyncio.Queue()
        unsubscribe = svc.subscribe(lambda e: loop.call_soon_threadsafe(queue.put_nowait, e))
        try:
            yield {"type": "hello"}
            while True:
                try:
                    yield await asyncio.wait_for(queue.get(), 15)
                except asyncio.TimeoutError:
                    yield {"type": "alive"}  # merkt, wenn der Browser weg ist, und gibt den Thread frei
        finally:
            unsubscribe()

    # Ein Stream laesst sich nicht mit Status 403 beginnen; darum die Pruefung vor dem Generator.
    sse_route = app._routes[-1]
    inner = sse_route.handler

    async def events(request: ParsedRequest):
        return _ensure_local(request) or await inner(request=request)
    sse_route.handler = events
    return app, svc


# ---------------------------------------------------------------- Start

def is_localui(port):
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
                f"http://{HOST}:{port}/api/local/ping", timeout=2) as r:
            return json.load(r) == {"app": "localui"}
    except (OSError, ValueError):
        return False


def _pid_on(port):
    import psutil
    try:
        return next((c.pid for c in psutil.net_connections("tcp") if c.status == psutil.CONN_LISTEN and c.laddr.port == port), None)
    except psutil.Error:  # macOS only tells the owner of the machine
        return None


def outdated_note(port):
    """Text when the running server is older than the installed files, else None."""
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
                f"http://{HOST}:{port}/api/local/heartbeat", timeout=20) as r:
            old = json.load(r).get("outdated", True)  # servers from before this check do not say anything
    except (OSError, ValueError):
        return None
    pid = _pid_on(port) if old else None
    return T("Auf Port {0} läuft noch ein älterer Stand{1}. Beende ihn und starte `tb local-ui` neu.", port,
             f" (PID {pid})" if pid else "") if old else None


def free_port(wanted):
    """Der Wunschport oder der naechste freie. Ein fremdes Programm dort bleibt unberuehrt."""
    for port in range(wanted, min(wanted + 100, 65536)):
        with socket.socket() as s:
            if sys.platform != "win32":  # sonst gilt ein eben beendeter Server noch als belegt
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind((HOST, port))
                return port
            except OSError:
                continue
    raise OSError(T("Kein freier Port ab {0}", wanted))


def make_wsgi(prefix="main", tb_app=None):
    """(WSGI, Service) samt Tray-Schnittstelle, fuer `tb local-ui` und den Desktop-Worker."""
    from toolboxv2.utils.workers.fast import tray_api
    from toolboxv2.utils.workers.fast_tb_handler import FastTBHandler
    app, svc = create_app(prefix)
    tray_api.mount_tray_api(app)
    tray_api.register_collective_commands(app)
    return FastTBHandler(app).as_wsgi_app(enable_ws=False, app=tb_app), svc


def serve(tb_app=None, port=None, browser=True):
    """Blockiert bis Strg+C. Exit-Code."""
    from toolboxv2.utils.workers.fast.endpoint import local_ui_port, publish_endpoint
    wanted = port or local_ui_port()

    def show(url):
        print(f"localUI: {url}", flush=True)
        if browser:
            import webbrowser
            webbrowser.open(url)
    if is_localui(wanted):
        if note := outdated_note(wanted):
            print(note, file=sys.stderr, flush=True)
        show(f"http://{HOST}:{wanted}")
        return 0
    try:
        import waitress
    except ImportError:
        print(T("localUI braucht einen Webserver: pip install \"toolboxv2[web]\""), file=sys.stderr)
        return 1
    wsgi, svc = make_wsgi(tb_app.prefix if tb_app else "main", tb_app)
    try:
        use = free_port(wanted)
        # Jeder offene Browser-Tab haelt einen Thread fuer die Ereignisse.
        server = waitress.create_server(wsgi, host=HOST, port=use, threads=32)
        publish_endpoint(HOST, use)
        svc.app.serving_port = use
        if use != wanted:
            print(T("Port {0} ist belegt.", wanted), flush=True)
        threading.Thread(target=show, args=(f"http://{HOST}:{use}",), daemon=True).start()
        server.run()
    except KeyboardInterrupt:
        pass
    finally:
        svc.close()
    return 0


def main(argv=None):
    from toolboxv2 import get_app
    p = argparse.ArgumentParser(prog="tb local-ui", description=T("Lokale Oberfläche im Browser öffnen"))
    p.add_argument("--port", type=int, help=T("Wunschport (Vorgabe: 8467)"))
    p.add_argument("--no-browser", action="store_true", help=T("nur starten, Browser nicht öffnen"))
    a = p.parse_args(argv)
    return serve(get_app("localUI"), a.port, not a.no_browser)
