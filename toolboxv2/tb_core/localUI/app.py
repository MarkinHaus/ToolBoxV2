"""localUI: FastTB-App und `tb local-ui` (specs §5–§7)."""
import argparse
import asyncio
import json
import socket
import sys
import threading
import time
import urllib.request
from pathlib import Path

from toolboxv2.utils.workers.fast.live_proxy import _ensure_local
from toolboxv2.utils.workers.fast_tb import FastTB
from toolboxv2.utils.workers.server_worker import ParsedRequest

from . import catalog as C
from .service import Problem, Service, check_name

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
        raise Problem(400, "Die App startet nicht: " + str(r.get("error") or f"belegte Adressen {r.get('conflicts')}"))
    if r.get("ws_error"):
        raise Problem(500, "Die App ist da, aber ohne Live-Verbindung: " + r["ws_error"])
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
                raise RuntimeError(f"Der WebSocket-Server startet nicht (Port {config.ws_worker.port})")
            time.sleep(0.1)


def create_app(prefix="main"):
    """(FastTB-App, Service). Zeitplaene laufen, solange der Service offen ist."""
    app, svc = FastTB(title="ToolBox lokal"), Service(prefix, schedule=True)
    app.hot_reload = app.inject_style = False
    app.require_device_account = False
    app.ws_server = lambda: _ensure_ws(app)
    app.mount_static("/localui", str(STATIC))  # eigener Pfad: "/static" gehoert den Apps
    has_dist, seen = app.mount_dist(), {}

    def route(method, path):
        """Nur Loopback; bei POST nur JSON; Problem -> {"error"}."""
        def wrap(fn):
            async def handler(request: ParsedRequest):
                if blocked := _ensure_local(request):
                    return blocked
                try:
                    if method == "GET":
                        return await fn({k: v[0] for k, v in request.query_params.items()})
                    if not (request.content_type or "").startswith("application/json"):
                        raise Problem(415, "Nur JSON")
                    if not isinstance(request.json_data, dict):
                        raise Problem(400, "JSON-Objekt erwartet")
                    return await fn(request.json_data)
                except Problem as e:
                    return e.status, {"error": str(e)}
            seen.setdefault(path, set()).add(method)
            return getattr(app, method.lower())("/api/local/" + path, name=path)(handler)
        return wrap

    @app.get("/")
    async def index(request: ParsedRequest):
        from toolboxv2.utils.clis.first_run import onboarding_state
        if blocked := _ensure_local(request):
            return blocked
        if onboarding_state().get("first_run", True):
            return 302, {"Location": "/setup"}, b""
        return 200, dict(PAGE_HEADERS), (STATIC / "index.html").read_bytes()

    @app.get("/setup")
    async def setup(request: ParsedRequest):
        page = _setup_page()
        if blocked := _ensure_local(request):
            return blocked
        if page is None:
            return 404, {"error": "Einrichtungsseite fehlt. Im Terminal geht es mit `tb`."}
        return 200, {"Content-Type": "text/html; charset=utf-8"}, page.read_bytes()

    @app.get("/account")
    async def account(request: ParsedRequest):
        from toolboxv2.utils.workers.fast.account_page import account_page
        if blocked := _ensure_local(request):
            return blocked
        return 200, {"Content-Type": "text/html; charset=utf-8"}, account_page().encode()

    from toolboxv2.utils.workers.fast.wizard_api import register_wizard_routes
    register_wizard_routes(app)

    @route("GET", "ping")
    async def ping(q):
        return {"app": "localui"}

    @route("GET", "catalog")
    async def catalog(q):
        return {**svc.catalog(), "templates": C.templates()}

    @route("GET", "state")
    async def state(q):
        s = {**svc.state(), "dashboard": "/mainPagen.html" if has_dist else None}
        if s["settings"]["isaa"]:
            s["isaa_problem"] = C.isaa_problem()
        return s

    @route("POST", "state")
    async def set_state(d):
        try:
            svc.store.change_state(d)
        except ValueError as e:
            raise Problem(400, str(e)) from None
        return {"ok": True}

    @route("POST", "run")
    async def run(d):
        if d.get("kind") == "app":
            return {"run_id": None, "url": _mount(svc.item("app", d.get("name")))}
        return {"run_id": svc.run(d.get("kind"), d.get("name"), d.get("args"), d.get("timeout"))}

    @route("POST", "stop")
    async def stop(d):
        svc.stop(d.get("run_id"))
        return {"ok": True}

    @route("POST", "ask")
    async def ask(d):
        return {"run_id": svc.ask(d.get("text"))}

    @route("GET", "runs")
    async def runs(q):
        return {"runs": svc.runs()}

    @route("GET", "source")
    async def source(q):
        return svc.source(q.get("kind"), q.get("name"))

    @route("POST", "source")
    async def save_source(d):
        svc.save_source(d.get("kind"), d.get("name"), d.get("text"))
        return {"ok": True}

    @route("POST", "mod")
    async def new_mod(d):
        return {"path": str(await svc.new_mod(d.get("name"), d.get("template", "basic"), d.get("description")))}

    @route("POST", "flow")
    async def new_flow(d):
        return {"path": str(svc.new_flow(d.get("name"), bool(d.get("code")), str(d.get("title") or "")))}

    @route("GET", "flow")
    async def get_flow(q):
        return svc.get_flow(q.get("name"))

    @route("POST", "flow/save")
    async def save_flow(d):
        svc.save_flow(d.get("name"), d.get("title"), d.get("blocks"))
        return {"ok": True}

    @route("POST", "flow/undo")
    async def undo_flow(d):
        svc.undo_flow(check_name(d.get("name")))
        return {"ok": True}

    @route("POST", "flow/delete")
    async def delete_flow(d):
        svc.delete_flow(d.get("name"))
        return {"ok": True}

    @route("GET", "triggers")
    async def triggers(q):
        return {"triggers": svc.triggers()}

    @route("POST", "trigger")
    async def trigger(d):
        return {"id": svc.trigger(d.get("action"), d)}

    async def only_post(request: ParsedRequest):
        return 405, {"error": "Nur per POST"}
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
    raise OSError(f"Kein freier Port ab {wanted}")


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
        show(f"http://{HOST}:{wanted}")
        return 0
    try:
        import waitress
    except ImportError:
        print('localUI braucht einen Webserver: pip install "toolboxv2[web]"', file=sys.stderr)
        return 1
    wsgi, svc = make_wsgi(tb_app.prefix if tb_app else "main", tb_app)
    try:
        use = free_port(wanted)
        # Jeder offene Browser-Tab haelt einen Thread fuer die Ereignisse.
        server = waitress.create_server(wsgi, host=HOST, port=use, threads=32)
        publish_endpoint(HOST, use)
        if use != wanted:
            print(f"Port {wanted} ist belegt.", flush=True)
        threading.Thread(target=show, args=(f"http://{HOST}:{use}",), daemon=True).start()
        server.run()
    except KeyboardInterrupt:
        pass
    finally:
        svc.close()
    return 0


def main(argv=None):
    from toolboxv2 import get_app
    p = argparse.ArgumentParser(prog="tb local-ui", description="Lokale Oberfläche im Browser öffnen")
    p.add_argument("--port", type=int, help="Wunschport (Vorgabe: 8467)")
    p.add_argument("--no-browser", action="store_true", help="nur starten, Browser nicht öffnen")
    a = p.parse_args(argv)
    return serve(get_app("localUI"), a.port, not a.no_browser)
