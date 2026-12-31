"""localUI: FastTB-App und `tb local-ui` (specs §5–§7)."""
import argparse
import asyncio
import json
import signal
import socket
import sys
import threading
import urllib.request
from pathlib import Path

from toolboxv2.tb_web import FastTB
from toolboxv2.tb_web.request import ParsedRequest

from ..lang import T, language, page, texts
from . import catalog as C
from . import commands, focus, hub, vault, webrequest
from .local_only import _ensure_local
from .problem import Problem
from .service import Service, check_name

STATIC = Path(__file__).parent / "static"
HOST = "127.0.0.1"
# Fremdes HTML laeuft im iframe; frame-src haelt es davon ab, von dort ins Netz zu springen.
PAGE_HEADERS = {"Content-Type": "text/html; charset=utf-8", "Cache-Control": "no-cache",
                "Content-Security-Policy": "frame-src 'none'; frame-ancestors 'self'; connect-src 'self'; "
                                           "object-src 'none'; base-uri 'self'"}


def _setup_page():
    """Einrichtung: dieselbe Seite wie in Tauri und SimpleCore Web."""
    from toolboxv2 import tb_root_dir
    from toolboxv2.tb_web.endpoint import dist_dir
    found = [d / "web" / "installer" / "index.html" for d in (dist_dir(), tb_root_dir) if d]
    return next((p for p in found if p.is_file()), None)


def _has_login():
    """Is the sign-in page really there? A dist folder alone may be empty."""
    from toolboxv2.tb_web.endpoint import dist_dir
    d = dist_dir()
    return bool(d and (d / "web" / "assets" / "login.html").is_file())


def _mount(item):
    """FastTB-App in diesen Server haengen; zurueck kommt ihre Adresse."""
    from toolboxv2 import mods
    from toolboxv2.utils.system.code_paths import link_mods
    from . import mounts
    if item.get("registry"):
        r = mounts._cmd_start_app(item["name"])
    else:
        link_mods(mods)
        r = mounts._cmd_mount_app(module="toolboxv2.mods." + item["module"], attr=item["attr"],
                                    prefix=item["name"].replace(".", "-"), source="app:" + item["name"])
    if not r.get("merged"):
        raise Problem(400, T("Die App startet nicht: ") + str(
            r.get("error") or T("belegte Adressen {0}", r.get("conflicts"))))
    return r["prefix"]


def create_app(prefix="main", tb_app=None, schedule=True):
    """(FastTB-App, Service). Zeitplaene laufen, solange der Service offen ist."""
    app, svc = FastTB(title=T("ToolBox lokal"), app_instance=tb_app), Service(prefix, schedule)
    app.hot_reload = app.inject_style = False
    app.require_device_account = False
    app.serving_port = None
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
        return 200, dict(PAGE_HEADERS), page(STATIC / "index.html").encode()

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
        file = _setup_page()
        if blocked := _ensure_local(request):
            return blocked
        if file is None:
            return 404, {"error": T("Einrichtungsseite fehlt. Im Terminal geht es mit `tb`.")}
        return 200, {"Content-Type": "text/html; charset=utf-8"}, file.read_bytes()

    @app.get("/account")
    async def account(request: ParsedRequest):
        from .account_page import account_page
        if blocked := _ensure_local(request):
            return blocked
        return 200, {"Content-Type": "text/html; charset=utf-8"}, account_page().encode()

    from .wizard_api import register_wizard_routes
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
        from . import mounts
        if not mounts._cmd_unmount_app(str(d.get("source") or "")).get("unmounted"):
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

    @route("POST", "tray")
    async def set_tray(d):
        return {"tray": await later(hub.set_tray, d.get("enabled"), d.get("autostart"), d.get("notifications"))}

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


def build(prefix="main", tb_app=None, schedule=True):
    """(FastTB-App, Service) samt Tray-Schnittstelle, fuer `tb local-ui`, `tb workers` und den Desktop."""
    from ..tray.api import mount_tray_api
    from . import mounts, own_apps
    from .account_sync import AccountSync
    if tb_app is None:
        from toolboxv2 import get_app
        tb_app = get_app(from_="localui")
    app, svc = create_app(prefix, tb_app, schedule)
    svc.account_sync = AccountSync(tb_app)
    mount_tray_api(app)
    mounts.register_collective_commands(app)
    own_apps.attach(app)
    return app, svc


def start_detached():
    """`tb local-ui` in the background; it outlives this process. What it says stands in .info/local_ui_start.log."""
    import subprocess

    from toolboxv2.tb_manifest import info_dir

    from ..tray import tb
    own = ({"creationflags": subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP} if sys.platform == "win32"
           else {"start_new_session": True})
    info_dir().mkdir(parents=True, exist_ok=True)
    with open(info_dir() / "local_ui_start.log", "ab") as log:
        subprocess.Popen(tb("local-ui", "--no-browser"), cwd=Path(__file__).parents[3], stdin=subprocess.DEVNULL,
                         stdout=log, stderr=log, **own)


def until_end(app, svc, server):
    """Bis Strg+C oder SIGTERM; dann Server und Dienst schliessen."""
    def end(*_):
        raise KeyboardInterrupt
    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGTERM, end)
    try:
        server.run()
    except KeyboardInterrupt:
        pass
    finally:
        app.close()
        svc.close()


def serve(tb_app=None, port=None, browser=True):
    """Blockiert bis Strg+C. Exit-Code."""
    from toolboxv2.tb_web.endpoint import local_ui_port, publish_endpoint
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
    app, svc = build(tb_app.prefix if tb_app else "main", tb_app)
    server = app.serve(host=HOST, port=free_port(wanted), blocking=False)
    use = app.serving_port = server.effective_port
    publish_endpoint(HOST, use)
    if use != wanted:
        print(T("Port {0} ist belegt.", wanted), flush=True)
    threading.Thread(target=show, args=(f"http://{HOST}:{use}",), daemon=True).start()
    from .. import tray
    tray.ensure()
    until_end(app, svc, server)
    return 0


def only_here(host):
    """Where localUI may listen: this machine, whatever the manifest says. Everything local counts as its owner."""
    if host not in ("127.0.0.1", "localhost", "::1"):
        print(T("CRITICAL SECURITY FAILURE: services.manager.live_ui_host = {0} würde localUI ohne Anmeldung ins Netz "
                "stellen. Es bleibt bei {1}", host, HOST), file=sys.stderr, flush=True)
    return HOST


def main(argv=None):
    from toolboxv2 import get_app
    from toolboxv2.tb_web.endpoint import resolve_local_ui_endpoint
    p = argparse.ArgumentParser(prog="tb local-ui", description=T("Lokale Oberfläche im Browser öffnen"))
    p.add_argument("--port", type=int, help=T("Wunschport (Vorgabe: 8467)"))
    p.add_argument("--no-browser", action="store_true", help=T("nur starten, Browser nicht öffnen"))
    p.add_argument("--tunnel", action="store_true", help=T("für F7 von einem anderen Gerät: nur mit Schlüssel, endet mit der Verbindung"))
    p.add_argument("--account", default="", help=T("mit --tunnel: Konto des anderen Geräts"))
    a = p.parse_args(argv)
    if a.tunnel:
        from . import tunnel
        return tunnel.serve(a.port, a.account)
    only_here(resolve_local_ui_endpoint()[0])
    return serve(get_app("localUI"), a.port, not a.no_browser)
