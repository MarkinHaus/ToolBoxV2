"""Terminal-Menue `tb`: suchen, starten, sammeln. Nutzt Katalog, Sammlung und Laeufe von localUI."""
import asyncio
import json
import os
import re
import shutil
import signal
import sys
import webbrowser

KINDS = {"function": "Funktion", "flow": "Flow", "mod": "Mod", "app": "App", "command": "Befehl"}
HELP = """ToolBox

  tb                      Menü (braucht ein Terminal)
  tb local-ui             Oberfläche im Browser
  tb -m <ablauf>          Ablauf starten
  tb -c <Mod> <funktion>  Funktion aufrufen
  tb help                 alle Befehle"""


def search(catalog, collection, text):
    """Treffer, Gesammeltes zuerst. Ohne Text nur die Sammlung."""
    coll = {(c["kind"], c["name"]) for c in collection}
    words = text.lower().split()
    hits = []
    for e in catalog:
        own = (e["kind"], e["name"]) in coll
        name = f"{e['name']} {e['title']}".lower()
        if words:
            if not all(w in name or w in e["desc"].lower() for w in words):
                continue
        elif not own:
            continue
        hits.append((not own, not all(w in name for w in words), len(e["name"]), e["name"], len(hits), e))
    return [h[-1] for h in sorted(hits)]


# ---------------------------------------------------------------- Liste

async def pick(rows, title, keys, text="", details=None):
    """Suchfeld und Liste. rows(text) -> [(Name, Art, Text, Eintrag)]. keys: {Taste: Name}.

    Zurueck kommt (Taste, Eintrag, Text); Esc liefert Eintrag None.
    """
    from prompt_toolkit import Application
    from prompt_toolkit.buffer import Buffer
    from prompt_toolkit.key_binding import KeyBindings
    from prompt_toolkit.layout import BufferControl, FormattedTextControl, HSplit, Layout, Window
    from prompt_toolkit.layout.processors import BeforeInput
    from prompt_toolkit.styles import Style
    s = {"i": 0, "open": False, "rows": rows(text), "top": 0}

    def changed(_):
        s.update(i=0, top=0, rows=rows(buf.text))
    buf = Buffer(on_text_changed=changed, multiline=False)
    buf.text = text
    buf.cursor_position = len(text)

    def listing():
        width, height = shutil.get_terminal_size()
        room = max(3, height - (12 if s["open"] else 7))
        s["top"] = min(max(s["top"], s["i"] - room + 1), s["i"])
        a = min(34, max([12, *(len(r[0]) for r in s["rows"][s["top"]:s["top"] + room])]))
        out = []
        for n, (name, kind, desc, _) in enumerate(s["rows"][s["top"]:s["top"] + room], s["top"]):
            line = f"{'❯' if n == s['i'] else ' '} {name[:a]:<{a}}  {kind:<8}  {desc}"[:width - 1]
            out.append(("class:on" if n == s["i"] else "", line + "\n"))
        rest = len(s["rows"]) - s["top"] - room
        if rest > 0:
            out.append(("class:dim", f"  … {rest} weitere\n"))
        if not s["rows"]:
            out.append(("class:dim", "  Nichts gefunden\n" if buf.text else "  Tippe, um zu suchen. + sammelt einen Treffer.\n"))
        if s["open"] and s["rows"] and details:
            out.append(("class:dim", "\n" + details(s["rows"][s["i"]][3])))
        return out

    kb = KeyBindings()

    def current():
        return s["rows"][s["i"]][3] if s["rows"] else None

    @kb.add("up")
    def _(e):
        s["i"] = max(0, s["i"] - 1)

    @kb.add("down")
    def _(e):
        s["i"] = max(0, min(len(s["rows"]) - 1, s["i"] + 1))

    @kb.add("pageup")
    def _(e):
        s["i"] = max(0, s["i"] - 10)

    @kb.add("pagedown")
    def _(e):
        s["i"] = max(0, min(len(s["rows"]) - 1, s["i"] + 10))

    @kb.add("escape", eager=True)
    @kb.add("c-c")
    @kb.add("c-d")
    def _(e):
        e.app.exit(result=("escape", None, buf.text))

    for key in keys:
        if key == "tab" and details:
            @kb.add("tab")
            def _(e):
                s["open"] = not s["open"]
            continue

        @kb.add(key)
        def _(e, key=key):
            if current() is not None or key.startswith("f") or key == "+":
                e.app.exit(result=(key, current(), buf.text))
    foot = " · ".join(f"{ {'enter': 'Enter', 'tab': 'Tab'}.get(k, k.upper()) } {v}" for k, v in keys.items())
    app = Application(
        layout=Layout(HSplit([
            Window(FormattedTextControl(title), height=1, style="class:head"),
            Window(height=1),
            Window(BufferControl(buf, input_processors=[BeforeInput("> ")]), height=1),
            Window(height=1),
            Window(FormattedTextControl(listing), wrap_lines=False),
            Window(FormattedTextControl(foot + " · Esc Ende" if "f2" in keys else foot + " · Esc zurück"), height=1,
                   style="class:dim"),
        ])),
        key_bindings=kb, full_screen=True, mouse_support=False,
        style=Style.from_dict({"on": "reverse", "dim": "ansibrightblack", "head": "bold"}))
    app.ttimeoutlen = 0.05  # Esc ohne Wartezeit
    return await app.run_async()


async def _line(label, secret=False, default=""):
    from prompt_toolkit import PromptSession
    try:
        return await PromptSession().prompt_async(label, is_password=secret, default=default)
    except (KeyboardInterrupt, EOFError):
        return None


# ---------------------------------------------------------------- Starten

def show(out):
    """Ergebnis eines Laufs als Text."""
    kind, value = out["type"], out["value"]
    if kind == "html":
        text = re.sub(r"\n\s*\n+", "\n", re.sub(r"<(script|style)\b.*?</\1>|<[^>]+>", "", value, flags=re.S | re.I))
        return text.strip() + "\n(HTML, vollständig mit F3 im Browser)"
    if isinstance(value, list) and value and all(isinstance(r, dict) for r in value):
        cols = list(dict.fromkeys(k for r in value for k in r))
        rows = [cols, *[[str(r.get(c, "")) for c in cols] for r in value]]
        wide = [min(40, max(len(r[i]) for r in rows)) for i in range(len(cols))]
        return "\n".join("  ".join(c[:w].ljust(w) for c, w in zip(r, wide)).rstrip() for r in rows)
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2)


async def start(app, svc, item):
    """Pflichtwerte fragen, ausfuehren, Ergebnis zeigen."""
    from ..localUI.service import Problem
    print(f"\n{item['title']}" + (f" – {item['desc']}" if item["desc"] else ""))
    if item["terminal"]:
        return await app.run_flows(item["name"])
    args = {}
    for p in item["params"]:
        if p["required"]:
            text = await _line(f"{p['name']}{' (' + p['type'] + ')' if p['type'] else ''}: ", p["secret"])
            if text is None:
                return
            args[p["name"]] = text
    done = asyncio.get_running_loop().create_future()
    loop = asyncio.get_running_loop()
    rid = []

    def event(e):
        if not rid or e["run_id"] != rid[0]:
            return
        if e["type"] == "output":
            loop.call_soon_threadsafe(lambda: print(e["text"], end="", flush=True))
        else:
            loop.call_soon_threadsafe(lambda: done.done() or done.set_result(e))
    off = svc.subscribe(event)
    before = signal.signal(signal.SIGINT, lambda *_: rid and not done.done() and svc.stop(rid[0]))
    try:
        rid.append(svc.run(item["kind"], item["name"], args))
        print("läuft … Strg+C stoppt")
        while not done.done():  # nicht await: so bemerkt auch Windows Strg+C
            await asyncio.sleep(0.05)
        e = done.result()
        print("\n" + (show(e["output"]) if e["status"] == "ok" else f"Fehler: {e['error']}"))
    except Problem as e:
        print(f"Fehler: {e}")
    finally:
        off()
        signal.signal(signal.SIGINT, before)


async def open_browser(item=None):
    """localUI im Browser; laeuft sie nicht, wird sie im Hintergrund gestartet. item: App, die dort oeffnen soll."""
    import urllib.request

    from toolboxv2.utils.extras.fallback_tray import _start_local_ui
    from toolboxv2.utils.workers.fast.endpoint import local_ui_port

    from ..localUI.app import HOST, is_localui
    port = local_ui_port()
    if not is_localui(port):
        print("Oberfläche startet …")
        _start_local_ui()
        for _ in range(60):
            await asyncio.sleep(0.5)
            if is_localui(port):
                break
        else:
            return print("Sie antwortet nicht. `tb local-ui` zeigt den Grund.")
    url = f"http://{HOST}:{port}"
    if item:
        req = urllib.request.Request(url + "/api/local/run", method="POST", headers={"Content-Type": "application/json"},
                                     data=json.dumps({"kind": "app", "name": item["name"]}).encode())
        try:
            with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=60) as r:
                url += json.load(r)["url"]
        except urllib.error.HTTPError as e:
            return print("Fehler: " + json.load(e)["error"])
    webbrowser.open(url)
    print(url)


# ---------------------------------------------------------------- Dienste

def services():
    from toolboxv2.utils.clis.service_manager import ServiceManager
    mgr = ServiceManager()
    config = (mgr.load_config() or {}).get("services", {})
    return sorted(({"name": n, "desc": i.get("description", ""), "running": bool(i.get("running")), "pid": i.get("pid"),
                    "auto": bool((config.get(n) or {}).get("auto_start"))}
                   for n, i in (mgr.get_all_status(include_registry=True) or {}).items()), key=lambda s: s["name"])


async def services_menu():
    from toolboxv2.utils.clis.service_manager import ServiceManager
    mgr, text = ServiceManager(), ""
    while True:
        found = services()

        def rows(t, found=found):
            return [(s["name"], "läuft" if s["running"] else "aus",
                     ("Autostart · " if s["auto"] else "") + s["desc"], s) for s in found
                    if all(w in f"{s['name']} {s['desc']}".lower() for w in t.lower().split())]
        key, s, text = await pick(rows, "Dienste", {"enter": "starten/stoppen", "tab": "Autostart", "+": "eigener Befehl"},
                                  text)
        if key == "escape":
            return
        if key == "tab":
            mgr.configure_service(s["name"], auto_start=not s["auto"])
        elif key == "enter" and s["running"]:
            mgr.stop_service(s["name"])
        elif key == "enter":
            r = mgr.start_service(s["name"])
            if not r.success:
                await _line(f"{s['name']} startet nicht: {r.error}\nEnter zurück ")
        else:
            name = ((await _line("Name des Dienstes: ")) or "").strip()
            cmd = ((await _line("Befehl nach `tb`, z. B. -m mein_ablauf: ")) or "").strip() if name else ""
            if name in {x["name"] for x in found}:
                await _line(f"{name!r} gibt es schon. Enter zurück ")
            elif name and cmd:
                auto = ((await _line("Beim Start des Rechners mitstarten? [j/N] ")) or "").strip().lower() in ("j", "ja", "y")
                mgr.configure_service(name, args=cmd.split(), auto_start=auto, custom=True, description=f"tb {cmd}")
                r = mgr.start_service(name, args=cmd.split())
                if not r.success:
                    await _line(f"Gespeichert, startet aber nicht: {r.error}\nEnter zurück ")


# ---------------------------------------------------------------- Nodes (tb_com)

WAYS = {"lan": "Netzwerk", "direkt": "direkt", "relay": "Relay", None: "nicht da"}


async def nodes_menu():
    """Andere Rechner: sehen, koppeln, Rechte setzen, sperren. Alles liegt in tb_com."""
    from toolboxv2 import tb_com
    com, text = tb_com.open("localCLI"), ""

    async def rights(who):
        """-> dict oder None bei Esc"""
        out, node = {}, known().get(who)
        for key, label in (("run", "Funktionen"), ("channel", "Kanäle"), ("stream", "Ströme")):
            t = await _line(f"{label}, die {who} benutzen darf (Leerzeichen trennt, bild.* geht, leer = keine): ",
                            default=" ".join(getattr(node, key)) if node else "")
            if t is None:
                return None
            out[key] = t.split()
        return out

    def known():
        return {n.name: n for n in tb_com.settings.nodes().values()}
    while True:
        try:
            found = com.status()["nodes"]

            def rows(t, found=found):
                return [(n["name"], "gesperrt" if n["blocked"] else WAYS[n["way"]],
                         "darf: " + (" ".join(known()[n["name"]].run + known()[n["name"]].channel
                                              + known()[n["name"]].stream) or "nichts"), n)
                        for n in found if t.lower() in n["name"].lower()]
            key, n, text = await pick(rows, "Nodes", {"enter": "Rechte", "+": "einladen", "f3": "beitreten",
                                                      "tab": "sperren"}, text)
            if key == "escape":
                return
            if key == "+":
                r = await rights("der neue Node")
                if r is not None:
                    print("\nDiesen Text auf dem anderen Rechner eingeben (gilt 10 Minuten, einmal):\n\n"
                          + com.invite(**r) + "\n")
                    await _line("Enter zurück ")
            elif key == "f3":
                invitation = ((await _line("Einladung (tbc1-…): ")) or "").strip()
                if invitation:
                    name = await asyncio.to_thread(com.join, invitation)
                    await _line(f"Gekoppelt mit {name}. Rechte vergibst du in der Liste. Enter zurück ")
            elif key == "enter" and n:
                r = await rights(n["name"])
                if r is not None:
                    com.allow(n["name"], **r)
            elif key == "tab" and n:
                if ((await _line(f"{n['name']} für immer sperren? [j/N] ")) or "").strip().lower() in ("j", "ja", "y"):
                    com.block(n["name"])
        except tb_com.ComError as e:
            await _line(f"Fehler: {e}\nEnter zurück ")


# ---------------------------------------------------------------- Menue

def commands():
    """Was kein Mod und kein Flow ist. Konto nur, wenn ein Server eingestellt ist (sonst keine Anmeldung, E4)."""
    rows = [("Dienste", "Starten, stoppen, Autostart, eigener Befehl", "services"),
            ("Nodes", "Andere Rechner koppeln, Rechte, sperren", "nodes"),
            ("Browser", "Oberfläche im Browser öffnen", "browser")]
    if os.getenv("TOOLBOXV2_REMOTE_BASE"):
        rows += [("Anmelden", "Am Server anmelden", "login"), ("Abmelden", "Vom Server abmelden", "logout"),
                 ("Passkey einrichten", "Öffnet die Anmeldeseite des Servers", "passkey")]
    return [{"kind": "command", "name": n, "title": n, "desc": d, "do": do, "callable": True, "terminal": False,
             "params": []} for n, d, do in rows]


async def _command(app, do):
    if do == "services":
        return await services_menu()
    if do == "nodes":
        return await nodes_menu()
    if do == "browser":
        await open_browser()
    elif do == "login":
        from toolboxv2.utils.clis.local_cli import login
        await login()
    elif do == "logout":
        from toolboxv2.mods.CloudM.LogInSystem import cli_logout
        await cli_logout(app)
    elif do == "passkey":
        base = (app.session.base or "").rstrip("/")
        webbrowser.open(f"{base}/web/assets/login.html")
        print(f"{base}/web/assets/login.html")
    await _line("\nEnter zurück zum Menü ")


def details(i):
    params = ", ".join(p["name"] + ("" if p["required"] else f" = {p['default']!r}") for p in i.get("params", []))
    return "\n".join(f"  {k:<10}{v}" for k, v in (
        ("Name", i["name"]), ("Eingaben", params), ("Befehl", i.get("command")), ("Datei", i.get("path"))) if v)


async def main():
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        print(HELP)
        return
    from toolboxv2 import get_app

    from ..localUI.service import Service
    app = get_app("localCLI")
    svc, text = Service(app.prefix), ""
    where = "Server " + os.environ["TOOLBOXV2_REMOTE_BASE"] if os.getenv("TOOLBOXV2_REMOTE_BASE") else "lokal"
    try:
        while True:
            items = commands() + [i for i in svc.catalog()["items"]
                                  if i["callable"] or i["terminal"]]
            coll = svc.store.state()["collection"]
            active = services()

            def rows(t, items=items, coll=coll):
                own = {(c["kind"], c["name"]) for c in coll}
                return [(("★ " if (i["kind"], i["name"]) in own else "")
                         + (i["name"] if i["kind"] == "function" else i["title"]), KINDS[i["kind"]], i["desc"] or (i["name"] if i["title"] != i["name"] else ""), i)
                        for i in search(items, coll, t)]
            key, item, text = await pick(
                rows, f"ToolBox · {where} · Dienste {sum(s['running'] for s in active)}/{len(active)} aktiv",
                {"enter": "starten", "tab": "Details", "+": "sammeln", "f2": "Dienste", "f3": "Browser"}, text, details)
            if key == "escape":
                if text:
                    text = ""
                    continue
                return
            if key == "+":
                if item and item["kind"] != "command":
                    me = {"kind": item["kind"], "name": item["name"]}
                    svc.store.change_state({"collection": [c for c in coll if c != me] if me in coll else [*coll, me]})
            elif key == "f2":
                await services_menu()
            elif key == "f3":
                await _command(app, "browser")
            elif item["kind"] == "mod":
                text = item["name"] + "."  # zeigt seine Funktionen
            elif item["kind"] == "command":
                await _command(app, item["do"])
            else:
                if item["kind"] == "app":
                    await open_browser(item)
                else:
                    await start(app, svc, item)
                await _line("\nEnter zurück zum Menü ")
                text = ""
    finally:
        svc.close()
