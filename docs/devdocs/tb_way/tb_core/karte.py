"""Builds karte.html: the navigable graph around `utils` and `App` (preparation of tb_core).

    python docs/devdocs/tb_way/tb_core/karte.py

The graph is read from the source with ast on every run. Hand-written are only the groups, the verdicts
(GROUPS, VERDICT, PARTS, TYPES) and the texts in karte_vorlage.html. A new file in utils without a group stops the run.
"""
import ast
import json
import os
import subprocess
import sys
import tempfile
from collections import defaultdict
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
PKG = ROOT / "toolboxv2"


def sources():
    out = subprocess.run(["git", "ls-files", "-z", "*.py"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return [ROOT / p for p in out.split("\0") if p and (ROOT / p).is_file()]


def dotted(path):
    parts = path.relative_to(ROOT).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def is_test(name):
    return any(p in ("tests", "test_fixtures") or p.startswith("test_") or p == "conftest" for p in name.split("."))


class Reader(ast.NodeVisitor):
    """Collects (module, name, line, kind) with kind top | lazy | typing."""

    def __init__(self, name, is_pkg):
        self.pkg = name.split(".") if is_pkg else name.split(".")[:-1]
        self.found, self.kind = [], "top"

    def _in(self, kind, nodes):
        old, self.kind = self.kind, kind
        for n in nodes:
            self.visit(n)
        self.kind = old

    def visit_FunctionDef(self, n):
        self._in("lazy", n.decorator_list + n.body)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_If(self, n):
        self._in("typing" if "TYPE_CHECKING" in ast.dump(n.test) else self.kind, n.body)
        self._in(self.kind, n.orelse)

    def visit_Import(self, n):
        self.found += [(a.name, None, n.lineno, self.kind) for a in n.names]

    def visit_ImportFrom(self, n):
        base = n.module or ""
        if n.level:
            base = ".".join([*self.pkg[:len(self.pkg) - n.level + 1], *filter(None, [n.module])])
        self.found += [(base, a.name, n.lineno, self.kind) for a in n.names]


def load():
    files = {dotted(p): p for p in sources()}
    trees = {}
    for name, p in files.items():
        try:
            trees[name] = ast.parse(p.read_text(encoding="utf-8-sig"))
        except (SyntaxError, UnicodeDecodeError) as e:
            print(f"skipped {name}: {e}")
    raw = {}
    for name, t in trees.items():
        r = Reader(name, files[name].name == "__init__.py")
        r.visit(t)
        raw[name] = r.found

    # Names a package only passes on: `from toolboxv2 import get_app` really means getting_and_closing_app.
    passed_on = defaultdict(dict)
    for name in trees:
        if files[name].name == "__init__.py":
            for base, attr, _, kind in raw[name]:
                if attr and attr != "*" and kind == "top" and base != name:
                    passed_on[name].setdefault(attr, base)

    def origin(base, attr, depth=0):
        if attr and f"{base}.{attr}" in files:
            return f"{base}.{attr}"
        nxt = passed_on.get(base, {}).get(attr)
        if nxt and depth < 6:
            return origin(nxt, attr, depth + 1) or nxt
        if base in files:
            return base
        while "." in base:                              # import a.b.Class
            base = base.rpartition(".")[0]
            if base in files:
                return base
        return None

    edges = []
    for name, found in raw.items():
        for base, attr, line, kind in found:
            target = origin(base, attr)
            if target and target != name:
                edges.append((name, target, attr, line, kind))
    return files, trees, edges


# ---- hand-written: groups of utils ---------------------------------------------------------------------------
GROUPS = {
    "kern": ("Kern", "App, get_app, MainTool, Result und was sie direkt brauchen", """
        toolbox system.types system.main_tool system.getting_and_closing_app singelton_class system.cache
        system.code_paths system.file_handler . system"""),
    "ausgabe": ("Ausgabe", "Farben, Spinner, Menüs, Hinweise, Widgets", """
        extras extras.Style extras.base_widget extras.notification extras.show_and_hide_console
        extras.pt_spinner_patch extras.qr clis.cli_printing clis.cli_input"""),
    "daten": ("Daten und Sicherheit", "Schlüssel, Ablage, Anmeldung am Server", """
        security security.cryp extras.blobs extras.db.scoped_storage system.legacy_value system.session"""),
    "betrieb": ("Einrichtung und Betrieb", "Profil, Dienste, Tray, erster Start", """
        system.profile system.user_apps system.terminal system.exe_bg extras.fallback_tray clis.service_manager
        clis.manifest_service_manager clis.manifest_cli clis.config_wizard clis.cli_oauth"""),
    "befehle": ("Weitere tb-Befehle", "je Datei ein Befehl von `tb`", """
        clis.cli_jsx_server clis.cli_mkdocs clis.cli_registry clis.cli_worker_manager clis.db_cli_manager
        clis.docker_image_cli clis.llm_gateway_cli clis.tauri_cli clis.tcm_p2p_cli clis.user_manager clis.venv_runner"""),
    "pakete": ("Features, Pakete, Bau", "Feature-Schalter, Registry, Installation, CI", """
        system.feature_manager system.state_system system.ci.ci_build system.ci.ci_standalone system.ci.ci_version
        extras.registry_client extras.install.bsdiff_wrapper extras.install.diff_uploader
        extras.install.install_validator extras.install.rollback_manager extras.install.upload_cache
        extras.install.zip_security extras.depsy.depmanager extras.gist_control extras.reqbuilder"""),
    "doku": ("Doku und Analyse", "Doku-System, Profiler, Testhilfen, erzeugte Namen", """
        extras.mkdocs extras.code_analyzer.profiler extras.code_analyzer.tb_analyze
        extras.code_analyzer.tb_analyze_runtime extras.code_analyzer.tb_analyze_static extras.live_debugger
        extras.helper_test_functions extras.dev_runner system.ipy_completer system.all_functions_enums"""),
    "fern": ("Alter Fernzugriff", "Daemon, Proxy und Broadcast über eigene Sockets", """
        daemon daemon.daemon_app daemon.daemon_util proxy proxy.prox_util proxy.proxy_app brodcast.client
        brodcast.server extras.gateway_live_client system.interface_registry"""),
}
# kern: into tb_core/app · spaeter: tb_core uses it today, so it has to leave utils after the kernel ·
# bleibt · abloesen: a tb_* block replaces it · pruefen: no caller found
VERDICT = {
    "toolbox": ("kern", "Zerlegen in Teile, nicht als Datei verschieben. Hier bleibt eine Weiterleitung."),
    "system.types": ("kern", "Teilen: Result, Request-Typen, MainToolType und AppArgs in den Kern. Testläufer, Messwerte und OpenAPI bleiben in utils."),
    "system.main_tool": ("kern", "Basisklasse der Mods. Zwei Style-Aufrufe vorher entfernen."),
    "system.getting_and_closing_app": ("kern", "Hier steht die eine laufende App (registered_apps). Es darf davon nie zwei geben."),
    "singelton_class": ("kern", "15 Zeilen, keine Abhängigkeit."),
    "system.cache": ("kern", "Nur vom Dekorator und zwei Mods genutzt, keine Abhängigkeit."),
    "system.code_paths": ("kern", "Wo Mods und Flows liegen. Gehört zum Loader; tb_core nutzt es schon."),
    "system.file_handler": ("kern", "app.config_fh soll bis zum CloudM-Umbau bleiben. Die Datei braucht nur tb_data, zieht also ohne Ballast mit."),
    ".": ("bleibt", "Bleibt als Weiterleitung. Lädt heute alles sofort, auch Dateien aus dem Desktop-Paket."),
    "system": ("bleibt", "Bleibt als Weiterleitung. Zieht heute über state_system tqdm in jeden Start."),
    "extras.Style": ("bleibt", "Der Kern schreibt über tb_logger und eine Ausgabe-Funktion, die utils einsetzt."),
    "extras.mkdocs": ("bleibt", "Hängt sich heute bei jedem App-Start ein. Künftig von utils aus einstecken, geladen bei erster Benutzung."),
    "extras.helper_test_functions": ("bleibt", "Geht mit dem Testläufer aus types.py."),
    "system.all_functions_enums": ("bleibt", "Erzeugt mit v0.1.22, kaum genutzt. types.py holt sich daraus nebenbei dataclass und Enum: vorher trennen."),
    "system.session": ("bleibt", "Client für die Anmeldung am Server. Wird als app.session eingesteckt, Entscheidung im CloudM-Umbau."),
    "system.interface_registry": ("bleibt", "Läuft schon über tb_com."),
    "extras.blobs": ("abloesen", "Neuer Code nutzt tb_data. Fällt mit den Nutzern weg."),
    "extras.db.scoped_storage": ("abloesen", "Fällt mit dem CloudM-Umbau weg (tb_data)."),
    "extras.gateway_live_client": ("pruefen", "Nur in feature.yaml und einem Test genannt, kein Import."),
    "system.ipy_completer": ("pruefen", "Nur ein Test importiert es."),
}
for _n in "daemon daemon.daemon_app daemon.daemon_util proxy proxy.prox_util proxy.proxy_app brodcast.client brodcast.server".split():
    VERDICT[_n] = ("abloesen", "tb_com ersetzt es in einem eigenen Schritt. Bis dahin importiert es die Weiterleitung.")

PARTS = {       # App, methods by the part they belong to; everything else is "app"
    "registry": ("Funktionen registrieren", "kern", "_register_function _create_decorator export tb save_autocompletion_dict get_autocompletion_dict save_registry_as_enums"),
    "loader": ("Mods laden und entladen", "kern", """_coppy_mod _pre_lib_mod _copy_load helper_install_pip_module
        python_module_import_classifier inplace_load_instance save_instance save_initialized_module mod_online init_mod
        a_init_mod load_mod load_external_mods load_all_mods_in_file get_all_mods remove_all_modules _remove_mod_sync_only
        a_remove_all_modules _cleanup_module_instances _delete_module _bring_back_functions _get_exit_function remove_mod
        a_remove_mod save_load get_mod reload_mod watch_mod"""),
    "runner": ("Funktionen aufrufen", "kern", """_get_function get_function _parse_mod_function_name _handle_error_code
        _extract_function a_run_function run_function run_a_from_sync fuction_runner a_fuction_runner run_local a_run_local
        _prepare_mod_function_name _process_run_result run_any a_run_any run"""),
    "tasks": ("Schleife, Hintergrund, Ende", "kern", """_start_event_loop run_bg_task run_bg_task_advanced wait_for_bg_tasks
        loop_gard _cleanup_threads _cleanup_event_loop exit a_exit save_exit exit_main"""),
    "web": ("Web", "abloesen", "_handle_ws_internal run_http web_context _set_rust_ws_bridge ws_send ws_broadcast"),
    "app": ("Start, Ausgabe, Flows", "kern", ""),
}
NO_CALLER = {"run", "init_mod", "wait_for_bg_tasks", "run_local", "_copy_load"}       # OODA 1, §3
TYPES = {       # class of types.py -> verdict; not listed: utils
    **dict.fromkeys("Result ApiResult ToolBoxError ToolBoxInterfaces ToolBoxResult ToolBoxInfo ToolBoxResultBM ToolBoxInfoBM "
                    "AppArgs RequestData Request Headers Session parse_request_data MainToolType CallingObject ModuleInfo".split(), "kern"),
    "AppType": "kern", "WebSocketContext": "abloesen", "SSEGenerator": "abloesen",
}
AREAS = {
    "mods": ("mods", "Mods, je Ordner oder Datei"), "flows": ("flows", "Abläufe, darunter icli"),
    "start": ("Start", "__init__, __main__, Einrichtung, Feature-Loader"),
    "tb_core": ("tb_core", "localUI, localCLI, cliAdapter, lang. Der Ordner app ist noch leer"),
    "sonst": ("Sonstiges", "mcp_server, exotic, docs, examples"), "tests": ("Tests", "alle Testdateien"),
}


def measure():
    """What `import toolboxv2` really loads: a fresh process with its own TB_HOME."""
    code = ("import sys, toolboxv2 as t; assert t.App, 'App is None: a dependency is missing';"
            "print('LOADED', *[m for m in sys.modules if m.startswith('toolboxv2')])")
    with tempfile.TemporaryDirectory() as home:
        r = subprocess.run([sys.executable, "-W", "ignore", "-c", code], cwd=ROOT, capture_output=True, text=True,
                           env={**os.environ, "TB_HOME": home}, timeout=100)
    line = [x for x in r.stdout.splitlines() if x.startswith("LOADED")]
    if r.returncode or not line:
        sys.exit("import toolboxv2 failed, needs an environment with the dependencies:\n" + r.stderr[-1500:])
    return set(line[0].split()[1:])


def is_app(v):
    """Does this expression mean the App? By its usual names, so a guess for other objects called `app`."""
    if isinstance(v, ast.Await):
        return is_app(v.value)
    if isinstance(v, ast.Call):
        return getattr(v.func, "id", getattr(v.func, "attr", "")) == "get_app"
    return getattr(v, "id", getattr(v, "attr", "")) in ("app", "_app", "tb_app")


def chain_ids(nodes, id):
    while id:
        yield id
        id = nodes[id]["p"]


def build():
    files, trees, imports = load()
    loaded = measure()
    nodes, edges = {}, defaultdict(set)          # (s, t, kind) -> lines
    U = "toolboxv2.utils"

    def add(id, parent, label, **kw):
        nodes[id] = {"p": parent, "l": label, **{k: v for k, v in kw.items() if v not in (None, "", 0, False)}}

    lines = {n: len(p.read_text(encoding="utf-8-sig").splitlines()) for n, p in files.items()}
    group_of = {}
    for g, (label, text, names) in GROUPS.items():
        add("g:" + g, "", label, d=text, col=1)
        for n in names.split():
            group_of[U if n == "." else f"{U}.{n}"] = g
    missing = [n for n in files if n.startswith(U) and n not in group_of and not is_test(n) and lines[n]]
    gone = [n for n in group_of if n not in files]
    if missing or gone:
        sys.exit(f"GROUPS: without a group {missing}, no longer there {gone}")
    for a, (label, text) in AREAS.items():
        add("a:" + a, "", label, d=text, col=0)
    for n in sorted({n.split(".")[1] for n in files if n.startswith("toolboxv2.tb_")} - {"tb_core"}):
        add("a:" + n, "", n, col=2, d="Baustein, importiert nichts aus dem Altbestand")

    def area(n):
        p = n.split(".")
        if is_test(n):
            return "a:tests"
        if p[0] != "toolboxv2":
            return "a:sonst"
        if len(p) == 1 or p[1] in ("__main__", "init_onboarding", "setup_helper", "feature_loader", "feature_loader_registry", "__genv__"):
            return "a:start"
        if p[1] in ("mods", "flows"):
            if len(p) == 2:
                return "a:" + p[1]
            sub = f"a:{p[1]}.{p[2]}"
            if sub not in nodes:
                add(sub, "a:" + p[1], p[2])
            return sub
        if p[1] == "tb_core":
            sub = "a:tb_core." + (p[2] if len(p) > 2 else "app")
            if sub not in nodes:
                add(sub, "a:tb_core", sub.split(".")[1])
            return sub
        return "a:" + p[1] if "a:" + p[1] in nodes else "a:sonst"

    def put(n):
        if n in nodes:
            return n
        if n in group_of:
            short = n[len(U) + 1:] or "."
            core_uses = any(t == n and s.startswith("toolboxv2.tb_core") and not is_test(s) for s, t, *_ in imports)
            v, why = VERDICT.get(short) or (("spaeter", "tb_core importiert es heute (Restliste). Zieht um, wenn der Kern steht.")
                                            if core_uses else ("bleibt", "tb_core braucht es nicht."))
            label = ("utils" if short == "." else short.split(".")[-1]) + ("/__init__" if files[n].name == "__init__.py" else "")
            parent = "g:" + group_of[n]
        else:
            v = why = None
            label, parent = n.split(".")[-1], area(n)
        doc = (ast.get_docstring(trees[n]) or "").strip().split("\n")[0] if n in trees else ""
        add(n, parent, label, d=doc, f=files[n].relative_to(ROOT).as_posix(), n=lines[n], v=v, w=why, r=n in loaded)
        return n

    for n in group_of:
        put(n)
    for s, t, attr, line, kind in imports:
        if any(x in group_of or (x.startswith("toolboxv2.tb_core") and not is_test(x)) for x in (s, t)):
            edges[put(s), put(t), "i" if kind == "top" else "l"].add(line)

    for n in files:                               # areas count all their files, not only the connected ones
        if n not in group_of and not (n.startswith(U) and not is_test(n)):
            for a in chain_ids(nodes, area(n)):
                nodes[a]["n"] = nodes[a].get("n", 0) + lines[n]

    # ---- inside toolbox.py: App by parts and methods; inside types.py: the classes ----
    F = (ast.FunctionDef, ast.AsyncFunctionDef)
    box, typ = U + ".toolbox", U + ".system.types"
    app = next(n for n in trees[box].body if isinstance(n, ast.ClassDef) and n.name == "App")
    methods = {}
    for n in app.body:                            # the last definition wins, a property setter included
        if isinstance(n, F):
            methods[n.name] = n
    part_of = {m: p for p, (_, _, names) in PARTS.items() for m in names.split()}
    if set(part_of) - set(methods):
        sys.exit(f"PARTS: no longer in App {set(part_of) - set(methods)}")
    total = lambda ms: sum(m.end_lineno - m.lineno + 1 for m in ms)
    for p, (label, v, _) in PARTS.items():
        mine = [m for m in methods if part_of.get(m, "app") == p]
        add("p:" + p, box, label, n=total(methods[m] for m in mine), v=v, d=f"{len(mine)} Methoden", w={
            "web": "tb_web hängt ws_send und ws_broadcast schon selbst an die App. Der Rest geht dorthin oder fällt weg.",
            "app": "Bleibt als dünne Hülle App: gleiche Namen, die Arbeit machen die Teile."}.get(p, f"Wird tb_core/app/{p}.py."))
        for m in mine:
            dead = m in NO_CALLER
            add("m:" + m, "p:" + p, m, n=total([methods[m]]), f=f"{nodes[box]['f']}:{methods[m].lineno}",
                v="pruefen" if dead else v, w="Kein Aufrufer gefunden (OODA 1, §3)." if dead else None,
                d=(ast.get_docstring(methods[m]) or "").strip().split("\n")[0])
    for m, node in methods.items():
        for x in ast.walk(node):
            if isinstance(x, ast.Attribute) and getattr(x.value, "id", "") == "self" and x.attr in methods and x.attr != m:
                edges["m:" + m, "m:" + x.attr, "c"].add(x.lineno)
    for n, t in trees.items():
        if n == box:
            continue
        for x in ast.walk(t):
            if isinstance(x, ast.Attribute) and x.attr in methods and is_app(x.value):
                edges[put(n), "m:" + x.attr, "c"].add(x.lineno)
    for n in trees[typ].body:
        if isinstance(n, (ast.ClassDef, ast.FunctionDef)):
            add("t:" + n.name, typ, n.name, n=total([n]), v=TYPES.get(n.name, "bleibt"), f=f"{nodes[typ]['f']}:{n.lineno}",
                d=(ast.get_docstring(n) or "").strip().split("\n")[0])
    for s, t, attr, line, kind in imports:
        if t == typ and f"t:{attr}" in nodes:
            edges[put(s), "t:" + attr, "c"].add(line)

    # ---- numbers for the text ----
    def closure(start):
        seen, todo = set(), [start]
        while todo:
            n = todo.pop()
            if n not in seen:
                seen.add(n)
                todo += [t for s, t, _, _, k in imports if s == n and k == "top" and t in group_of]
        return seen
    drag = closure(box)
    kern = [n for n in group_of if nodes[n].get("v") == "kern"]
    callers = lambda t: {s for s, x, *_ in imports if x == t and not is_test(s)}
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    facts = {"date": date.today().isoformat(), "commit": commit,
             "utils_files": len(group_of), "utils_lines": sum(lines[n] for n in group_of),
             "kern_files": len(kern), "kern_lines": sum(lines[n] for n in kern),
             "drag_files": len(drag), "drag_lines": sum(lines[n] for n in drag),
             "drag": sorted(n[len(U) + 1:] or "utils" for n in drag - set(kern)),
             "get_app": len(callers(U + ".system.getting_and_closing_app")),
             "loaded_utils": len([n for n in loaded if n in group_of]),
             "debt": len({t for s, t, *_ in imports if s.startswith("toolboxv2.tb_core") and not is_test(s) and t in group_of})}
    ids = {n: i for i, n in enumerate(nodes)}
    return {"facts": facts, "nodes": [{"id": n, **v} for n, v in nodes.items()],
            "edges": [[ids[s], ids[t], k, sorted(ls)] for (s, t, k), ls in sorted(edges.items())]}


if __name__ == "__main__":
    here = Path(__file__).parent
    data = build()
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    page = (here / "karte_vorlage.html").read_text(encoding="utf-8")
    (here / "karte.html").write_text(page.replace("/*DATEN*/null", text), encoding="utf-8", newline="\n")
    print(json.dumps(data["facts"], ensure_ascii=False, indent=1), len(data["nodes"]), len(data["edges"]), len(text))
