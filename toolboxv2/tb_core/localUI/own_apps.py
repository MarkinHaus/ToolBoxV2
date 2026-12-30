"""Own FastTB apps: ``TB_HOME/apps/<name>/app.py`` becomes ``/apps/<name>/`` in the running local UI.

A published app is remembered and comes back at the next start. Every version is checked in a process of its own first
(own_apps_check.py); if that fails, the version that runs stays. An app runs inside the UI process with its rights: the
check finds mistakes, it does not protect from harmful code. Only this machine reaches an app.

Works in the process of the UI and in any other one (terminal, agent): then the running UI is asked over HTTP.
"""
import html
import importlib
import importlib.machinery
import importlib.util
import itertools
import json
import os
import re
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

from toolboxv2.tb_logger import get_logger

from ..lang import T, language
from .problem import Problem

PREFIX = "/apps/"
CHECK_S = 60
_NAME = re.compile(r"[a-z][a-z0-9_]{0,39}")
_PACKAGE = "tb_own_app"
_owner = None                       # the FastTB app this process serves
_lock = threading.RLock()           # one change at a time
_versions = itertools.count(1)
_modules = {}                       # name -> package name of the version that runs
_failed = {}                        # name -> why it does not run
_working = set()                    # names being checked right now

_APP = '''"""{title}"""
from pathlib import Path

from toolboxv2.tb_web import FastTB

HERE = Path(__file__).parent
app = FastTB({title!r})
app.mount_static("/static", str(HERE / "static"))


@app.get("/")
def index():
    return (HERE / "static" / "index.html").read_text(encoding="utf-8")


@app.get("/api/hello")
def hello(name: str = "ToolBox"):
    return {{"text": f"Hello {{name}}"}}
'''
_PAGE = '''<!doctype html>
<html lang="{lang}">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{title}</title>
</head>
<body>
  <h1>{title}</h1>
  <p id="out"></p>
  <script>
    // addresses without a leading slash: the app lives below /apps/{name}/
    fetch('api/hello').then(r => r.json()).then(d => document.getElementById('out').textContent = d.text);
  </script>
</body>
</html>
'''


def folder() -> Path:
    from toolboxv2 import tb_manifest as tm
    try:
        paths = tm.get_manifest().paths
    except tm.ManifestError:
        paths = tm.TBManifest().paths
    return tm.resolve(paths.apps_dir)


def _checked(name) -> Path:
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        raise Problem(400, T("Name einer App: kleine Buchstaben, Ziffern und _, höchstens 40 Zeichen, vorn ein Buchstabe"))
    return folder() / name


def _existing(name) -> Path:
    path = _checked(name)
    if not (path / "app.py").is_file():
        raise Problem(404, T("Es gibt keine App {0!r}: {1} fehlt", name, str(path / "app.py")))
    return path


def names() -> list:
    root = folder()
    return sorted(p.name for p in root.iterdir() if _NAME.fullmatch(p.name) and (p / "app.py").is_file()) \
        if root.is_dir() else []


def create(name, title="") -> Path:
    """A small app that works; never over an existing one."""
    from toolboxv2.tb_manifest._fileio import atomic_write_text
    path = _checked(name)
    if path.exists():
        raise Problem(409, T("{0!r} gibt es schon", name))
    title = " ".join(str(title or name).split())
    (path / "static").mkdir(parents=True)
    atomic_write_text(path / "static" / "index.html",
                      _PAGE.format(lang=language(), title=html.escape(title), name=name))
    atomic_write_text(path / "app.py", _APP.format(title=title.replace("\\", "").replace('"', "'")))
    return path


# ------------------------------------------------------------------ what is published

def _published():
    from toolboxv2 import get_app, tb_data
    return tb_data.open_store(get_app("own_apps").id).namespace("own_apps")


def published() -> list:
    return _published().list()


# ------------------------------------------------------------------ load and check

def load(name):
    """-> (FastTB, package name). Every call is a fresh copy, so a failed one leaves the running version alone."""
    from toolboxv2.tb_web import FastTB
    path = _existing(name)
    package = f"{_PACKAGE}_{name}_{next(_versions)}"
    spec = importlib.machinery.ModuleSpec(package, None, is_package=True)
    spec.submodule_search_locations = [str(path)]
    sys.modules[package] = importlib.util.module_from_spec(spec)
    importlib.invalidate_caches()
    try:
        app = getattr(importlib.import_module(package + ".app"), "app", None)
        if not isinstance(app, FastTB):
            raise Problem(400, T("app.py braucht eine Variable app = FastTB(\"Titel\")"))
    except BaseException:
        _forget(package)
        raise
    return app, package


def _forget(package) -> None:
    for module in [m for m in sys.modules if m == package or m.startswith(package + ".")]:
        del sys.modules[module]


def check(name) -> dict:
    """{"errors", "warnings", "title", "pages"} from a process of its own: it may crash or hang."""
    from toolboxv2.tb_manifest import home
    from toolboxv2.utils.system.code_paths import PACKAGE
    _existing(name)
    env = {**os.environ, "TB_HOME": str(home()), "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1",
           "PYTHONPATH": os.pathsep.join(p for p in (str(PACKAGE.parent), os.environ.get("PYTHONPATH")) if p)}
    try:
        done = subprocess.run([sys.executable, "-m", __package__ + ".own_apps_check", name], env=env, timeout=CHECK_S,
                              stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    except subprocess.TimeoutExpired:
        return {"errors": [T("Nach {0} s nicht fertig: Etwas blockiert beim Laden, zum Beispiel app.serve() ohne "
                             "if __name__ == \"__main__\"", CHECK_S)], "warnings": []}
    out = done.stdout.decode("utf-8", "replace")
    try:
        return json.loads(out.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return {"errors": [T("Die App hat den Prozess beendet (Code {0}). Letzte Ausgabe:", done.returncode)
                           + "\n" + out[-1500:]], "warnings": []}


# ------------------------------------------------------------------ publish

def address(name) -> dict:
    """Path in the UI and, if a UI runs, the whole address."""
    path = f"{PREFIX}{name}/"
    base = _base()
    return {"path": path, "url": base + path if base else None}


def _base():
    if _owner is not None:
        return f"http://127.0.0.1:{_owner._server.effective_port}" if _owner._server else None
    from toolboxv2.tb_web.endpoint import local_ui_port
    base = f"http://127.0.0.1:{local_ui_port()}"
    try:
        _ask(base + "/api/apps", timeout=3)
    except (OSError, ValueError):
        return None
    return base


def _ask(url, method="GET", timeout=20):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(urllib.request.Request(url, method=method), timeout=timeout) as r:
        return json.load(r)


def _mount(name) -> None:
    """Into the UI of this process. Raises; the version that runs stays then."""
    app, package = load(name)
    conflicts = _owner.mount_app(app, PREFIX + name, _source(name), contained=True, local_only=True)
    if conflicts:
        _forget(package)
        raise Problem(409, T("Diese Adressen sind schon belegt: {0}", ", ".join(conflicts)))
    old, _modules[name] = _modules.get(name), package
    if old:
        _forget(old)
    _failed.pop(name, None)


def _source(name) -> str:
    return f"own:{name}"


def _reason(e: BaseException) -> str:
    return str(e) if isinstance(e, Problem) else f"{type(e).__name__}: {e}"


def publish(name) -> dict:
    """Check, remember, mount. {"ok", "errors", "warnings", "path", "url"}; url None: no UI runs, it comes at its start."""
    _existing(name)
    _working.add(name)
    try:
        with _lock:
            found = check(name)
            errors = found["errors"]
            if not errors:
                ns, new = _published(), name not in published()
                ns.set_json(name, {"title": found.get("title") or name})
                try:
                    if _owner is not None:
                        _mount(name)
                    elif base := _base():
                        errors = _ask(f"{base}/api/apps/{name}/mount", "POST").get("errors") or []
                except (Exception, SystemExit) as e:
                    get_logger().error(f"own_apps: {name} was checked but could not be mounted: {_reason(e)}", exc_info=e)
                    errors = [_reason(e)]
                if errors and new:
                    ns.delete(name)
            if errors:
                _failed[name] = "\n".join(errors)
        return {"ok": not errors, "errors": errors, "warnings": found.get("warnings", []),
                "pages": found.get("pages", []), "title": found.get("title") or name, **address(name)}
    finally:
        _working.discard(name)


def unpublish(name) -> bool:
    """Takes it out of the UI; its files stay. False: it was not published."""
    _checked(name)
    with _lock:
        was = _published().delete(name)
        _failed.pop(name, None)
        if _owner is not None:
            _owner.unmount_app(_source(name))
            if package := _modules.pop(name, None):
                _forget(package)
        elif base := _base():
            _ask(f"{base}/api/apps/{name}/unpublish", "POST")
    return was


def listing() -> list:
    """All own apps. state: checking | running | failed | off"""
    known, mounted = published(), {m["source"] for m in _owner.list_mounted()} if _owner is not None else set()
    out = []
    for name in sorted({*names(), *known}):
        runs = _source(name) in mounted
        state = "checking" if name in _working else "running" if runs else "failed" if name in _failed else "off"
        out.append({"name": name, "title": (_published().get_json(name) or {}).get("title") or name, "state": state,
                    "published": name in known, "error": _failed.get(name), **address(name)})
    return out


# ------------------------------------------------------------------ the UI side

def _in_background(todo) -> None:
    """Checks take seconds, a request must not wait for them."""
    def work():
        for name in todo:
            try:
                publish(name)
            except Problem as e:
                _failed[name] = str(e)
            except Exception as e:
                get_logger().error(f"own_apps: {name}: {_reason(e)}", exc_info=e)
                _failed[name] = _reason(e)
            finally:
                _working.discard(name)
    _working.update(todo)
    threading.Thread(target=work, name="own_apps", daemon=True).start()


def attach(app) -> None:
    """Make `app` (what this process serves) the place for own apps and bring the published ones back."""
    global _owner
    from toolboxv2.tb_data import DataError

    from .local_only import _ensure_local
    _owner = app

    def answer(request, work):
        if (err := _ensure_local(request)) is not None:
            return err
        try:
            return work()
        except Problem as e:
            return e.status, {"error": str(e)}

    @app.get("/api/apps")
    def own_apps(request):
        return answer(request, lambda: {"apps": listing(), "folder": str(folder())})

    @app.post("/api/apps/{name}/publish")
    def publish_app(request, name):
        def work():
            _existing(name)
            if name not in _working:
                _in_background([name])
            return {"state": "checking"}
        return answer(request, work)

    @app.post("/api/apps/{name}/unpublish")
    def unpublish_app(request, name):
        return answer(request, lambda: {"ok": unpublish(name)})

    @app.post("/api/apps/{name}/mount")
    def mount_app(request, name):
        """Another process has checked and published it."""
        def work():
            _checked(name)
            with _lock:
                if name not in published():
                    raise Problem(409, T("{0!r} ist nicht veröffentlicht", name))
                try:
                    _mount(name)
                except (Exception, SystemExit) as e:
                    return {"errors": [_reason(e)]}
            return {"errors": []}
        return answer(request, work)

    try:
        todo = published()
    except DataError as e:  # the UI starts without them
        get_logger().error(f"own_apps: the published apps cannot be read: {e}", exc_info=e)
        return
    if todo:
        _in_background(todo)
