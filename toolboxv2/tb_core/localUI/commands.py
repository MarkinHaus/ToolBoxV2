"""CLI studio: the real `tb` commands as data, a safe argument list, and runs with live output.

Nothing about a command is written down here except its place in the menu (GROUPS); a command that is
not listed there lands in "Weitere". Names, flags, types and help come from the CLI itself (cli_probe).
"""
import collections
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from toolboxv2.tb_logger import get_logger

from ..lang import N_, T, language
from . import catalog as C
from .problem import Problem
from .store import new_id

GROUPS = {
    N_("Status & Übersicht"): ("status", "logs", "login", "logout", "user", "help", "local-cli", "local-ui"),
    N_("Module & Funktionen"): ("", "mods", "registry", "fl", "browser"),
    "Services, Workers & Infra": ("services", "workers", "http_worker", "llm-gateway", "mcp",
                                  "p2p", "LiveSync", "tray", "ytss"),
    N_("Konfiguration & Daten"): ("manifest", "db", "data", "access", "venv", "depsy"),
    N_("Flows & Automatisierung"): ("flow", "run", "isaa-loop"),
    "Build, Docker & Dev": ("build", "version", "docker-image", "docksh", "gui", "jsx", "mkdocs", "analyze"),
}
OTHER, DANGER_ZONE = N_("Weitere"), "⚠️ Danger Zone"
ADMIN_COMMANDS = {"user"}
_DANGER = re.compile(r"(^|[-_])(delete|remove|rm|uninstall|purge|revoke|yank|wipe|clean|cleanup|prune|destroy)([-_]|$)")
_ANSI = re.compile(r"\x1b(\[[0-?]*[ -/]*[@-~]|\][^\x07]*\x07|[()][A-Z0-9])")
_SPINNER = re.compile(r"^\s*[⠀-⣿|/\\-] .* \| \d+\.\d\d\s*$")  # "⠋ Cleaning app state | 0.00": progress, not output
MASK, KEEP, GRACE = "•••", 4000, 4
ROOT = str(Path(__file__).resolve().parents[3])
# Like the `tb` script: the current folder is not on the import path, files there cannot shadow modules.
_BOOT = "import sys; sys.path.pop(0); sys.path.append({root!r}); sys.argv[0] = 'tb'; "


def _python(code, *args):
    return [sys.executable, "-c", _BOOT.format(root=ROOT) + code, *args]


def _secret(name):
    return any(s in name.lower() for s in C._SECRET)


def command_line(argv):
    argv = ["tb", *argv]
    return subprocess.list2cmdline(argv) if sys.platform == "win32" else shlex.join(argv)


def _is_danger(*words):
    return any(_DANGER.search(w.lstrip("-").lower()) for w in words)


def _flag(field):
    return max(field["flags"], key=len) if field["flags"] else ""


# ---------------------------------------------------------------- reading the CLI

def _stamp():
    """Changes when the CLI changes, so an update shows up without a restart."""
    pkg = Path(__file__).resolve().parents[2]
    files = [pkg / "__main__.py", *(pkg / "utils" / "clis").glob("*.py"),
             *(pkg / "tb_core" / "cliAdapter" / "tools").glob("*.py"), *(pkg / "features").glob("*/feature.yaml")]
    return tuple(sorted((str(f), f.stat().st_mtime_ns) for f in files if f.is_file()))


_lock, _cache = threading.Lock(), {}


def definitions():
    """[{name, parser, doc, help, feature}] as the CLI defines it right now."""
    with _lock:
        stamp = (language(), _stamp())
        if _cache.get("stamp") != stamp:
            with tempfile.TemporaryDirectory(prefix="tb-cli-") as home:
                p = subprocess.run(_python("from toolboxv2.tb_core import lang; lang.use(sys.argv[1]); "
                                           "from toolboxv2.tb_core.localUI.cli_probe import main; main()", stamp[0]),
                                   stdin=subprocess.DEVNULL, capture_output=True, encoding="utf-8", errors="replace",
                                   timeout=120, cwd=home,
                                   env={**os.environ, "TB_HOME": home, "PYTHONIOENCODING": "utf-8", "CI": "1"})
            rows = [json.loads(line) for line in p.stdout.splitlines() if line.startswith("{")]
            if not rows:
                raise Problem(500, T("Die Befehle lassen sich nicht lesen: ") + p.stderr.strip()[-400:])
            _cache.update(stamp=stamp, rows=rows)
        return _cache["rows"]


def summary(text):
    """First line that says something: no colours, frames or symbols in front."""
    lines = (re.sub(r"\x1b\[[0-9;]*m", "", x).strip(" ║│═─\t") for x in str(text or "").splitlines())
    return re.sub(r"^[^\w`(„]+", "", next((x for x in lines if re.search(r"\w", x)), ""))


def _entries_of(row):
    """One entry per thing a person can run: `manifest enable`, `workers`, `--delete-data` …"""
    group = T(next((g for g, names in GROUPS.items() if row["name"] in names), row.get("group") or OTHER))
    base = {"name": row["name"], "feature": row["feature"], "group": group, "doc": row["doc"]}

    def walk(parser, path, inherited):
        fields = inherited + [{**f, "key": f"{len(path)}.{f['dest']}", "at": len(path), "secret": _secret(f["dest"])}
                              for f in parser["fields"]]
        if not parser["commands"] or not parser["sub"]["required"] and any(not f["flags"] for f in parser["fields"]):
            yield path, parser, fields
        for name, sub in parser["commands"].items():
            yield from walk(sub, [*path, name], fields)

    if row["parser"] is None:
        yield {**base, "id": row["name"], "path": [], "fields": [], "free": True, "danger": False,
               "admin": row["name"] in ADMIN_COMMANDS, "help": summary(row["help"] or row["doc"])}
        return
    for path, parser, fields in walk(row["parser"], [], []):
        entry = {**base, "path": path, "free": False}
        if not row["name"]:  # `tb` itself: its commands are listed on their own, the dangerous switches too
            fields = [f for f in fields if f["flags"] and "-h" not in f["flags"]]
            for f in [f for f in fields if f["kind"] == "bool" and _is_danger(*f["flags"])]:
                yield {**entry, "id": _flag(f), "group": DANGER_ZONE, "help": f["help"], "danger": True,
                       "admin": True, "doc": "", "fixed": [_flag(f)],
                       "fields": [g for g in fields if "--name" in g["flags"]]}
            fields = [f for f in fields if not (f["kind"] == "bool" and _is_danger(*f["flags"]))]
        yield {**entry, "id": " ".join([row["name"], *path]).strip() or "tb", "fields": fields,
               "danger": _is_danger(*path), "admin": row["name"] in ADMIN_COMMANDS or "admin" in path,
               "help": summary(parser["help"] or (row["help"] if not path else ""))}


def entries():
    return [e for row in definitions() if row["name"] != "!" for e in _entries_of(row)]  # "!" is `help`


# ---------------------------------------------------------------- argument list

def _value(field, value):
    label = _flag(field) or field["dest"]
    if type(value) not in (str, int, float):
        raise Problem(400, T("{0}: Text oder Zahl erwartet", label))
    text = str(value)
    if "\0" in text:
        raise Problem(400, T("{0}: unerlaubtes Zeichen", label))
    if field["choices"] and text not in field["choices"]:
        raise Problem(400, T("{0}: erlaubt sind {1}", label, ', '.join(field['choices'])))
    if field["kind"] in ("int", "float"):
        try:
            (int if field["kind"] == "int" else float)(text)
        except ValueError:
            raise Problem(400, T("{0}: Zahl erwartet", label)) from None
    return text


def build(entry, values=None, extra="", names=()):
    """(argv, masked argv, dangerous) for an entry. Every value is checked and stays one argument."""
    values = dict(values or {})
    argv, shown, danger = [entry["name"]] if entry["name"] else [], [], entry["danger"]
    argv += entry.get("fixed", [])
    shown = list(argv)
    for depth in range(len(entry["path"]) + 1):
        positional, options = [], []
        for f in (f for f in entry["fields"] if f["at"] == depth):
            v, label = values.pop(f["key"], None), _flag(f) or f["dest"]
            if v is None or v == "" or v is False or v == []:
                if f["required"]:
                    raise Problem(400, T("{0} fehlt", label))
                continue
            if f["kind"] == "bool":
                if v is not True:
                    raise Problem(400, T("{0}: an oder aus", label))
                options.append(([label], [label]))
                danger = danger or _is_danger(label)
                continue
            texts = [_value(f, x) for x in (v if isinstance(v, list) and f["many"] else [v])]
            hidden = [MASK] * len(texts) if f["secret"] else texts
            if f["flags"] and label.startswith("--") and not f["many"]:
                options.append(([f"{label}={texts[0]}"], [f"{label}={hidden[0]}"]))
            else:
                # Without "=" a value like --force would be read as a switch.
                if bad := next((x for x in texts if x.startswith("-")), None):
                    raise Problem(400, T("{0}: {1!r} darf nicht mit - beginnen", label, bad))
                if not entry["name"] and (bad := next((x for x in texts if x in names), None)):
                    raise Problem(400, T("{0}: {1!r} ist selbst ein Befehl von tb", label, bad))
                head = [label] if f["flags"] else []
                (options if f["flags"] else positional).append((head + texts, head + hidden))
            danger = danger or bool(f["choices"]) and _is_danger(*texts) or _is_danger(label)
        for real, hidden in positional + options:
            argv += real
            shown += hidden
        if depth < len(entry["path"]):
            argv.append(entry["path"][depth])
            shown.append(entry["path"][depth])
    if values:
        raise Problem(400, T("{0!r} kennt dieser Befehl nicht", next(iter(values))))
    if extra:
        if not entry["free"]:
            raise Problem(400, T("Dieser Befehl hat ein Formular"))
        try:
            more = shlex.split(str(extra))
        except ValueError:
            raise Problem(400, T("Ein Anführungszeichen fehlt")) from None
        if any("\0" in m for m in more):
            raise Problem(400, T("Unerlaubtes Zeichen"))
        danger = danger or _is_danger(*more)
        argv += more
        shown += more
    return argv, shown, bool(danger)


def function_argv(item, kwargs):
    """`tb -c MODULE FUNCTION --kwargs k=v …` for an exported function of a mod."""
    mod, _, fn = item["name"].rpartition(".")
    known, argv = {p["name"]: p for p in item["params"]}, ["-c", mod, fn]
    if unknown := next((k for k in kwargs if k not in known), None):
        raise Problem(400, T("{0!r} kennt die Funktion nicht", unknown))
    if missing := next((p["name"] for p in item["params"] if p["required"] and kwargs.get(p["name"]) in (None, "")),
                       None):
        raise Problem(400, T("{0} fehlt", missing))
    pairs = [(k, v if isinstance(v, str) else json.dumps(v)) for k, v in kwargs.items() if v not in (None, "")]
    if any("\0" in v for _, v in pairs):
        raise Problem(400, T("Unerlaubtes Zeichen"))
    shown = list(argv)
    if pairs:
        argv += ["--kwargs", *(f"{k}={v}" for k, v in pairs)]
        shown += ["--kwargs", *(f"{k}={MASK if known[k]['secret'] else v}" for k, v in pairs)]
    return argv, shown


def flow_argv(item, kwargs):
    """`tb -m FLOW --kwargs k=v …`; the values are checked like the ones of a function."""
    argv, shown = function_argv({**item, "name": "." + item["name"]}, kwargs)
    return ["-m", item["name"], *argv[3:]], ["-m", item["name"], *shown[3:]]


# ---------------------------------------------------------------- features

def features():
    """{name: {enabled, version, description, …}} as stored on disk now.

    A fresh reader instead of the process-wide singleton: `tb manifest enable` runs in another process.
    """
    from toolboxv2.utils.system.feature_manager import FeatureManager
    fm = object.__new__(FeatureManager)
    fm.__init__(features_dir=Path(__file__).resolve().parents[2] / "features")
    out = fm.list_features()
    for name, f in out.items():
        spec = fm.features[name]
        f.update(requires=list(spec.requires or []), dependencies=list(spec.dependencies or []),
                 installed=(fm.features_dir / name / ".installed").exists())
    return out


_isaa = [0.0, None]


def isaa_feature():
    """Does the feature loader run isaa? It alone decides that, the manifest does not (localCLI/specs.md B15)."""
    if time.monotonic() - _isaa[0] > 2 or _isaa[1] is None:
        _isaa[:] = time.monotonic(), bool(features().get("isaa", {}).get("enabled"))
    return _isaa[1]


# ---------------------------------------------------------------- runs

def resolve(d, admin):
    """(argv, argv with hidden secrets, info) for {"id", "values", "extra"}, {"function", "values"} or {"flow", "values"}."""
    values = d.get("values") or {}
    if not isinstance(values, dict):
        raise Problem(400, T("values: Objekt erwartet"))
    danger = needs_admin = False
    feature = None
    if d.get("flow"):
        item = C.find(C.load(), "flow", d["flow"])
        if item is None:
            raise Problem(404, T("{0!r} gibt es nicht", d['flow']))
        argv, shown = flow_argv(item, values)
    elif d.get("function"):
        item = C.find(C.load(), "function", d["function"])
        if item is None:
            raise Problem(404, T("{0!r} gibt es nicht", d['function']))
        argv, shown = function_argv(item, values)
        danger = _is_danger(d["function"].rpartition(".")[2])
        needs_admin = item.get("mod", "").startswith("CloudM") and danger or ".Auth." in d["function"]
    else:
        all_entries = entries()
        entry = next((e for e in all_entries if e["id"] == d.get("id")), None)
        if entry is None:
            raise Problem(404, T("{0!r} gibt es nicht", d.get('id')))
        argv, shown, danger = build(entry, values, d.get("extra") or "", {e["name"] for e in all_entries} - {""})
        feature = entry["feature"] if entry["feature"] and not features().get(entry["feature"], {}).get("enabled") else None
        needs_admin = entry["admin"] or any(a.startswith("--delete") for a in argv)
    return argv, shown, {"line": command_line(shown), "danger": danger, "feature": feature,
                         "admin": needs_admin, "allowed": admin or not needs_admin}


class Commands:
    """Runs `tb …` as its own process group: list of arguments, no shell."""

    def __init__(self, store, emit):
        self.store, self.emit, self.live, self.lock = store, emit, {}, threading.RLock()

    def prepare(self, d, admin):
        argv, _, info = resolve(d, admin)
        return argv, info

    def run(self, d, admin):
        argv, info = self.prepare(d, admin)
        if not info["allowed"]:
            raise Problem(403, T(
                "Dafür brauchst du Admin-Rechte: Melde dich an oder verknüpfe dieses Gerät mit deinem Konto"))
        if info["feature"]:
            raise Problem(409, T("Das Feature {0!r} ist aus. Einschalten: tb manifest enable {0}", info["feature"]))
        if info["danger"] and d.get("confirm") != info["line"]:
            raise Problem(428, T("Zur Bestätigung den Befehl eintippen: {0}", info['line']))
        return self.start(argv, info["line"])

    def start(self, argv, line):
        group = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW}
                 if sys.platform == "win32" else {"start_new_session": True})
        p = subprocess.Popen(_python("from toolboxv2.__main__ import main_runner; main_runner()", *argv),
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             encoding="utf-8", errors="replace", bufsize=1, cwd=str(Path.home()),
                             env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1",
                                  "NO_COLOR": "1", "COLUMNS": "120"}, **group)
        r = {"id": new_id(), "kind": "cli", "name": line, "status": "running", "output": None, "error": None,
             "args": {}, "block": None, "seconds": 0, "code": None, "trigger": "button",
             "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "_p": p, "_t": time.monotonic(),
             "_lines": collections.deque(maxlen=KEEP)}
        with self.lock:
            self.live[r["id"]] = r
        reader = threading.Thread(target=self._read, args=(r,), daemon=True)
        reader.start()
        threading.Thread(target=self._wait, args=(r, reader), daemon=True).start()
        return r["id"]

    def _read(self, r):
        for line in r["_p"].stdout:
            text = _ANSI.sub("", line).rstrip("\r\n").split("\r")[-1] + "\n"  # a progress line shows its last state
            if _SPINNER.match(text):
                continue
            r["_lines"].append(text)
            self.emit({"type": "output", "run_id": r["id"], "text": text})

    def _wait(self, r, reader):
        code = r["_p"].wait()
        reader.join(1)  # a service started by the command may keep the pipe open; the command itself is done
        with self.lock:
            self.live.pop(r["id"], None)
            status = "stopped" if r.get("_stop") else "ok" if code == 0 else "error"
            r.update(status=status, code=code, seconds=round(time.monotonic() - r["_t"], 2),
                     output={"type": "text", "value": "".join(list(r["_lines"]))},
                     error=None if status == "ok" else T("Gestoppt") if status == "stopped" else T("Exit-Code {0}", code))
        run = self.public(r)
        self.store.save_run(run)
        self.emit({"type": "result" if status == "ok" else "error", "run_id": r["id"], "status": status, "code": code,
                   "seconds": run["seconds"], "output": run["output"], "error": run["error"]})

    @staticmethod
    def public(r):
        return {k: v for k, v in r.items() if not k.startswith("_")}

    def runs(self):
        with self.lock:
            return [self.public(r) for r in self.live.values()]

    def _get(self, run_id):
        with self.lock:
            r = self.live.get(run_id)
        if r is None:
            raise Problem(404, T("Dieser Lauf ist schon beendet"))
        return r

    def send(self, run_id, text):
        """One line of input for a command that asks something."""
        r = self._get(run_id)
        try:
            r["_p"].stdin.write(str(text) + "\n")
            r["_p"].stdin.flush()
        except (OSError, ValueError):
            raise Problem(409, T("Der Befehl nimmt keine Eingabe mehr an")) from None

    def stop(self, run_id):
        r = self._get(run_id)
        r["_stop"] = True
        self._kill(r["_p"], hard=False)
        threading.Thread(target=self._kill_later, args=(r["_p"],), daemon=True).start()

    def _kill_later(self, p):
        try:
            p.wait(GRACE)
        except subprocess.TimeoutExpired:
            self._kill(p, hard=True)

    @staticmethod
    def _kill(p, hard):
        """The command and what it started, never more: it leads its own process group."""
        if p.poll() is not None:
            return
        if sys.platform == "win32":
            subprocess.run(["taskkill", "/T", *(["/F"] if hard else []), "/PID", str(p.pid)], capture_output=True)
            return
        try:
            os.killpg(p.pid, signal.SIGKILL if hard else signal.SIGTERM)
        except ProcessLookupError:
            get_logger().debug("localUI: command had already ended")

    def close(self):
        with self.lock:
            left = list(self.live.values())
        for r in left:
            r["_stop"] = True
            self._kill(r["_p"], hard=False)
        for r in left:
            self._kill_later(r["_p"])
