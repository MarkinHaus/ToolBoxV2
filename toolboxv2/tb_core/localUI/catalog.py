"""Bestand per ast lesen, nie ausfuehren (specs E15, E22)."""
import ast
import functools
import importlib.util
import json
import os
import re
import threading
import warnings
from pathlib import Path

from ..lang import T, language
from . import shapes
from .blocks import read_flow, to_bool, walk

_SECRET = ("password", "token", "secret", "key")
_TERMINAL = ("prompt_toolkit", "textual", "curses")
# Anbieter, die ohne Schluessel <NAME>_API_KEY nicht antworten (env-template)
_PROVIDERS = ("openai", "anthropic", "gemini", "deepseek", "groq", "openrouter", "minimax", "zai", "inception",
              "cerebras", "mistral")


def _str(node, names):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return names.get(node.id) if isinstance(node, ast.Name) else None


def _doc(node):
    return (ast.get_docstring(node) or "").strip().split("\n")[0].strip()


def _params(fn, skip):
    a = fn.args
    pos = a.posonlyargs + a.args
    pairs = list(zip(pos, [None] * (len(pos) - len(a.defaults)) + list(a.defaults))) + \
        list(zip(a.kwonlyargs, a.kw_defaults))
    out = []
    for arg, default in pairs:
        typ = ast.unparse(arg.annotation) if arg.annotation else ""
        if arg.arg in skip or typ.strip("'\"") == "App":
            continue
        try:
            value = ast.literal_eval(default) if default is not None else None
        except ValueError:
            value = None
        text = not typ or "str" in typ
        out.append({"name": arg.arg, "type": typ, "required": default is None, "default": value,
                    "secret": text and any(s in arg.arg.lower() for s in _SECRET)})
    return out


def _item(kind, name, **kw):
    return {"kind": kind, "name": name, "title": name, "desc": "", "mod": None, "params": [], "callable": True,
            "reason": None, "terminal": False, "command": None, **kw}


def _registrations(tree):
    """How this file registers functions: names that stand for app.tb, and names that already carry its arguments."""
    makers, ready = {"export"}, {}
    for n in tree.body:
        if not (isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)):
            continue
        name, v = n.targets[0].id, n.value
        if isinstance(v, ast.Attribute) and v.attr == "tb":
            makers.add(name)
        elif isinstance(v, ast.Call) and isinstance(v.func, ast.Name) and v.func.id in makers:
            ready[name] = v
    return makers, ready


def _unusable(kw):
    """Why nobody can start this function by hand, or None."""
    on = lambda k: isinstance(kw.get(k), ast.Constant) and bool(kw[k].value)  # noqa: E731
    if on("websocket_handler"):
        return T("Nur für WebSocket-Verbindungen")
    return T("Läuft nur beim Beenden der ToolBox") if on("exit_f") else None


def _request(fn, kw):
    """What a function with a web request asks for, or None: {"needed", "level"}.

    needed: it does not work without one. level: only for signed-in people from this level on; most set none."""
    a = fn.args
    pos = a.posonlyargs + a.args
    if not any(x.arg == "request" for x in pos + a.kwonlyargs):
        return None
    free = {x.arg for x in pos[len(pos) - len(a.defaults):]} | \
        {x.arg for x, d in zip(a.kwonlyargs, a.kw_defaults) if d is not None}
    try:
        level = int(ast.literal_eval(kw["level"])) if "level" in kw else 0
    except (TypeError, ValueError):
        level = 1  # not readable here: ask for a sign-in instead of leaving it open
    return {"needed": "request" not in free or _reads_request(fn), "level": max(level, 0)}


def _reads_request(fn):
    """An optional request that is read without asking first whether there is one."""
    asked = {"request", "not request", "request is None", "request is not None"}
    tests = [t for n in ast.walk(fn) if isinstance(n, (ast.If, ast.IfExp, ast.BoolOp))
             for t in (n.values if isinstance(n, ast.BoolOp) else [n.test])]
    return any(isinstance(n, ast.Attribute) and getattr(n.value, "id", "") == "request" for n in ast.walk(fn)) \
        and not any(ast.unparse(t) in asked for t in tests)


def _entry(fn, owner, name, kw, reason=None):
    """Catalog item of a registered function. fn: None if its source is somewhere else."""
    params, request = (_params(fn, {"self", "app", "request"}), _request(fn, kw)) if fn else ([], None)
    if request:
        params.append({"name": "request", "type": "dict", "required": False, "default": None, "secret": False})
    reason = reason or _unusable(kw)
    return _item("function", f"{owner}.{name}", title=name, mod=owner, desc=_doc(fn) if fn else "", params=params,
                 request=request, callable=not reason, reason=reason)


def _tools(tree):
    """(name, method or None) of the older way: a class lists its methods in self.tools."""
    for c in [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]:
        methods = {n.name: n for n in c.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
        for n in ast.walk(c):
            d = n.value if isinstance(n, ast.Assign) and getattr(n.targets[0], "attr", "") == "tools" \
                else n.value if isinstance(n, ast.keyword) and n.arg == "tool" else None
            inner = [x for x in ast.walk(d) if isinstance(x, ast.Dict)] if isinstance(d, ast.Dict) else []
            for k, v in [(k, v) for x in inner for k, v in zip(x.keys, x.values)]:
                name = _str(k, {})
                if name and name.lower() not in ("all", "name") and isinstance(v, ast.Attribute) \
                        and getattr(v.value, "id", "") == "self":
                    yield name, methods.get(v.attr)


def _functions(tree, names, mod, stem):
    """Everything the file registers. stem: its module name, the owner when a decorator names none."""
    makers, ready = _registrations(tree)
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for d in fn.decorator_list:
            call = ready.get(d.id) if isinstance(d, ast.Name) else d
            if not isinstance(call, ast.Call):
                continue
            kw = {k.arg: k.value for k in call.keywords}
            if "mod_name" not in kw and getattr(call.func, "id", "") not in makers and getattr(call.func, "attr", "") != "tb":
                continue
            if getattr(kw.get("test_only"), "value", False):
                continue
            named = kw.get("name", call.args[0] if call.args else None)
            owner = (_str(kw["mod_name"], names) or mod) if "mod_name" in kw else stem
            reason = None
            if "mod_name" not in kw and fn.args.args and fn.args.args[0].arg == "self":
                reason = T("Ohne Mod angemeldet: mod_name fehlt")  # nobody knows the object it belongs to
            yield fn, _entry(fn, owner, _str(named, names) or fn.name, kw, reason)
    for name, fn in _tools(tree):
        yield fn, _entry(fn, mod, name, {})


def constants(tree):
    return {n.targets[0].id: n.value.value for n in tree.body if isinstance(n, ast.Assign)
            and isinstance(n.targets[0], ast.Name) and isinstance(n.value, ast.Constant)
            and isinstance(n.value.value, str)}


def _terminal(tree):
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "input":
            return True
        mods = [a.name for a in n.names] if isinstance(n, ast.Import) else \
            [n.module or ""] if isinstance(n, ast.ImportFrom) else []
        if any(m.split(".")[0] in _TERMINAL for m in mods):
            return True
    return False


def _web_app(tree):
    """(Variable, Titel) der FastTB-App dieser Datei oder None."""
    for n in tree.body:
        if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call) and isinstance(n.targets[0], ast.Name) \
                and getattr(n.value.func, "id", getattr(n.value.func, "attr", "")) == "FastTB":
            title = next((_str(k.value, {}) for k in n.value.keywords if k.arg == "title"), None)
            return n.targets[0].id, title
    return None


def parse(text):
    """Quelltext -> Baum; SyntaxError oder ValueError mit einem Satz fuer Menschen."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            return ast.parse(text)
    except SyntaxError as e:
        raise ValueError(T("Zeile {0}: {1}", e.lineno, e.msg)) from None


_cache, _lock = {}, threading.RLock()


def _cached(p, tag, make):
    """Ergebnis je Datei behalten, bis sie sich aendert."""
    st = p.stat()
    stamp, key = (st.st_mtime_ns, st.st_size, language()), (str(p), tag)   # reasons are texts
    hit = _cache.get(key)
    if hit is None or hit[0] != stamp:
        hit = _cache[key] = stamp, make(p.read_text(encoding="utf-8-sig"))
    return hit[1]


_shapes = shapes.Reader(_cached)
_CLASS = re.compile(r"\bLiteral\[|\b(?!(?:Any|None|Optional|Union|List|Dict|Set|Tuple|Callable|App|RequestData|True|False)\b)[A-Z]\w+")


def _shaped(params, path):
    """Parameters that take a class or a choice also say what is in it. Not cached: the class may be in another file."""
    out = []
    for p in params:
        shape = _shapes.of(p["type"], path) if _CLASS.search(p["type"]) else None
        out.append({**p, "shape": shape} if shape and shapes.interesting(shape) else p)
    return out


def _mod_main(text):
    tree = parse(text)
    return constants(tree), _doc(tree)


def _stem(path):
    return path.parent.name if path.name == "__init__.py" else path.stem


def _registers(text):
    return any(k in text for k in ("mod_name", "@export", ".tb(", ".tools", "tool="))


def _mod_file(names, mod, stem, text):
    if not _registers(text) and "FastTB(" not in text:
        return [], None
    tree = parse(text)
    return [i for _, i in _functions(tree, {**names, **constants(tree)}, mod, stem)], _web_app(tree)


def _flow_file(text):
    tree = parse(text)
    names = constants(tree)
    run = next((n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == "run"),
               None)
    if not names.get("NAME") or not run:
        return None
    name, term, own = names["NAME"], _terminal(tree), read_flow(text)
    params = _params(run, {x.arg for x in run.args.args[:2]})
    if own:
        params = [{"name": i["name"], "type": i["type"], "required": "default" not in i, "default": i.get("default"),
                   "secret": i["type"] == "str" and any(s in i["name"].lower() for s in _SECRET)}
                  for b in own["blocks"] if b.get("type") == "start" for i in b["inputs"]]
    limit = next((n.value.value for n in tree.body if isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant)
                  and getattr(n.targets[0], "id", "") == "TIMEOUT"), None)      # seconds, for a flow that takes longer
    more = ({"timeout": limit} if type(limit) in (int, float) and 0 < limit <= 86400 else {}) if not own else {"blocks": True, "by_isaa": own["by_isaa"], "timeout": own.get("timeout"),
                               "steps": sum(1 for _ in walk(own["blocks"])),
                               "uses": sorted({b["target"] for b in walk(own["blocks"]) if b.get("target")})}
    return _item("flow", name, title=names.get("TITLE") or name, desc=own.get("desc", "") if own else _doc(tree), params=params,
                 callable=not term, terminal=term, reason=T("Braucht ein Terminal") if term else None,
                 command=f"tb -m {name}", **more)


def _full_doc(node):
    return (ast.get_docstring(node) or "").strip()


def _described(names, mod, stem, text):
    """{function: full docstring, return type, place}; line and end count from 1 and include the decorators."""
    out = {}
    if not _registers(text):
        return out
    tree = parse(text)
    for fn, item in _functions(tree, {**names, **constants(tree)}, mod, stem):
        if fn is None or item["name"] in out:
            continue
        out[item["name"]] = {"doc": _full_doc(fn), "returns": ast.unparse(fn.returns) if fn.returns else "",
                             "is_async": isinstance(fn, ast.AsyncFunctionDef),
                             "line": min([fn.lineno, *(d.lineno for d in fn.decorator_list)]), "end": fn.end_lineno}
    return out


def files(item):
    """{relative name: path} of everything that belongs to a mod."""
    main = Path(item["path"])
    if main.name != "__init__.py":
        return {main.name: main}
    rest = [f for f in sorted(main.parent.rglob("*.py")) if f != main and "tests" not in f.parts]
    return {f.relative_to(main.parent).as_posix(): f for f in [main, *rest]}


def detail(cat, item):
    """What a mod offers, with whole docstrings: read on demand, the catalog only holds first lines."""
    found, places, main = {}, files(item), Path(item["path"])
    names = _cached(main, "mod", _mod_main)[0]
    for rel, f in places.items():
        try:
            for name, d in _cached(f, ("doc", item["name"], tuple(sorted(names.items()))),
                                   functools.partial(_described, names, item["name"], _stem(f))).items():
                found.setdefault(name, {**d, "file": rel})
        except (OSError, ValueError):  # the catalog already lists files that do not parse
            continue
    known = [i for i in cat["items"] if i["kind"] == "function" and i["load"] == item["load"] and i["name"] in found]
    return {"doc": _cached(main, "maindoc", lambda text: _full_doc(parse(text))), "files": list(places),
            "functions": [{"name": i["name"], **found[i["name"]]} for i in known]}


def read(roots):
    items, errors, seen = [], [], set()

    def attempt(p, tag, make):
        try:
            return _cached(p, tag, make), None
        except (OSError, ValueError) as e:  # UnicodeDecodeError ist ein ValueError
            errors.append({"path": str(p), "message": str(e)})
            return None, str(e)

    for r in roots:
        src, mods, flows = r["source"], Path(r["mods"]), Path(r["flows"])
        own = r.get("own", src == "home")

        def add(item, path, base):
            key = item["kind"], item["name"]
            if key in seen:
                return False
            seen.add(key)
            # Im Quell-Checkout liegen eigene Ablaeufe neben denen des Pakets.
            source = "home" if own and item.get("blocks") else src
            items.append({**item, "source": source, "editable": own, "path": str(path),
                          "rel": path.relative_to(base).as_posix()})
            return True

        def hidden(p, name):
            errors.append({"path": str(p), "message": T("{0!r} gibt es schon, dieser Eintrag wird nicht benutzt", name)})

        for p in sorted(mods.iterdir()) if mods.is_dir() else []:
            main = p / "__init__.py" if p.is_dir() else p
            if main.suffix != ".py" or not main.is_file() or p.name.startswith(("_", ".")):
                continue
            found, err = attempt(main, "mod", _mod_main)
            if err:
                if src != "extern":  # dort liegen Mods und Flows gemischt, der Flow-Teil meldet es
                    add(_item("mod", p.stem, mod=p.stem, load=p.stem, callable=False, reason=err), main, mods)
                continue
            names, doc = found
            mod = names.get("Name") or names.get("NAME") or p.stem
            if src == "extern" and "Name" not in names and "name" not in names:
                continue
            if not add(_item("mod", mod, mod=mod, load=p.stem, desc=doc), main, mods):
                hidden(main, mod)
                continue
            files = [main]
            if p.is_dir():
                files += [f for f in sorted(p.rglob("*.py")) if f != main and "tests" not in f.parts]
            key = "fn", mod, tuple(sorted(names.items()))
            for f in files:
                found, _ = attempt(f, key, functools.partial(_mod_file, names, mod, _stem(f)))
                if not found:
                    continue
                for fn in found[0]:
                    add({**fn, "params": _shaped(fn["params"], f), "load": p.stem}, f, mods)
                if found[1]:
                    rel = f.relative_to(mods).with_suffix("").parts
                    parts = rel[:-1] if rel[-1] in ("__init__", "app") else rel
                    add(_item("app", ".".join(parts), title=found[1][1] or parts[-1], mod=mod, desc=doc,
                              module=".".join(rel), attr=found[1][0]), f, mods)
        for p in sorted(flows.rglob("*.py")) if flows.is_dir() else []:
            if p.name.startswith("_"):
                continue
            flow, err = attempt(p, "flow", _flow_file)
            if err:
                add(_item("flow", p.stem, callable=False, reason=err), p, flows)
            elif flow and not add(flow, p, flows):
                hidden(p, flow["name"])
    return {"items": items, "errors": errors}


def load():
    """Alles, was die App kennt: die Orte aus code_paths plus die App-Registry (feature.yaml)."""
    from toolboxv2.utils.system.code_paths import roots
    from toolboxv2.utils.system.user_apps import all_user_apps
    with _lock:
        cat = read(roots())
    mounted = [a for a in all_user_apps() if a["mount"]]
    apps = [{**_item("app", a["name"], title=a["label"], desc=a["description"], mod=a["name"]),
             "source": "package", "editable": False, "path": "", "rel": a["name"], "registry": True}
            for a in mounted]
    known = {str(a["mount"]["module"]) for a in mounted}
    cat["items"] = apps + [i for i in cat["items"]
                           if i["kind"] != "app" or f"toolboxv2.mods.{i['module']}" not in known]
    return cat


def templates():
    """Mod-Vorlagen des ModManagers, gelesen ohne CloudM zu laden: [{"name", "desc"}]."""
    def make(text):
        node = next(n for n in parse(text).body if isinstance(n, ast.Assign)
                    and getattr(n.targets[0], "id", "") == "MODULE_TEMPLATES")
        return [{"name": k, "desc": v["description"]} for k, v in ast.literal_eval(node.value).items()]
    from toolboxv2.utils.system.code_paths import PACKAGE
    return _cached(PACKAGE / "mods" / "CloudM" / "ModManager.py", "templates", make)


def find(cat, kind, name):
    return next((i for i in cat["items"] if (i["kind"], i["name"]) == (kind, name)), None)


def convert(param, value):
    """Text aus einem Formular in den Typ des Parameters. ValueError mit einem Satz."""
    shape = param.get("shape")
    if shape and isinstance(value, str):
        return _chosen(param["name"], shape, value)
    words = set(re.findall(r"\w+", param["type"].lower()))
    if not isinstance(value, str) or not words or "str" in words or "any" in words:
        return value
    for word, to in (("bool", to_bool), ("int", int), ("float", float)):
        if word in words:
            try:
                return to(value)
            except ValueError:
                raise ValueError(T("{0}: {1!r} ist kein {2}", param['name'], value, word)) from None
    if words & {"list", "dict", "tuple", "set"}:
        try:
            return json.loads(value)
        except ValueError:
            raise ValueError(T("{0}: JSON erwartet, z. B. [1, 2] oder {{\"a\": 1}}", param['name'])) from None
    return value


def _chosen(name, shape, text):
    """Text for a parameter with a shape: one of the choices, or the fields as JSON."""
    if shape["kind"] == "enum":
        for x in shape["options"]:
            if str(x) == text:
                return x
        value = text
    else:
        try:
            value = json.loads(text)
        except ValueError:
            if shape.get("open"):
                return text
            raise ValueError(T("{0}: JSON erwartet, z. B. [1, 2] oder {{\"a\": 1}}", name)) from None
    if wrong := shapes.problems(shape, value, name):
        raise ValueError(wrong[0])
    return value


def arguments(item, args):
    """Formularwerte pruefen und umwandeln. ValueError mit einem Satz."""
    if not isinstance(args, dict):
        raise ValueError(T("args muss eine Zuordnung sein"))
    params = {p["name"]: p for p in item["params"]}
    if extra := args.keys() - params.keys():
        raise ValueError(T("Parameter {0!r} gibt es nicht", sorted(extra)[0]))
    if missing := [n for n, p in params.items() if p["required"] and n not in args]:
        raise ValueError(T("Parameter {0!r} fehlt", missing[0]))
    return {n: convert(params[n], x) for n, x in args.items()}


def isaa_problem():
    """None, wenn isaa bereit ist, sonst Grund und naechster Schritt (specs §4b)."""
    if importlib.util.find_spec("numpy") is None:
        return T("isaa ist nicht installiert: pip install \"toolboxv2[isaa]\"")
    model = os.getenv("FASTMODEL", "ollama/llama3.1")
    key = f"{model.split('/')[0].upper()}_API_KEY"
    if model.split("/")[0] in _PROVIDERS and not os.getenv(key):
        return T("Das Modell {0} braucht {1} in der .env", model, key)
    return None


def hide_isaa(cat):
    def text(x):
        return str({k: v for k, v in x.items() if k not in ("path", "by_isaa")}).lower()

    def keep(i):
        return i["source"] == "home" and i["mod"] != "isaa" or "isaa" not in text(i)
    def clean(i):
        return {**i, "uses": [u for u in i["uses"] if "isaa" not in u.lower()]} if "uses" in i else i
    return {"items": [clean(i) for i in cat["items"] if keep(i)],
            "errors": [e for e in cat["errors"] if "isaa" not in str(e).lower()]}
