"""Blockmodell: pruefen, ausfuehren, als Flow speichern (specs §4, §12)."""
import ast
import operator
import pprint
import re
import time

from ..lang import T
from . import shapes
from . import webrequest as W

MAX_EACH = 1000
FORMATS = ("text", "table", "html")
_VAR = re.compile(r"(?<!\{)\{([A-Za-z_]\w*)\}(?!\})")


class BlockError(Exception):
    def __init__(self, block, message):
        super().__init__(message)
        self.block = block


def _contains(a, b):
    return b in a


def _empty(a, _):
    return a is None or (hasattr(a, "__len__") and len(a) == 0)


OPS = {"eq": operator.eq, "ne": operator.ne, "gt": operator.gt, "lt": operator.lt, "contains": _contains,
       "empty": _empty, "not_empty": lambda a, b: not _empty(a, b)}


def to_bool(x):
    if isinstance(x, str):
        t = x.strip().lower()
        if t not in ("true", "false", "1", "0", "ja", "nein", "yes", "no"):
            raise ValueError(x)
        return t in ("true", "1", "ja", "yes")
    return bool(x)


TYPES = {"str": str, "int": int, "float": float, "bool": to_bool}


def validate(blocks, functions=None, flows=None, name=None):
    errors, ids, values = [], set(), {}

    def err(b, msg):
        errors.append({"block": b.get("id") if isinstance(b, dict) else None, "message": msg})

    def value(b, x, seen, what):
        if not isinstance(x, dict) or len(x) != 1 or next(iter(x)) not in ("value", "ref"):
            err(b, T("{0}: Wert fehlt", what))
        elif "ref" in x and x["ref"] not in seen:
            err(b, T("{0}: {1!r} gibt es an dieser Stelle nicht", what, x['ref']))

    def args(b, seen):
        a = b.get("args", {})
        if not isinstance(a, dict):
            err(b, T("args muss eine Zuordnung sein"))
            return {}
        for k, x in a.items():
            value(b, x, seen, k)
        return a

    def walk(items, seen):
        if not isinstance(items, list):
            errors.append({"block": None, "message": T("Liste von Blöcken erwartet")})
            return
        seen = set(seen)
        for b in items:
            if not isinstance(b, dict) or not isinstance(b.get("id"), str) or not b["id"]:
                err(b, T("Block ohne id"))
                continue
            if b["id"] in ids:
                err(b, T("id {0!r} ist doppelt", b['id']))
            ids.add(b["id"])
            t = b.get("type")
            if not isinstance(b.get("title", ""), str):
                err(b, T("Bezeichnung muss Text sein"))
            if t == "start":
                for i in b.get("inputs", []):
                    if not isinstance(i, dict) or not i.get("name") or i.get("type") not in TYPES:
                        err(b, T("Eingabe braucht Name und Typ"))
                    else:
                        seen.add(f"{b['id']}.{i['name']}")
                continue
            if t in ("function", "flow"):
                a, target = args(b, seen), b.get("target")
                known = functions if t == "function" else flows
                if not target or (known is not None and target not in known):
                    err(b, T("{0!r} gibt es nicht", target))
                elif t == "flow" and target == name:
                    err(b, T("Ein Ablauf darf sich nicht selbst aufrufen"))
                elif t == "function" and known is not None:
                    params = {p["name"]: p["required"] for p in known[target]}
                    for k in a.keys() - params.keys():
                        err(b, T("Parameter {0!r} gibt es nicht", k))
                    for k in [k for k, need in params.items() if need and k not in a]:
                        err(b, T("Parameter {0!r} fehlt", k))
                    for p in known[target]:
                        x = a.get(p["name"])
                        if p.get("shape") and isinstance(x, dict):
                            at = values.get(x["ref"]) if x.get("ref") in seen else b if "value" in x else None
                            for text in shapes.problems(p["shape"], at["value"] if at is not b else x["value"],
                                                        p["name"]) if at else ():
                                err(at, text)
            elif t == "value":
                if "value" not in b:
                    err(b, T("Wert fehlt"))
                else:
                    values[b["id"]] = b
            elif t == "request":
                for k in args(b, seen).keys() - W.FIELDS.keys():
                    err(b, T("{0!r} gibt es in einer Web-Anfrage nicht", k))
            elif t == "text":
                a = args(b, seen)
                if not isinstance(b.get("template"), str):
                    err(b, T("Vorlage fehlt"))
                else:
                    for k in set(_VAR.findall(b["template"])) - set(a):
                        err(b, T("{{{0}}} hat keinen Wert", k))
            elif t == "if":
                if b.get("op") not in OPS:
                    err(b, T("Vergleich {0!r} gibt es nicht", b.get('op')))
                value(b, b.get("left"), seen, "links")
                if b.get("op") not in ("empty", "not_empty"):
                    value(b, b.get("right"), seen, T("rechts"))
                walk(b.get("then", []), seen)
                walk(b.get("else", []), seen)
            elif t == "each":
                value(b, b.get("list"), seen, T("Liste"))
                walk(b.get("do", []), seen | {f"{b['id']}.item"})
            elif t == "output":
                if b.get("format") not in FORMATS:
                    err(b, T("Format {0!r} gibt es nicht", b.get('format')))
                value(b, b.get("content"), seen, T("Inhalt"))
            else:
                err(b, T("Blockart {0!r} gibt es nicht", t))
            seen.add(b["id"])

    walk(blocks, set())
    return errors


def walk(blocks):
    """Every block, outer before inner."""
    for b in blocks:
        yield b
        for k in ("then", "else", "do"):
            yield from walk(b.get(k) or [])


async def run(blocks, args, call, on_block=None, on_step=None):
    """on_step(id, status, value, seconds): "running" before a block, then "ok" or "error"."""
    out = {}

    def tell(*step):
        if on_step:
            on_step(*step)

    def val(x, env):
        return env[x["ref"]] if "ref" in x else x["value"]

    async def one(b, env):
        t = b["type"]
        if t == "start":
            for i in b["inputs"]:
                n = i["name"]
                if n not in args and "default" not in i:
                    raise ValueError(T("Eingabe {0!r} fehlt", n))
                try:
                    env[f"{b['id']}.{n}"] = TYPES[i["type"]](args.get(n, i.get("default")))
                except (TypeError, ValueError):
                    raise ValueError(T("Eingabe {0!r}: {1!r} ist kein {2}", n, args.get(n), i['type'])) from None
            return None
        if t in ("function", "flow"):
            return await call(t, b["target"], {k: val(x, env) for k, x in b.get("args", {}).items()})
        if t == "value":
            return b["value"]
        if t == "request":
            return W.check({k: val(x, env) for k, x in b.get("args", {}).items()})
        if t == "text":
            a = {k: val(x, env) for k, x in b.get("args", {}).items()}
            return _VAR.sub(lambda m: str(a[m[1]]) if m[1] in a else m[0], b["template"])
        if t == "if":
            hit = OPS[b["op"]](val(b["left"], env), val(b.get("right", {"value": None}), env))
            return await seq(b.get("then" if hit else "else", []), env)
        if t == "each":
            items = val(b["list"], env)
            if not isinstance(items, (list, tuple)):
                raise ValueError(T("„Für jedes“ braucht eine Liste"))
            if len(items) > MAX_EACH:
                raise ValueError(T("Höchstens {0} Einträge, es sind {1}", MAX_EACH, len(items)))
            return [await seq(b["do"], {**env, f"{b['id']}.item": x}) for x in items]
        x = val(b["content"], env)
        out.update(type=b["format"], value=x if b["format"] == "table" else str(x))
        return x

    async def seq(items, env):
        env, last = dict(env), None
        for b in items:
            if on_block:
                on_block(b["id"])
            t = time.monotonic()
            tell(b["id"], "running", None, 0)
            try:
                last = env[b["id"]] = await one(b, env)
                tell(b["id"], "ok", last, time.monotonic() - t)
            except BlockError:  # a step inside this one failed and has told so
                tell(b["id"], "error", None, time.monotonic() - t)
                raise
            except Exception as e:
                tell(b["id"], "error", None, time.monotonic() - t)
                raise BlockError(b["id"], str(e) or type(e).__name__) from e
        return last

    last = await seq(blocks, {})
    return out or {"type": "json", "value": last}


def render_flow(name, blocks, title="", by_isaa=False, desc="", timeout=None):
    data = pprint.pformat(blocks, width=110, sort_dicts=False)
    return (f'"""{T("Ablauf aus localUI. Ändern in der Oberfläche: `tb local-ui`.")}"""\n'
            f"NAME = {name!r}\nTITLE = {title!r}\nBY_ISAA = {by_isaa!r}\n"
            + (f"DESC = {desc!r}\n" if desc else "") + (f"TIMEOUT = {timeout!r}\n" if timeout else "") +
            f"BLOCKS = {data}\n\n\n"
            "async def run(app, args_sto=None, **kwargs):\n"
            "    from toolboxv2.tb_core.localUI.blocks import run_flow\n"
            "    return await run_flow(app, NAME, BLOCKS, kwargs)\n")


async def run_flow(app, name, blocks, kwargs):
    """`run()` jeder gespeicherten Datei: Ergebnis als Wert; mit `tb -m <name>` steht es im Terminal."""
    from .runner import call
    out = await run(blocks, kwargs, lambda kind, target, args: call(app, kind, target, args))
    if getattr(app.args_sto, "modi", None) == name:
        print(out["value"])
    return out["value"]


def read_flow(source):
    try:
        found = {n.targets[0].id: ast.literal_eval(n.value) for n in ast.parse(source).body
                 if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
                 and n.targets[0].id in ("NAME", "TITLE", "BY_ISAA", "DESC", "TIMEOUT", "BLOCKS")}
        return {"name": found["NAME"], "title": found["TITLE"], "blocks": found["BLOCKS"],
                "by_isaa": found["BY_ISAA"], **{k.lower(): found[k] for k in ("DESC", "TIMEOUT") if k in found}}
    except (SyntaxError, ValueError, KeyError):
        return None
