"""Write one exported function into the source of an own mod. Text in, text out; nothing is executed."""
import ast
import keyword
import re
import textwrap

from ..lang import T
from . import catalog as C

TYPES = ("str", "int", "float", "bool", "list", "dict")
_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}")
_RESERVED = ("app", "self", "request")


class Taken(Exception):
    """The name already means something in this file."""


def new_mod(name):
    return (f'"""{T("Eigene Funktionen aus der Werkstatt.")}"""\nfrom toolboxv2 import get_app\n\nName = {name!r}\n'
            f'version = "0.0.1"\nexport = get_app(f"{{Name}}.Export").tb\n')


def _bound(tree):
    """All names the top level of a file defines."""
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            yield n.name
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            yield from ((a.asname or a.name).split(".")[0] for a in n.names)
        else:
            yield from (x.id for x in ast.walk(n) if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Store))


def _export(tree):
    """Name of the variable that holds `get_app(…).tb`, None if this mod has none."""
    for n in tree.body:
        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and isinstance(n.value, ast.Attribute) \
                and n.value.attr == "tb":
            return n.targets[0].id
    return None


def _signature(params):
    if not isinstance(params, list) or not all(isinstance(p, dict) for p in params):
        raise ValueError(T("Eingaben: Liste erwartet"))
    need, rest, seen = [], [], set()
    for p in params:
        name, typ = p.get("name"), p.get("type")
        if not isinstance(name, str) or not _WORD.fullmatch(name) or keyword.iskeyword(name):
            raise ValueError(T("Eingabe {0!r}: Buchstaben, Ziffern und _, nicht mit einer Ziffer beginnend", name))
        if name in seen or name in _RESERVED:
            raise ValueError(T("Eingabe {0!r} ist {1}", name, T("doppelt") if name in seen else T("vergeben")))
        if typ not in TYPES:
            raise ValueError(T("Eingabe {0!r}: Art {1!r} gibt es nicht", name, typ))
        seen.add(name)
        if "default" in p:
            rest.append(f"{name}: {typ} = {C.convert({'name': name, 'type': typ}, p['default'])!r}")
        else:
            need.append(f"{name}: {typ}")
    return need + rest


def add_function(source, mod, name, desc, params, code):
    if not isinstance(code, str) or not code.strip():
        raise ValueError(T("Der Code fehlt"))
    tree = C.parse(source)
    if name in _bound(tree):
        raise Taken(T("{0!r} ist in {1} schon vergeben", name, mod))
    inputs, export, names = _signature(params), _export(tree), C.constants(tree)
    body = textwrap.indent(textwrap.dedent(code).strip("\n"), "    ")

    def build(async_, app):
        doc = desc.strip().replace("\\", "\\\\").replace('"', '\\"')
        head = (f"@{export or '_export'}(mod_name={'Name' if names.get('Name') == mod else repr(mod)}, "
                f"version={'version' if 'version' in names else repr('0.0.1')})\n"
                f"{'async ' if async_ else ''}def {name}({', '.join((['app'] if app else []) + inputs)}):\n"
                + (f'    """{doc}"""\n' if doc else ""))
        return head, head + body + "\n"

    head, text = build(True, True)
    try:
        fn = ast.parse(text).body
    except SyntaxError as e:
        raise ValueError(T("Zeile {0}: {1}", max(1, (e.lineno or 1) - head.count(chr(10))), e.msg)) from None
    if len(fn) != 1:
        raise ValueError(T("Der Code verlässt die Funktion"))
    parts = list(ast.walk(fn[0]))
    waits = any(isinstance(n, (ast.Await, ast.AsyncFor, ast.AsyncWith)) for n in parts)
    text = build(waits, any(isinstance(n, ast.Name) and n.id == "app" for n in parts))[1]
    if export is None:
        text = f"from toolboxv2 import get_app as _get_app\n\n_export = _get_app({mod + '.Export'!r}).tb\n\n\n" + text
    result = source.rstrip() + "\n\n\n" + text
    C.parse(result)
    return result
