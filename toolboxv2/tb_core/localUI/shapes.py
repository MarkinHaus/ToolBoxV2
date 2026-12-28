"""What a parameter wants, read from the source without running it: fields of a class, choices, lists of them.

shape: {"kind": "str" | "int" | "float" | "bool" | "json"}
       {"kind": "enum", "name", "options": [value, …]}
       {"kind": "list", "of": shape} | {"kind": "dict", "of": shape}
       {"kind": "object", "name", "desc", "fields": [{"name", "type", "required", "default"?, "desc", "shape"}]}
"optional": True where None is fine too, "open": True where other types are as well (`dict | Config`).
build() turns the plain value into the real object when the function is called.
"""
import ast
import dataclasses
import enum
import functools
import inspect
import re
import sys
import types
import typing
from pathlib import Path
from ..lang import T

DEPTH = 5       # classes inside classes; one that holds itself ends here
_PLAIN = {"str": "str", "int": "int", "float": "float", "bool": "bool"}
_LISTS = {"list", "List", "set", "Set", "tuple", "Tuple", "Sequence", "Iterable", "frozenset"}
_DICTS = {"dict", "Dict", "Mapping", "MutableMapping"}
_NOT_MADE_HERE = {"App", "Request", "RequestData", "Result", "ApiResult", "Callable", "Awaitable", "type", "Type"}
_JSON = {"kind": "json"}
_NOTHING = object()


def _name(node):
    return node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute) else ""


def _literal(node):
    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError, MemoryError):
        return _NOTHING


def _table(text):
    """{"classes": {name: ClassDef}, "from": {name: (module, level, original name)}} of one file."""
    tree, classes, origin = ast.parse(text), {}, {}
    for n in ast.walk(tree):
        if isinstance(n, ast.ClassDef):
            classes.setdefault(n.name, n)
        elif isinstance(n, ast.ImportFrom):
            for a in n.names:
                origin[a.asname or a.name] = (n.module or "", n.level, a.name)
    return {"classes": classes, "from": origin}


def _file_of(module, level, here):
    """Source file of an import. Looked up by path only: importing a package would run its code."""
    parts = [p for p in module.split(".") if p]
    if level:
        base = here.parent
        for _ in range(level - 1):
            base = base.parent
        places = [base]
    else:
        from toolboxv2.utils.system.code_paths import PACKAGE, roots
        places = [Path(PACKAGE).parent, *(Path(p) for p in sys.path if p)]
        if parts[:2] == ["toolboxv2", "mods"]:
            places, parts = [Path(r["mods"]) for r in roots()], parts[2:]
    for p in places:
        p = p.joinpath(*parts)
        for f in (p.with_suffix(".py") if parts else p / "__init__.py", p / "__init__.py"):
            if f.is_file():
                return f
    return None


class Reader:
    """cached(path, tag, make) keeps the result of make(text) until the file changes."""

    def __init__(self, cached):
        self._table = lambda path: cached(path, "classes", _table)

    def _find(self, name, path, hops=4):
        """(ClassDef, file) or None; follows re-exports."""
        try:
            t = self._table(path)
        except (OSError, ValueError, SyntaxError):
            return None
        if name in t["classes"]:
            return t["classes"][name], path
        if hops and name in t["from"]:
            module, level, original = t["from"][name]
            f = _file_of(module, level, path)
            if f and f != path:
                return self._find(original, f, hops - 1)
        return None

    def of(self, annotation, path):
        """Shape of an annotation as text."""
        try:
            return self._shape(ast.parse(annotation, mode="eval").body, Path(path), DEPTH)
        except SyntaxError:
            return _JSON

    def _shape(self, node, path, depth):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            try:
                return self._shape(ast.parse(node.value, mode="eval").body, path, depth)
            except SyntaxError:
                return _JSON
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            return self._any([node.left, node.right], path, depth)
        if isinstance(node, ast.BoolOp):            # `int or None`, written as if it were a union
            return self._any(node.values, path, depth)
        if isinstance(node, ast.Subscript):
            head, inner = _name(node.value), node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
            if head == "Optional":
                return {**self._shape(inner[0], path, depth), "optional": True}
            if head == "Union":
                return self._any(inner, path, depth)
            if head == "Annotated":
                return self._shape(inner[0], path, depth)
            if head == "Literal":
                values = [_literal(x) for x in inner]
                return _JSON if _NOTHING in values else {"kind": "enum", "name": "", "options": values}
            if head in _LISTS and not (head.lower() == "tuple" and len(inner) > 1 and _name(inner[1])):
                return {"kind": "list", "of": self._shape(inner[0], path, depth)}
            if head in _DICTS and len(inner) == 2:
                return {"kind": "dict", "of": self._shape(inner[1], path, depth)}
            return _JSON
        name = _name(node)
        if name in _PLAIN:
            return {"kind": _PLAIN[name]}
        if name in _LISTS:
            return {"kind": "list", "of": _JSON}
        if name in _DICTS:
            return {"kind": "dict", "of": _JSON}
        if name and depth and name not in _NOT_MADE_HERE and (hit := self._find(name, path)):
            return self._class(*hit, depth - 1)
        return _JSON

    def _any(self, nodes, path, depth):
        """Union: the first part that says most; None makes it optional."""
        flat = [x for n in nodes for x in ([n.left, n.right] if isinstance(n, ast.BinOp) else [n])]
        real = [n for n in flat if not (isinstance(n, ast.Constant) and n.value is None)]
        found = [self._shape(n, path, depth) for n in real] or [_JSON]
        best = next((s for s in found if s["kind"] in ("object", "enum")), None) or \
            next((s for s in found if s["kind"] != "json"), found[0])
        return {**best, **({"optional": True} if len(real) < len(flat) else {}), **({"open": True} if len(real) > 1 else {})}

    def _class(self, cls, path, depth):
        chain, names = self._chain(cls, path)
        desc = (ast.get_docstring(cls) or "").strip().split("\n")[0]
        if any(n.endswith(("Enum", "Flag")) for n in names):
            values = [_literal(s.value) for c, _ in chain for s in c.body
                      if isinstance(s, ast.Assign) and not _name(s.targets[0]).startswith("_")]
            return {"kind": "enum", "name": cls.name, "options": values} if values and _NOTHING not in values else _JSON
        declared = names & {"BaseModel", "BaseSettings", "TypedDict", "NamedTuple", "RootModel"} or any(
            _name(d.func if isinstance(d, ast.Call) else d) == "dataclass" for c, _ in chain for d in c.decorator_list)
        if "RootModel" in names:
            return _JSON
        init = next((s for c, _ in chain for s in c.body if isinstance(s, ast.FunctionDef) and s.name == "__init__"), None)
        fields = {}
        if init is not None:
            at = next(p for c, p in chain if init in c.body)
            for f in self._parameters(init, at, depth):
                fields[f["name"]] = f
        elif declared:
            for c, p in reversed(chain):
                for s in c.body:
                    if isinstance(s, ast.AnnAssign) and (f := self._field(s, p, depth)):
                        fields[f["name"]] = f
        else:
            return _JSON
        return {"kind": "object", "name": cls.name, "desc": desc, "fields": list(fields.values())}

    def _chain(self, cls, path):
        """[(ClassDef, file)] from the class up, and the names of all bases, also of those that cannot be read."""
        chain, names, todo = [], set(), [(cls, path)]
        while todo and len(chain) < 20:
            c, p = todo.pop(0)
            if any(c is x for x, _ in chain):
                continue
            chain.append((c, p))
            for b in c.bases:
                n = _name(b.value if isinstance(b, ast.Subscript) else b)
                names.add(n)
                if n not in ("BaseModel", "Enum", "TypedDict", "NamedTuple") and (hit := self._find(n, p)):
                    todo.append(hit)
        return chain, names

    def _made(self, name, annotation, default, path, depth, desc=""):
        f = {"name": name, "type": ast.unparse(annotation) if annotation else "", "required": default is None,
             "desc": desc, "shape": self._shape(annotation, path, depth) if annotation else _JSON}
        if default is not None and (v := _literal(default)) is not _NOTHING:
            f["default"] = list(v) if isinstance(v, (set, tuple)) else v
        return f

    def _parameters(self, init, path, depth):
        a = init.args
        pos = (a.posonlyargs + a.args)[1:]
        pairs = [*zip(pos, [None] * (len(pos) - len(a.defaults)) + a.defaults[-len(pos):] if pos else []),
                 *zip(a.kwonlyargs, a.kw_defaults)]
        return [self._made(x.arg, x.annotation, d, path, depth) for x, d in pairs]

    def _field(self, s, path, depth):
        name = _name(s.target)
        if not name or name.startswith("_") or name == "model_config" or "ClassVar" in ast.unparse(s.annotation):
            return None
        v = s.value
        if not (isinstance(v, ast.Call) and _name(v.func) in ("Field", "field")):
            return self._made(name, s.annotation, v, path, depth)
        kw = {k.arg: k.value for k in v.keywords}
        if _literal(kw.get("init", ast.Constant(True))) is False:
            return None
        default = kw.get("default") or (v.args[0] if v.args else None)
        if isinstance(default, ast.Constant) and default.value is ...:
            default = None
        text = _literal(kw["description"]) if "description" in kw else ""
        f = self._made(name, s.annotation, default, path, depth, text if isinstance(text, str) else "")
        f["required"] = default is None and "default_factory" not in kw
        alias = _literal(kw["alias"]) if "alias" in kw else None
        return {**f, "name": alias} if isinstance(alias, str) else f


def interesting(shape):
    """More to it than a text field or free JSON."""
    return shape["kind"] in ("object", "enum") or shape["kind"] in ("list", "dict") and interesting(shape["of"])


def problems(shape, value, at=""):
    """[sentence] about what is wrong with a fixed value, before anything runs."""
    kind = shape["kind"]
    if value is None and shape.get("optional") or kind == "json" or shape.get("open"):
        return []
    where = f"{at}: " if at else ""
    if kind == "object":
        if not isinstance(value, dict):
            return [T("{0}Felder von {1} erwartet", where, shape['name'])]
        out, known = [], {f["name"]: f for f in shape["fields"]}
        for n, f in known.items():
            path = f"{at}.{n}" if at else n
            if n in value:
                out += problems(f["shape"], value[n], path)
            elif f["required"]:
                out.append(T("{0} fehlt", path))
        return out
    if kind == "enum":
        return [] if value in shape["options"] else [T("{0}{1!r} steht nicht zur Wahl", where, value)]
    if kind in ("list", "dict"):
        if not isinstance(value, list if kind == "list" else dict):
            return [T("{0}{1} erwartet", where, T("Liste") if kind == 'list' else T("Zuordnung"))]
        items = enumerate(value, 1) if kind == "list" else value.items()
        return [p for k, x in items for p in problems(shape["of"], x, f"{at}[{k}]" if at else f"[{k}]")]
    ok = {"str": isinstance(value, str), "bool": isinstance(value, bool),
          "int": isinstance(value, int) and not isinstance(value, bool),
          "float": isinstance(value, (int, float)) and not isinstance(value, bool)}[kind]
    return [] if ok else [T("{0}{1} erwartet", where, {"str": "Text", "bool": T("Ja oder Nein"), "int": T("ganze Zahl"),
                                                             "float": T("Zahl")}[kind])]


# ---------------------------------------------------------------- at the call

_BUILTIN = {str, int, float, bool, bytes, list, dict, set, frozenset, tuple, type(None), object, typing.Any}


def _classes(hint):
    """Classes in an annotation that a plain JSON value is not yet."""
    args = typing.get_args(hint)
    if typing.get_origin(hint) is typing.Literal:
        return
    if args:
        for a in args:
            yield from _classes(a)
    elif isinstance(hint, type) and hint not in _BUILTIN:
        yield hint


@functools.lru_cache(256)
def _hints(fn):
    fn = inspect.unwrap(fn)
    try:
        hints = typing.get_type_hints(fn)
    except Exception:           # an annotation only the type checker knows must not stop the call
        hints = {k: v for k, v in getattr(fn, "__annotations__", {}).items() if not isinstance(v, str)}
    return {k: v for k, v in hints.items() if k != "return" and any(c.__name__ not in _NOT_MADE_HERE for c in _classes(v))}


def build(fn, args):
    """args with real objects where the function names a class and the value is still plain. ValueError with a sentence."""
    if fn is None:
        return args
    out = dict(args)
    for name, hint in _hints(fn).items():
        if name in out and isinstance(out[name], (dict, list, str, int, float)):
            out[name] = _make(hint, out[name], name)
    return out


def _make(hint, value, at):
    if isinstance(hint, types.UnionType) or typing.get_origin(hint) is typing.Union:
        parts = [a for a in typing.get_args(hint) if a is not type(None)]
        if any(a in _BUILTIN and isinstance(a, type) and type(value) is a or typing.get_origin(a) is type(value) for a in parts):
            return value        # the function takes it as it is
        errors = []
        for a in parts:
            try:
                return _make(a, value, at)
            except ValueError as e:
                errors.append(e)
        raise errors[0]
    if _by_hand(hint) and isinstance(value, dict):
        try:
            return hint(**build(hint.__init__, value))
        except (TypeError, ValueError) as e:
            raise ValueError(f"{at}: {str(e).replace(hint.__name__ + '.__init__() ', '')}") from None
    from pydantic import ConfigDict, PydanticSchemaGenerationError, TypeAdapter, ValidationError
    try:
        try:
            adapter = TypeAdapter(hint, config=ConfigDict(arbitrary_types_allowed=True))
        except Exception as e:
            if isinstance(e, PydanticSchemaGenerationError) or "config" in str(e):
                adapter = TypeAdapter(hint)     # a model brings its own config
            else:
                raise
        return adapter.validate_python(value)
    except ValidationError as e:
        first = e.errors()[0]
        where = ".".join(str(x) for x in (at, *first["loc"]))
        raise ValueError(f"{where}: {first['msg']}") from None
    except Exception:           # pydantic has no way to make this one: the function gets the value as before
        return value


def _by_hand(hint):
    """A class of its own, with nothing pydantic could read its fields from."""
    return isinstance(hint, type) and hint not in _BUILTIN and not issubclass(hint, (enum.Enum, dict, tuple)) \
        and not dataclasses.is_dataclass(hint) and not hasattr(hint, "model_validate") \
        and any("__init__" in vars(c) for c in hint.__mro__[:-1])
