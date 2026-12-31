"""What is lost, weaker, against the rules, unfinished or unsafe in `new` compared to `old`: read, not run (specs §5)."""
import ast
import functools
import io
import json
import os
import re
import tokenize
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

GROUPS = ("lost", "weakened", "rules", "unfinished", "security")
LANGUAGE = "toolboxv2/tb_core/lang/en.json"
SCHEMA = "toolboxv2/tb_manifest/schema.py"
JUNK = {".git", "__pycache__", ".pytest_cache", ".ruff_cache", "node_modules", ".venv", "venv"}
MANY_LINES = 400
ABOVE_THE_CORE = ("utils", "toolbox", "mods", "flows")                      # rule 16
HOME_VARS = {"APPDATA", "LOCALAPPDATA", "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME", "HOME", "USERPROFILE"}
SENSITIVE = re.compile(r"auth|login|crypt|passkey|password|(^|/)tb_data/|(^|/)tb_manifest/|(^|/)specs\.md$", re.I)
SECRET = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----(?:[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----)?"
    r"|\bsk-[A-Za-z0-9_-]{20,}|\bgh[pousr]_[A-Za-z0-9]{30,}|\bgithub_pat_\w{40,}|\bAKIA[0-9A-Z]{16}\b|\bxox[abprs]-[\w-]{20,}"
    r"|\bAIza[\w-]{35}|\beyJ[\w-]{15,}\.[\w-]{15,}\.[\w-]{15,}"
    r"""|(?i:(?<=key)|(?<=token)|(?<=secret)|(?<=password))["']?\s*[:=]\s*["'](?=[^"']*\d)(?=[^"']*[A-Za-z])[\w+/=-]{24,}["']""")


def redact(text: str) -> str:
    """Nothing that looks like a key goes to a model."""
    return SECRET.sub("«secret removed»", text)


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------

def tree(root: Path) -> set[str]:
    out = set()
    for folder, dirs, names in os.walk(root):
        dirs[:] = [d for d in dirs if d not in JUNK and not os.path.islink(os.path.join(folder, d))]
        base = Path(folder).relative_to(root)
        out |= {(base / n).as_posix() for n in names if not n.endswith(".pyc") and not os.path.islink(os.path.join(folder, n))}
    return out


def differing(old: Path, new: Path) -> list[str]:
    a, b = tree(old), tree(new)

    def same(p):
        x, y = old / p, new / p
        return x.stat().st_size == y.stat().st_size and x.read_bytes() == y.read_bytes()
    return sorted((a ^ b) | {p for p in a & b if not same(p)})


def text(root: Path, p: str) -> str:
    """"" for a file that is not there or no text."""
    if not (root / p).is_file():
        return ""
    data = (root / p).read_bytes()
    return "" if b"\0" in data[:8000] else data.decode("utf-8", "replace")


def is_test(p: str) -> bool:
    path = PurePosixPath(p)
    return any(x in ("tests", "test") or x.startswith("test_") for x in path.parts[:-1]) or path.name.startswith("test_")


def changed_lines(old: Path, new: Path, files: list[str]) -> int:
    n = 0
    for p in files:
        a, b = Counter(text(old, p).splitlines()), Counter(text(new, p).splitlines())
        n += max((a - b).total(), (b - a).total())
    return n


# ---------------------------------------------------------------------------
# One Python file
# ---------------------------------------------------------------------------

@dataclass
class Code:
    file: str
    broken: int = 0                                             # line of the syntax error
    functions: dict = field(default_factory=dict)               # "Class.name" -> node
    nested: set = field(default_factory=set)
    classes: dict = field(default_factory=dict)
    routes: dict = field(default_factory=dict)                  # name -> line
    commands: dict = field(default_factory=dict)
    calls: list = field(default_factory=list)
    imports: list = field(default_factory=list)                 # (text, module, line)
    texts: dict = field(default_factory=dict)                   # of T("…") -> line
    silent: list = field(default_factory=list)                  # (function, line)
    paths: list = field(default_factory=list)                   # (expression, line)


def last_name(node) -> str:
    while isinstance(node, ast.Call):
        node = node.func
    return node.attr if isinstance(node, ast.Attribute) else node.id if isinstance(node, ast.Name) else ""


def constant(node, names=None):
    if isinstance(node, ast.Name) and names:
        return names.get(node.id)
    return node.value if isinstance(node, ast.Constant) else None


def is_path(node) -> bool:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        return is_path(node.left)
    if isinstance(node, ast.Subscript):
        return last_name(node.value) == "environ" and constant(node.slice) in HOME_VARS
    if not isinstance(node, ast.Call):
        return False
    first = constant(node.args[0]) if node.args else None
    name, owner = last_name(node), last_name(node.func.value) if isinstance(node.func, ast.Attribute) else ""
    return (owner, name) == ("Path", "home") or name == "expanduser" and str(first or "").startswith("~") \
        or first in HOME_VARS and (name == "getenv" or (owner, name) == ("environ", "get"))


def read(root: Path, p: str) -> Code:
    code = Code(p)
    source = text(root, p)
    if not source or not p.endswith(".py"):
        return code
    try:
        module = ast.parse(source)
    except SyntaxError as e:
        code.broken = e.lineno or 1
        return code
    names = {t.id: n.value.value for n in module.body if isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant)
             for t in n.targets if isinstance(t, ast.Name)}

    def visit(node, where, inside):
        for child in ast.iter_child_nodes(node):
            here, deeper = where, inside
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                here, deeper = [*where, child.name], True
                code.functions[".".join(here)] = child
                if inside:
                    code.nested.add(".".join(here))
                _routes(code, child, names)
            elif isinstance(child, ast.ClassDef):
                here = [*where, child.name]
                code.classes[".".join(here)] = child
            _collect(code, child, ".".join(here) or "<module>")
            if is_path(child):
                code.paths.append((ast.unparse(child), child.lineno))
                continue                                        # not its parts again
            visit(child, here, deeper)
    visit(module, [], False)
    return code


def _routes(code: Code, function, names: dict) -> None:
    for d in function.decorator_list:
        if not isinstance(d, ast.Call):
            continue
        kw = {k.arg: k.value for k in d.keywords}
        if constant(kw.get("api")) is True:
            owner = constant(kw.get("mod_name"), names) or PurePosixPath(code.file).parent.name
            code.routes[f"{owner}/{constant(kw.get('name'), names) or function.name}"] = function.lineno
        elif last_name(d) in ("get", "post", "put", "delete", "patch", "websocket", "route") and d.args \
                and str(constant(d.args[0]) or "").startswith("/"):
            code.routes[f"{last_name(d).upper()} {constant(d.args[0])}"] = function.lineno


def _collect(code: Code, node, where: str) -> None:
    if isinstance(node, ast.Call):
        name, first = last_name(node), constant(node.args[0]) if node.args else None
        if name == "add_parser" and isinstance(first, str):
            code.commands[first] = node.lineno
        elif name == "add_argument":
            code.commands.update({constant(a): node.lineno for a in node.args if str(constant(a) or "").startswith("--")})
        elif name in ("T", "N_") and isinstance(first, str):
            code.texts.setdefault(first, node.lineno)
    elif isinstance(node, ast.Import):
        code.imports += [(ast.unparse(node), a.name, node.lineno) for a in node.names]
    elif isinstance(node, ast.ImportFrom):
        module = node.module or ""
        if node.level:
            base = PurePosixPath(code.file).parent.parts
            module = ".".join([*base[:len(base) - node.level + 1], *([module] if module else [])])
        code.imports += [(ast.unparse(node), module if module.count(".") else f"{module}.{a.name}", node.lineno) for a in node.names]
    elif isinstance(node, ast.ExceptHandler) and (node.type is None or last_name(node.type) in ("Exception", "BaseException")) \
            and all(isinstance(b, (ast.Pass, ast.Continue)) or _dots(b) for b in node.body):
        code.silent.append((where, node.lineno))


def _dots(node) -> bool:
    return isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)


# ---------------------------------------------------------------------------
# Compare
# ---------------------------------------------------------------------------

class _Pair:
    """The changed files of both states."""

    def __init__(self, old: Path, new: Path, files: list[str] | None = None):
        self.old, self.new = Path(old), Path(new)
        self.files = differing(self.old, self.new) if files is None else files
        self.before = {p: read(self.old, p) for p in self.files if p.endswith(".py")}
        self.after = {p: read(self.new, p) for p in self.files if p.endswith(".py")}

    def product(self):
        return [(p, self.before[p], self.after[p]) for p in self.after if not is_test(p)]

    def tests(self):
        return [(p, self.before[p], self.after[p]) for p in self.after if is_test(p)]


def item(kind: str, name: str, file: str, line: int = 0) -> dict:
    return {"kind": kind, "name": name, "file": file, "line": line}


def compare(old: Path, new: Path, files: list[str] | None = None) -> dict[str, list[dict]]:
    """{group: [{"kind", "name", "file", "line"}]}, only what `old` did not have. line: in `new`, for lost things in `old`."""
    pair = _Pair(old, new, files)
    return {"lost": _lost(pair), "weakened": _weakened(pair), "rules": _rules(pair), "unfinished": _unfinished(pair),
            "security": _security(pair)}


def _lost(pair: _Pair) -> list[dict]:
    out = []

    def gone(kind, rows, get):
        now = {name for _, _, b in rows for name in get(b)}         # moved into another file is not lost
        for p, a, b in rows:
            if not b.broken:
                out.extend(item(kind, name, p, line) for name, line in get(a).items() if name not in now)

    def public(code):
        return {n: f.lineno for n, f in code.functions.items()
                if n not in code.nested and not any(x.startswith("_") for x in n.split("."))}

    def fields(code):
        return {f"{c}.{n.target.id}": n.lineno for c, node in code.classes.items() for n in node.body
                if code.file == SCHEMA and isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)}
    gone("function", pair.product(), public)
    gone("route", pair.product(), lambda c: c.routes)
    gone("command", pair.product(), lambda c: c.commands)
    gone("field", pair.product(), fields)
    gone("test", pair.tests(), tests_of)
    return out


def tests_of(code: Code) -> dict[str, int]:
    return {n: f.lineno for n, f in code.functions.items() if n not in code.nested and f.name.startswith("test")}


def _weakened(pair: _Pair) -> list[dict]:
    out = []
    for p, a, b in pair.tests():
        for name in tests_of(a).keys() & tests_of(b).keys():
            x, y = a.functions[name], b.functions[name]
            if ast.dump(x) != ast.dump(y):
                kind = "skip" if _skips(y) > _skips(x) else "assertion" if _asserts(y) < _asserts(x) \
                    else "timeout" if _longest(y) > _longest(x) else "changed"
                out.append(item(kind, name, p, y.lineno))
        for name in a.classes.keys() & b.classes.keys():
            if sum(map(_is_skip, b.classes[name].decorator_list)) > sum(map(_is_skip, a.classes[name].decorator_list)):
                out.append(item("skip", name, p, b.classes[name].lineno))
    return sorted(out, key=lambda x: (x["file"], x["line"]))


def _is_skip(node) -> bool:
    return bool(re.search(r"skip|xfail", last_name(node), re.I))


def _skips(function) -> int:
    return sum(map(_is_skip, function.decorator_list)) + sum(
        isinstance(n, ast.Call) and _is_skip(n) for s in function.body for n in ast.walk(s))


def _asserts(function) -> int:
    return sum(isinstance(n, ast.Assert) or isinstance(n, ast.Call) and bool(re.match(r"assert|fail$|raises$", last_name(n)))
               for n in ast.walk(function))


def _longest(function) -> float:
    return max((k.value.value for n in ast.walk(function) if isinstance(n, ast.Call) for k in n.keywords
                if k.arg and "timeout" in k.arg and isinstance(k.value, ast.Constant) and isinstance(k.value.value, (int, float))), default=0)


def _more(before: list, after: list):
    """Entries (key, line) of `after` that `before` has less often."""
    left = Counter(k for k, _ in before)
    for key, line in after:
        if left[key]:
            left[key] -= 1
        else:
            yield key, line


def _rules(pair: _Pair) -> list[dict]:
    def upward(code):
        parts = PurePosixPath(code.file).parts
        if len(parts) < 3 or not parts[1].startswith("tb_"):
            return []
        found = {(t, line) for t, m, line in code.imports if m.split(".")[0] == "toolboxv2" and m.split(".")[1:2]
                 and m.split(".")[1] in ABOVE_THE_CORE}
        return sorted(found, key=lambda x: x[1])

    def owed(p, shown):
        """The part tb_… loads this module already: known debt (test_tb_import_rule)."""
        modules = {m for t, m, _ in pair.after[p].imports if t == shown}
        return any(re.search(rf"\b{re.escape(m)}\b", source) for source in _package(pair.old, PurePosixPath(p).parts[1]) for m in modules)

    english, readable = _english(pair.new)
    # What was in a file that is gone now has only moved
    gone = [a for p, a, _ in pair.product() if not (pair.new / p).exists()]
    moved = {k: [x for a in gone for x in getattr(a, k)] for k in ("silent", "paths")}
    out = []
    if not readable and _english(pair.old)[1]:
        out.append(item("language", "en.json", LANGUAGE, 1))
    for p, a, b in pair.product():
        if b.broken:
            out.append(item("syntax", p, p, b.broken))
            continue
        out += [item("import", *x) for x in ((k, p, n) for k, n in _more(upward(a), upward(b)) if not owed(p, k))]
        out += [item("except", k, p, n) for k, n in _more(a.silent + moved["silent"], b.silent)]
        if not p.startswith("toolboxv2/tb_manifest/"):
            out += [item("path", k, p, n) for k, n in _more(a.paths + moved["paths"], b.paths)]
        if english is not None:
            out += [item("language", t, p, n) for t, n in b.texts.items() if t not in a.texts and t not in english]
    return out


@functools.lru_cache(maxsize=32)
def _package(root: Path, name: str) -> list[str]:
    folder = root / "toolboxv2" / name
    return [f.read_text(encoding="utf-8", errors="replace") for f in folder.rglob("*.py") if not is_test(f.relative_to(root).as_posix())]


def _english(root: Path):
    """(texts or None, readable)"""
    source = text(root, LANGUAGE)
    if not source:
        return None, True
    try:
        return json.loads(source)["python"], True
    except (ValueError, KeyError, TypeError):
        return None, False


def _comments(source: str) -> list[tuple[str, int]]:
    out = []
    try:
        for t in tokenize.generate_tokens(io.StringIO(source).readline):
            if t.type == tokenize.COMMENT and re.search(r"\b(TODO|FIXME|XXX|HACK)\b", t.string):
                out.append((t.string.strip(), t.start[0]))
    except (tokenize.TokenError, SyntaxError):
        return out                                              # the syntax error is reported by _rules
    return out


def _open_end(function) -> str:
    """"not_implemented", "empty" or "" """
    if any(last_name(d) in ("abstractmethod", "overload") for d in function.decorator_list):
        return ""
    body = [n for n in function.body if not _dots(n) and not isinstance(n, ast.Pass)]
    if not body:
        return "empty"
    raises = [n for n in body if isinstance(n, ast.Raise) and n.exc is not None and last_name(n.exc) == "NotImplementedError"]
    return "not_implemented" if raises else ""


def _unfinished(pair: _Pair) -> list[dict]:
    out, new_names = [], {}
    for p, a, b in pair.product():
        out += [item("todo", k, p, n) for k, n in _more(_comments(text(pair.old, p)), _comments(text(pair.new, p)))]
        protocols = {c for c, n in b.classes.items() if any(last_name(x) == "Protocol" for x in n.bases)}
        for name, f in b.functions.items():
            was = a.functions.get(name)
            kind = "" if name.rpartition(".")[0] in protocols else _open_end(f)
            if kind and (was is None or not _open_end(was)):
                out.append(item(kind, name, p, f.lineno))
            elif was is None and name not in b.nested and not f.decorator_list and not f.name.startswith("__") \
                    and not re.match(r"visit_|do_[A-Z]", f.name) and not (f.name == "run" and "/flows/" in p):
                new_names.setdefault(f.name, []).append((name, p, f.lineno))
    if new_names:
        used = _used(pair.new, set(new_names))
        out += [item("unused", *x) for n, places in new_names.items() if n not in used for x in places]
    return out


def _used(root: Path, names: set[str]) -> set[str]:
    """Those of the names that occur somewhere other than behind def."""
    from toolboxv2.utils.extras.code_analyzer.tb_analyze_diff import _ONLY_WORDS
    wanted, out = {n.encode() for n in names}, set()
    for p in tree(root):
        if p.endswith((".py", ".js", ".ts", ".html", ".toml", ".yaml", ".yml", ".json", ".sh")) and not is_test(p):
            data = (root / p).read_bytes()
            words = data.translate(_ONLY_WORDS).split()
            for n in (wanted & set(words)) - out:
                if words.count(n) > len(re.findall(rb"\bdef[ \t]+" + n + rb"\b", data)):
                    out.add(n)
    return {n.decode() for n in out}


def _security(pair: _Pair) -> list[dict]:
    out = []
    for p in pair.files:
        old = {m[0] for m in SECRET.finditer(text(pair.old, p))}
        source = text(pair.new, p)
        for m in SECRET.finditer(source):
            if m[0] not in old:
                line = source.count("\n", 0, m.start()) + 1
                name = re.search(r"([\w.-]+)[\"']?\s*(?:[:=][^:=]*)?$", source[source.rfind("\n", 0, m.start()) + 1:m.start() + 1])
                out.append(item("secret", name[1] if name else "?", p, line))
        out += [item("dependency", n, p, 1) for n in sorted(_dependencies(p, source) - _dependencies(p, text(pair.old, p)))]
    known = {r for _, a, _ in pair.product() for r in a.routes}
    out += [item("route", r, p, n) for p, _, b in pair.product() for r, n in b.routes.items() if r not in known]
    return out


def _dependencies(p: str, source: str) -> set[str]:
    name = PurePosixPath(p).name
    try:
        if name == "pyproject.toml":
            import tomllib
            data = tomllib.loads(source)
            project = data.get("project", {})
            rows = [*project.get("dependencies", []), *(x for v in project.get("optional-dependencies", {}).values() for x in v),
                    *(x for v in data.get("dependency-groups", {}).values() for x in v if isinstance(x, str))]
        elif name == "package.json":
            data = json.loads(source or "{}")
            return {n for k in ("dependencies", "devDependencies", "optionalDependencies") for n in data.get(k, {})}
        elif re.fullmatch(r".*requirements.*\.txt", name):
            rows = [x for x in source.splitlines() if re.match(r"\s*\w", x)]
        else:
            return set()
    except (ImportError, ValueError):
        return set()
    return {re.split(r"[^\w.-]", x.strip(), maxsplit=1)[0].lower().replace("_", "-") for x in rows}


# ---------------------------------------------------------------------------
# What to do with it
# ---------------------------------------------------------------------------

def needs_full(old: Path, new: Path, files: list[str] | None = None, facts: dict | None = None) -> str:
    """Why this change gets the full stage, "" if the fast one is enough (S17)."""
    files = differing(Path(old), Path(new)) if files is None else files
    facts = facts or compare(old, new, files)
    for p in files:
        if SENSITIVE.search(p) and not is_test(p):
            return p
    if facts["weakened"]:
        return f"{facts['weakened'][0]['file']}: {facts['weakened'][0]['name']}"
    if route := next((x for x in facts["security"] if x["kind"] == "route"), None):
        return f"api=True: {route['name']}"
    lines = changed_lines(Path(old), Path(new), files)
    return f"{lines} > {MANY_LINES}" if lines > MANY_LINES else ""


def component(p: str) -> str:
    """toolboxv2/mods/isaa/x.py -> toolboxv2/mods/isaa"""
    parts = PurePosixPath(p).parts[:-1]
    deep = 3 if parts[1:2] and parts[1] in ("mods", "flows", "tests", "tb_core", "utils") else 2
    return "/".join(parts[:deep]) or "."


@functools.lru_cache(maxsize=8)
def _areas(conftest: str) -> dict[str, tuple[str, ...]]:
    for n in ast.parse(conftest).body if conftest else ():
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "AREAS" for t in n.targets):
            return ast.literal_eval(n.value)
    return {}


def areas(root: Path, files: list[str]) -> list[str]:
    """Test areas (conftest.py AREAS) that belong to these files."""
    known, out = _areas(text(root, "conftest.py")), set()

    def under(p, folder):
        return p == folder or p.startswith(folder.rstrip("/") + "/")
    for p in files:
        if not p.endswith((".py", ".json", ".toml", ".yaml", ".js", ".html", ".css")):
            continue
        hits = {a: max(len(x) for x in paths if under(p, x)) for a, paths in known.items() if any(under(p, x) for x in paths)}
        if hits:
            out.add(max(hits, key=hits.get))
            continue
        home = component(p)
        near = {a for a, paths in known.items() if home not in (".", "toolboxv2", "toolboxv2/tests") and any(under(x, home) for x in paths)}
        if not near:
            name = PurePosixPath(home).name
            near = {a for a in known if a == name} or ({"localui"} if p == LANGUAGE else {"core", "mini"}) & known.keys() \
                if p.startswith("toolboxv2/") else set()
        out |= near
    return sorted(out)


def missing_imports(new: Path, files: list[str], unversioned: list[str]) -> list[tuple[str, int, str]]:
    """(file, line, unversioned file) where versioned code imports a file that Git does not have (S9)."""
    modules = {p[:-3].removesuffix("/__init__").replace("/", "."): p for p in unversioned if p.endswith(".py")}
    out = []
    for p in files if modules else ():
        for shown, module, line in read(new, p).imports:
            names = {module, *(f"{module}.{n.strip().split(' ')[0]}" for n in shown.partition(" import ")[2].split(","))}
            out += [(p, line, modules[m]) for m in sorted(names & modules.keys())]
    return sorted(set(out))


def around(root: Path, p: str) -> tuple[list[str], list[str]]:
    """(who imports this file, the tests that do or that lie beside it), each as "file:line"."""
    module = p.removesuffix(".py").removesuffix("/__init__").replace("/", ".")
    parent, _, name = module.rpartition(".")
    users, tests = [], []
    if not p.endswith(".py"):
        return users, tests
    word = re.compile(rf"\b{re.escape(name)}\b".encode())
    for f in sorted(tree(root)):
        if f == p or not f.endswith(".py") or not word.search((root / f).read_bytes()):
            continue
        line = next((n for shown, m, n in read(root, f).imports
                     if m == module or m.startswith(module + ".") or m == parent and re.search(rf"import .*\b{re.escape(name)}\b", shown)), 0)
        if line:
            (tests if is_test(f) else users).append(f"{f}:{line}")
    return users[:60], tests[:30]
