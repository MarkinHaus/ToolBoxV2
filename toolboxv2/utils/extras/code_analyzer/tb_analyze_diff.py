"""
tb_analyze_diff — what is new between two states of the code.

    report = compare_folders("old/", "new/")          # two exported folders
    report = compare_git("HEAD", repo=".")            # commit against the working tree, only reads the repository
    report.issues, report.metrics, report.exit_code, report.to_json()

An issue is new if its rule, its message (without numbers) and the text of its line occur more often in the file than
before; for dead code the kind and the name. The line number does not count, so moved code is not new. A metric that could not run is never "0 new":
its status is "failed", `new` is None and the exit code is 2. Nothing is installed at runtime.
"""

from __future__ import annotations

import difflib
import json
import os
import re
import shutil
import subprocess  # nosec B404 — runs git and the worker next to this file
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path

from toolboxv2.utils.extras.code_analyzer.tb_analyze_static import (
    _chunks,
    _last_line,
    read_source,
    run_bandit,
    run_ruff,
)

METRICS = ("lint", "security", "complexity", "dead_code")
CC_LIMIT = 15
PYTHON = (".py", ".pyw", ".pyi")
# Files in which a Python name can be used: calls over HTTP, entry points, feature lists
USES_NAMES = (*PYTHON, ".js", ".mjs", ".jsx", ".ts", ".tsx", ".html", ".toml", ".yaml", ".yml", ".json", ".ini", ".cfg", ".sh")
LEFT_OUT = {".git", ".hg", ".svn", "__pycache__", ".mypy_cache", ".ruff_cache", ".pytest_cache", ".tox",
            "node_modules", ".venv", "venv", "site-packages"}
_ONLY_WORDS = bytes(c if chr(c).isalnum() and c < 128 or c == 95 or c > 127 else 32 for c in range(256))


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------

@dataclass
class Issue:
    metric: str
    rule: str
    file: str                   # path in the new state, with "/"
    line: int                   # line in the new state
    message: str
    severity: str = ""
    confidence: str = ""
    text: str = ""              # the line itself
    value: int | None = None    # complexity now and before (None: the function is new)
    old_value: int | None = None


@dataclass
class MetricState:
    status: str = "not_applicable"      # ran | failed | not_applicable
    reason: str | None = None           # failed: why
    files: int = 0                      # files of the new state it looked at
    seconds: float = 0.0
    new: int | None = None              # None unless it ran on every file
    failed_files: dict[str, str] = field(default_factory=dict)
    used_elsewhere: int = 0             # dead_code only: names left out because another file uses them


@dataclass
class DiffReport:
    old: str
    new: str
    seconds: float = 0.0
    files: dict = field(default_factory=dict)       # added, changed, deleted, renamed, not_checked
    metrics: dict[str, MetricState] = field(default_factory=dict)
    issues: list[Issue] = field(default_factory=list)
    suppressions: list[dict] = field(default_factory=list)  # new "noqa" and "nosec": they hide issues
    notes: list[dict] = field(default_factory=list)         # {"kind", "files"}: what makes the result less exact

    @property
    def exit_code(self) -> int:
        """0 nothing new, 1 something new, 2 something could not be checked."""
        if any(m.status == "failed" for m in self.metrics.values()):
            return 2
        return 1 if self.issues else 0

    def to_dict(self) -> dict:
        d = asdict(self)
        return {"old": d.pop("old"), "new": d.pop("new"), "exit_code": self.exit_code, **d}

    def to_json(self, path: str | Path | None = None, indent: int = 2) -> str:
        data = json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)
        if path is not None:
            Path(path).write_text(data, encoding="utf-8")
        return data


# ---------------------------------------------------------------------------
# The two states
# ---------------------------------------------------------------------------

@dataclass
class _Change:
    added: list[str]
    changed: list[str]
    deleted: list[str]
    links: list[str]            # changed symbolic links and submodules: never followed
    tree: list[str]             # all files of the new state
    left_out: list[str] = field(default_factory=list)


def _walk(root: Path) -> tuple[set[str], set[str], set[str]]:
    """(files, links, folders left out), relative with "/"."""
    def stop(e):
        raise e

    files, links, left = set(), set(), set()
    for folder, dirs, names in os.walk(root, onerror=stop):
        base = Path(folder).relative_to(root)
        left |= {(base / d).as_posix() for d in dirs if d in LEFT_OUT}
        links |= {(base / d).as_posix() for d in dirs if os.path.islink(os.path.join(folder, d))}
        dirs[:] = [d for d in dirs if d not in LEFT_OUT]
        for n in names:
            (links if os.path.islink(os.path.join(folder, n)) else files).add((base / n).as_posix())
    return files, links, left


def _same(a: Path, b: Path) -> bool:
    return a.stat().st_size == b.stat().st_size and a.read_bytes() == b.read_bytes()


def compare_folders(old: str | Path, new: str | Path, files: list[str] | None = None,
                    metrics: list[str] | None = None) -> DiffReport:
    """What is new in folder `new` compared to folder `old`. `files`: only these files or folders, relative to them."""
    t0 = time.monotonic()
    old, new = Path(old).resolve(), Path(new).resolve()
    for d in (old, new):
        if not d.is_dir():
            raise FileNotFoundError(f"Folder not found: {d}")
    if old == new:
        raise ValueError(f"Old and new are the same folder: {old}")
    with ThreadPoolExecutor(2) as pool:
        (a, a_links, _), (b, b_links, left) = pool.map(_walk, (old, new))
    if not b:
        raise ValueError(f"No files in the new state: {new}")
    change = _Change(
        added=sorted(b - a), deleted=sorted(a - b), changed=sorted(f for f in a & b if not _same(old / f, new / f)),
        links=sorted(f for f in b_links if f not in a_links or os.readlink(old / f) != os.readlink(new / f)),
        tree=sorted(b), left_out=sorted(d for d in left if not d.endswith((".git", "cache", "cache__"))))
    return _compare(old, new, change, files, metrics, t0, str(old), str(new))


def _git(repo: Path | str, *args: str, data: bytes | None = None, **env: str) -> bytes:
    try:
        r = subprocess.run(["git", "-C", str(repo), *args], input=data, capture_output=True, timeout=120,
                           env={**os.environ, **env})
    except (OSError, subprocess.TimeoutExpired) as e:
        raise RuntimeError(f"git {args[0]}: {e}") from e
    if r.returncode:
        raise RuntimeError(f"git {args[0]}: {_last_line(r.stderr.decode('utf-8', 'replace')) or r.returncode}")
    return r.stdout


def _names(out: bytes) -> list[str]:
    return [os.fsdecode(x) for x in out.split(b"\0") if x]


def compare_git(base: str = "HEAD", repo: str | Path = ".", files: list[str] | None = None,
                metrics: list[str] | None = None) -> DiffReport:
    """What is new in the working tree compared to commit `base`: staged, unstaged and untracked files.

    Checkout and index stay untouched, the old state is written to a temporary folder. `files` is relative to the
    top folder of the repository. The whole repository is compared, also if `repo` is a folder inside of it.
    """
    t0 = time.monotonic()
    if base.startswith("-"):
        raise ValueError(f"Not a commit: {base}")
    top = Path(os.fsdecode(_git(repo, "rev-parse", "--show-toplevel")).rstrip("\r\n"))
    sha = _git(top, "rev-parse", "--verify", f"{base}^{{commit}}").decode().strip()

    blobs, old_links = {}, set()
    for entry in _names(_git(top, "ls-tree", "-r", "-z", sha)):
        info, path = entry.split("\t", 1)
        mode, _, blob = info.split()
        if mode.startswith("100"):
            blobs[path] = blob
        elif mode == "120000":
            old_links.add(path)
    with tempfile.TemporaryDirectory(prefix="tb_analyze_index_", ignore_cleanup_errors=True) as tmp:
        # "git diff" writes the index when only the time of a file changed (GIT_OPTIONAL_LOCKS does not stop it): use a copy
        index = top / os.fsdecode(_git(top, "rev-parse", "--git-path", "index")).rstrip("\r\n")
        if index.exists():
            shutil.copy2(index, Path(tmp) / "index")
        parts = _names(_git(top, "diff", "--name-status", "-z", "--no-renames", "--no-ext-diff", "--no-textconv", sha,
                            GIT_INDEX_FILE=str(Path(tmp) / "index")))
    status = dict(zip(parts[1::2], parts[::2], strict=True))
    status.update(dict.fromkeys(_names(_git(top, "ls-files", "-z", "--others", "--exclude-standard")), "A"))
    tracked = set(_names(_git(top, "ls-files", "-z"))) | {p for p, s in status.items() if s != "D"}

    def is_file(p):
        return os.path.isfile(top / p) and not os.path.islink(top / p)

    there = {p for p in status if is_file(p)}
    change = _Change(
        added=sorted(p for p in there if p not in blobs), changed=sorted(p for p in there if p in blobs),
        deleted=sorted(p for p in status if p in blobs and p not in there),
        links=sorted(p for p in status if p not in there and os.path.lexists(top / p)),
        tree=sorted(p for p in tracked if is_file(p)))

    with tempfile.TemporaryDirectory(prefix="tb_analyze_old_", ignore_cleanup_errors=True) as tmp:
        old = Path(tmp).resolve()
        wanted = {p for p in blobs if p in status or _is_ruff_config(p)}
        for folder in {os.path.dirname(p) for p in blobs}:
            os.makedirs(old / folder, exist_ok=True)
        # ruff only asks whether a module exists (import order), the content of unchanged files is not needed
        for p in blobs:
            if p.endswith(".py") and p not in wanted:
                (old / p).touch()
        _write_blobs(top, old, {p: blobs[p] for p in sorted(wanted)})
        return _compare(old, top, change, files, metrics, t0, sha, str(top))


def _write_blobs(repo: Path, root: Path, blobs: dict[str, str]) -> None:
    """Write files from the object store, one git call for all."""
    if not blobs:
        return
    stream = _git(repo, "cat-file", "--batch", data="".join(f"{blob}\n" for blob in blobs.values()).encode())
    at = 0
    for p in blobs:
        end = stream.index(b"\n", at)
        size = int(stream[at:end].split()[2])
        (root / p).write_bytes(stream[end + 1:end + 1 + size])
        at = end + size + 2


def _limit(change: _Change, files: list[str] | None, new: Path):
    """A check whether a path is wanted. A name that neither state knows is an error, not "nothing found"."""
    if files is None:
        return lambda p: True
    if not files:
        raise ValueError("The list of files is empty. Leave it out to compare everything")
    known = {*change.tree, *change.deleted, *change.links}
    wanted = []
    for f in files:
        rel = Path(f)
        if rel.is_absolute():
            rel = Path(os.path.relpath(rel.resolve(), new))
        name = os.path.normpath(rel).replace(os.sep, "/")
        if name != "." and name not in known and not any(k.startswith(name + "/") for k in known):
            raise ValueError(f"File is in neither state: {f}")
        wanted.append(name)
    return lambda p: any(w in (".", p) or p.startswith(w + "/") for w in wanted)


def _renames(old: Path, new: Path, change: _Change) -> dict[str, str]:
    """{new path: old path} for added files that share at least half of their lines with a deleted one."""
    def lines(root, p):
        return Counter(ln for ln in map(str.strip, read_source(root / p).splitlines()) if ln)

    gone = {p: lines(old, p) for p in change.deleted if p.endswith(PYTHON)}
    fresh = {p: lines(new, p) for p in change.added if p.endswith(PYTHON)} if gone else {}
    pairs = []
    for n, b in fresh.items():
        for o, a in gone.items():
            size = sum(a.values()) + sum(b.values())
            if size:
                share = 2 * sum((a & b).values()) / size
                if share >= 0.5:
                    pairs.append((share, n, o))
    out: dict[str, str] = {}
    for _, n, o in sorted(pairs, reverse=True):
        if n not in out and o not in out.values():
            out[n] = o
    return out


# ---------------------------------------------------------------------------
# Compare
# ---------------------------------------------------------------------------

def _compare(old: Path, new: Path, change: _Change, files, metrics, t0: float, old_name: str, new_name: str) -> DiffReport:
    metrics = list(metrics or METRICS)
    unknown = [m for m in metrics if m not in METRICS]
    if unknown:
        raise ValueError(f"Unknown metric: {', '.join(unknown)}. Available: {', '.join(METRICS)}")
    wanted = _limit(change, files, new)
    renamed = _renames(old, new, change)
    here = [p for p in (*change.added, *change.changed) if wanted(p)]
    pairs = {p: (p if p in set(change.changed) else renamed.get(p)) for p in here if p.endswith(PYTHON)}

    report = DiffReport(old=old_name, new=new_name, files={
        "added": [p for p in change.added if wanted(p) and p not in renamed],
        "changed": [p for p in change.changed if wanted(p)],
        "deleted": [p for p in change.deleted if wanted(p) and p not in renamed.values()],
        "renamed": [{"old": o, "new": n} for n, o in sorted(renamed.items()) if wanted(n)],
        "not_checked": [{"file": p, "reason": "no tool for this kind of file"} for p in sorted(here) if p not in pairs]
                       + [{"file": p, "reason": "symbolic link or submodule"} for p in change.links if wanted(p)],
    })
    report.metrics = {m: MetricState() for m in metrics}
    if change.left_out:
        report.notes.append({"kind": "folders_left_out", "files": change.left_out})
    config = _ruff_config_changed(old, new, change)
    if config and "lint" in metrics and pairs:
        report.notes.append({"kind": "ruff_config_changed", "files": config})

    if pairs:
        _find_issues(report, old, new, change, pairs)
    report.issues.sort(key=lambda i: (METRICS.index(i.metric), i.file, i.line))
    report.seconds = round(time.monotonic() - t0, 3)
    return report


def _find_issues(report: DiffReport, old: Path, new: Path, change: _Change, pairs: dict[str, str | None]) -> None:
    """Run the metrics and put issues, states and notes into the report. pairs: {file now: file before or None}."""
    sources = _Sources(old, new)
    broken_before = set()
    for metric, items, errors, seconds in _run_tools(old, new, pairs, list(report.metrics)):
        state = report.metrics[metric]
        broken_before |= {o for o in pairs.values() if o and (old / o in errors or any(
            i.get("code") == "invalid-syntax" for i in items.get(old / o, [])))}
        fresh = {p: items.get(new / p, []) for p in pairs}
        known = {p: items.get(old / o, []) if o else [] for p, o in pairs.items()}
        t0 = time.monotonic()
        if metric == "dead_code":
            fresh, known, state.used_elsewhere = _really_dead(old, new, change, pairs, fresh, known)
        pick = _new_complexity if metric == "complexity" else _new_issues
        issues = [i for p, o in pairs.items() for i in pick(metric, p, o, known[p], fresh[p], sources)]
        report.issues += issues
        state.files, state.seconds = len(pairs), round(seconds + time.monotonic() - t0, 3)
        state.failed_files = {p: errors[new / p] for p in pairs if new / p in errors}
        if state.failed_files:
            state.status, state.reason = "failed", _reason(state.failed_files, len(pairs))
        else:
            state.status, state.new = "ran", len(issues)
    if broken_before:
        report.notes.append({"kind": "old_not_readable", "files": sorted(broken_before)})
    report.suppressions = [x for p, o in pairs.items() for x in _new_suppressions(p, o, sources)]


def _reason(failed: dict[str, str], files: int) -> str:
    if len(failed) == files and len(set(failed.values())) == 1:
        return next(iter(failed.values()))
    return f"{len(failed)} of {files} files, first: " + ": ".join(next(iter(failed.items())))


def _run_tools(old: Path, new: Path, pairs: dict[str, str | None], metrics: list[str]):
    """Yields (metric, items per file, reason per file it could not check, seconds). All metrics run side by side.

    bandit takes longest and comes last: the caller evaluates the others in the meantime.
    """
    paths = [str(new / p) for p in pairs] + [str(old / o) for o in pairs.values() if o]

    def outside(metric):
        t0 = time.monotonic()
        try:
            items, errors = run_bandit(paths, install=False) if metric == "security" else (
                run_ruff(paths, install=False, cwd=os.path.commonpath([old.parent, new.parent])), {})
        except Exception as e:      # shown as "failed" with this reason
            items, errors = {}, dict.fromkeys(paths, str(e) or repr(e))
        return metric, items, errors, time.monotonic() - t0

    def worker(chunk):
        try:
            r = subprocess.run([sys.executable, str(Path(__file__).with_name("_diff_worker.py"))],
                               input=json.dumps({"files": chunk, "metrics": inside}), capture_output=True, text=True,
                               encoding="utf-8", errors="replace", timeout=60 + 5 * len(chunk))
            if r.returncode:
                raise RuntimeError(f"worker, exit {r.returncode}: {_last_line(r.stderr) or 'no message'}")
            return json.loads(r.stdout)
        except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as e:
            return {"results": {m: {p: {"error": str(e)} for p in chunk} for m in inside}, "seconds": dict.fromkeys(inside, 0.0)}

    inside = [m for m in metrics if m in ("complexity", "dead_code")]
    chunks = _chunks(paths, min(os.cpu_count() or 1, 8, len(paths))) if inside else []
    with ThreadPoolExecutor(len(chunks) + 2) as pool:
        jobs = [pool.submit(outside, m) for m in metrics if m not in inside]
        answers = [f.result() for f in [pool.submit(worker, c) for c in chunks]]
        for m in inside:
            rows = {p: r for a in answers for p, r in a["results"][m].items()}
            yield (m, {Path(p): r["items"] for p, r in rows.items() if "items" in r},
                   {Path(p): rows[p]["error"] if p in rows else "no answer" for p in paths if "items" not in rows.get(p, {})},
                   max(a["seconds"][m] for a in answers))
        for job in as_completed(jobs):
            metric, items, errors, seconds = job.result()
            yield metric, {Path(p): v for p, v in items.items()}, {Path(p): v for p, v in errors.items()}, seconds


class _Sources:
    """Lines of the files of both states, read once."""

    def __init__(self, old: Path, new: Path):
        self.old, self.new, self.cache = old, new, {}

    def lines(self, path: Path) -> list[str]:
        if path not in self.cache:
            self.cache[path] = read_source(path).splitlines()
        return self.cache[path]

    def text(self, path: Path, line: int) -> str:
        lines = self.lines(path)
        return " ".join(lines[line - 1].split()) if 0 < line <= len(lines) else ""

    def touched(self, p: str, o: str) -> set[int]:
        """Lines of the new state that were not there before."""
        key = (p, o)
        if key not in self.cache:
            a, b = ([ln.strip() for ln in self.lines(x)] for x in (self.old / o, self.new / p))
            out = self.cache[key] = set()
            for tag, _, _, start, end in difflib.SequenceMatcher(None, a, b).get_opcodes():
                # An added function can also be read as "end of the one before + new head". Prefer the whole one.
                while tag == "insert" and end < len(b) and b[start] == b[end]:
                    start, end = start + 1, end + 1
                if tag in ("insert", "replace"):
                    out |= set(range(start + 1, end + 1))
        return self.cache[key]


def _new_issues(metric: str, p: str, o: str | None, known: list[dict], fresh: list[dict], sources: _Sources) -> list[Issue]:
    def make(i: dict, path: Path) -> Issue:
        return Issue(metric=metric, rule=i.get("code") or i.get("test_id") or f"unused-{i['type']}".replace("unused-unreachable", "unreachable"),
                     file=p, line=i["line"], message=i["message"], severity=i.get("severity", "").lower(),
                     confidence=str(i.get("confidence", "")).lower(), text=sources.text(path, i["line"]))

    def key(i: Issue):
        if metric == "dead_code":       # the message names it. An unused function with a new signature was unused before
            return i.rule, i.message
        return i.rule, i.text, re.sub(r"\b\d+\b", "#", i.message)

    before = Counter(key(make(i, sources.old / o)) for i in known) if o else Counter()
    groups: dict[tuple, list[Issue]] = {}
    for i in fresh:
        issue = make(i, sources.new / p)
        groups.setdefault(key(issue), []).append(issue)
    out = []
    for k, issues in groups.items():
        more = len(issues) - before[k]
        if more <= 0:
            continue
        if before[k]:       # the same line several times: show the ones that were added
            touched = sources.touched(p, o)
            issues.sort(key=lambda i: i.line not in touched)
        out += issues[:more]
    return out


def _new_complexity(metric: str, p: str, o: str | None, known: list[dict], fresh: list[dict], sources: _Sources) -> list[Issue]:
    """Functions over the limit that were not before, or got worse by at least 3 and 10 %."""
    left: dict[str, list[int]] = {}
    for b in known:
        left.setdefault(b["name"], []).append(b["complexity"])
    pairs, open_ = [], []
    for b in sorted(fresh, key=lambda b: -b["complexity"]):
        same = left.get(b["name"])
        if same:
            was = max(same)
            same.remove(was)
            pairs.append((b, was))
        else:
            open_.append(b)
    for b in open_:         # moved into or out of a class: same name, other place
        short = b["name"].rsplit(".", 1)[-1]
        same = [(v, n) for n, values in left.items() if n.rsplit(".", 1)[-1] == short for v in values]
        was, name = min(same, key=lambda x: abs(x[0] - b["complexity"])) if same else (None, None)
        if same:
            left[name].remove(was)
        pairs.append((b, was))
    out = []
    for b, was in pairs:
        now = b["complexity"]
        if now > CC_LIMIT and (was is None or was <= CC_LIMIT or now - was >= max(3, was * 0.1)):
            out.append(Issue(metric=metric, rule="complexity", file=p, line=b["line"], value=now, old_value=was,
                             message=f"{b['name']}: complexity {now}" + (f", was {was}" if was is not None else ", new function"),
                             text=sources.text(sources.new / p, b["line"])))
    return out


def _new_suppressions(p: str, o: str | None, sources: _Sources) -> list[dict]:
    """New comments that make ruff or bandit silent: the reader must look there himself."""
    def rows(path):
        return [(n, " ".join(ln.split())) for n, ln in enumerate(sources.lines(path), 1)
                if re.search(r"#.*\b(noqa|nosec)\b", ln, re.IGNORECASE)]

    before = Counter(text for _, text in rows(sources.old / o)) if o else Counter()
    out = []
    for n, text in rows(sources.new / p):
        if before[text]:
            before[text] -= 1
        else:
            out.append({"file": p, "line": n, "text": text})
    return out


# ---------------------------------------------------------------------------
# Dead code: used in another file?
# ---------------------------------------------------------------------------

def _really_dead(old: Path, new: Path, change: _Change, pairs, fresh: dict, known: dict) -> tuple[dict, dict, int]:
    """Drop names that another file of the same state uses. Vulture sees one file and calls them unused.

    Both states are asked: a function whose last use was removed is dead now and was not before.
    """
    asked = [i for items in (*fresh.values(), *known.values()) for i in items if not i["local"]]
    names, imported = {i["name"] for i in asked}, {i["name"] for i in asked if i["type"] == "import"}
    if not names:
        return fresh, known, 0
    differs = {*change.added, *change.changed, *change.deleted}
    now, before = _Uses(names, imported), _Uses(names, imported)
    for p in change.tree:
        if p.endswith(USES_NAMES):
            found = now.add(new, p)
            if p not in differs:
                before.take(p, *found)
    for p in (*change.changed, *change.deleted):
        if p.endswith(USES_NAMES):
            before.add(old, p)

    dropped = 0
    fresh_dead, known_dead = {}, {}
    for p, o in pairs.items():
        fresh_dead[p] = [i for i in fresh[p] if i["local"] or not now.used(i, p)]
        known_dead[p] = [i for i in known[p] if i["local"] or not before.used(i, o)]
        dropped += len(fresh[p]) - len(fresh_dead[p])
    return fresh_dead, known_dead, dropped


class _Uses:
    """Where the given names occur as a word, other than as "def name" or "class name"."""

    def __init__(self, names: set[str], imported: set[str]):
        self.imported = imported    # those of the names that are imports
        self.names = {n.encode(): n for n in names}
        self.places: dict[str, set[str]] = {}           # name -> files
        self.imports: dict[tuple[str, str], set[str]] = {}   # (last part of the module, name) -> files

    def add(self, root: Path, p: str) -> tuple[set[str], set[tuple[str, str]]]:
        data = (root / p).read_bytes()
        words = data.translate(_ONLY_WORDS).split()
        hits = {self.names[w] for w in self.names.keys() & set(words)}
        pairs: set[tuple[str, str]] = set()
        if hits and p.endswith(PYTHON):
            text = data.decode("utf-8", errors="replace")
            defined = Counter(re.findall(r"(?m)^[ \t]*(?:async[ \t]+)?(?:def|class)[ \t]+(\w+)", text))
            if hits & defined.keys():
                often = Counter(words)
                hits = {h for h in hits if often[h.encode()] > defined[h]}
            wanted = hits & self.imported
            for module, names in re.findall(r"(?m)^[ \t]*from[ \t]+([\w.]+)[ \t]+import[ \t]+(\*|\([^)]*\)|[^\n(]+)", text):
                last = module.rsplit(".", 1)[-1]        # "" for "from . import x"
                pairs |= {(last, n) for n in re.findall(r"\w+|\*", names) if n in wanted or n == "*"}
            if wanted:
                pairs |= {(m, n) for m, n in re.findall(r"\b(\w+)\.(\w+)", text) if n in wanted}
        self.take(p, hits, pairs)
        return hits, pairs

    def take(self, p: str, hits: set[str], pairs: set[tuple[str, str]]) -> None:
        for h in hits:
            self.places.setdefault(h, set()).add(p)
        for pair in pairs:
            self.imports.setdefault(pair, set()).add(p)

    def used(self, item: dict, own: str) -> bool:
        name = item["name"]
        if item["type"] != "import":
            return bool(self.places.get(name, set()) - {own})
        # An unused "import os" is not used because another file has its own "import os": it must come from this module.
        path = Path(own)
        modules = (path.parent.name, "") if path.stem == "__init__" else (path.stem,)
        return any(self.imports.get((m, n), set()) - {own} for m in modules for n in (name, "*"))


# ---------------------------------------------------------------------------
# ruff settings
# ---------------------------------------------------------------------------

def _is_ruff_config(p: str) -> bool:
    return p.rsplit("/", 1)[-1] in ("pyproject.toml", "ruff.toml", ".ruff.toml")


def _ruff_config_changed(old: Path, new: Path, change: _Change) -> list[str]:
    def settings(root: Path, p: str):
        if not (root / p).is_file():
            return None
        data = (root / p).read_bytes()
        if not p.endswith("pyproject.toml"):
            return data
        try:
            import tomllib
            return tomllib.loads(data.decode("utf-8")).get("tool", {}).get("ruff")
        except (ImportError, ValueError):       # Python 3.10 or broken: better one hint too many
            return data

    return [p for p in sorted({*change.added, *change.changed, *change.deleted})
            if _is_ruff_config(p) and settings(old, p) != settings(new, p)]


# ---------------------------------------------------------------------------
# Text for people
# ---------------------------------------------------------------------------

def render(report: DiffReport) -> str:
    from toolboxv2.tb_core.lang import T
    f = report.files
    out = [T("Neu gegenüber {0}: {1} geändert, {2} hinzugefügt, {3} gelöscht, {4} umbenannt · {5} s", report.old,
             len(f["changed"]), len(f["added"]), len(f["deleted"]), len(f["renamed"]), f"{report.seconds:.1f}")]
    for name, m in report.metrics.items():
        if m.status == "failed":
            text = T("NICHT GEPRÜFT: {0}", m.reason)
        elif m.status == "ran":
            text = T("{0} neu · {1} Dateien · {2} s", m.new, m.files, f"{m.seconds:.1f}")
        else:
            text = T("keine passende Datei geändert")
        out.append(f"  {name:<11} {text}")
    metric = None
    for i in report.issues:
        if i.metric != metric:
            metric = i.metric
            out += ["", metric]
        message = i.message
        if i.value is not None:
            name = message.split(":", 1)[0]
            message = (T("{0}: Komplexität {1}, neue Funktion", name, i.value) if i.old_value is None
                       else T("{0}: Komplexität {1}, vorher {2}", name, i.value, i.old_value))
        out.append(f"  {i.file}:{i.line}  {i.rule}  {message}")
    if report.suppressions:
        out += ["", T("Neue Ausnahmen (noqa, nosec), dort meldet kein Werkzeug etwas:")]
        out += [f"  {s['file']}:{s['line']}  {s['text'][:120]}" for s in report.suppressions]
    kinds = Counter(Path(x["file"]).suffix or Path(x["file"]).name for x in f["not_checked"])
    if kinds:
        out += ["", T("Kein Werkzeug für: {0}", ", ".join(f"{n}× {k}" for k, n in kinds.most_common()))]
    for note in report.notes:
        files = ", ".join(note["files"][:5]) + (" …" if len(note["files"]) > 5 else "")
        out += ["", {
            "ruff_config_changed": T("Die Lint-Regeln selbst wurden geändert: {0}", files),
            "old_not_readable": T("Vorher nicht lesbar, daher gilt dort alles als neu: {0}", files),
            "folders_left_out": T("Nicht verglichene Ordner: {0}", files),
        }[note["kind"]]]
    return "\n".join(out)
