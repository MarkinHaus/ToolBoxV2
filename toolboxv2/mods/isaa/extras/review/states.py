"""The two states `old` and `new` as plain folders, diffs and patches between them. The project is only read (specs §1, §3)."""
import json
import os
import shutil
import subprocess
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from toolboxv2.mods.isaa.extras.review import facts
from toolboxv2.tb_core.lang import T

PREFIX = "tb_review_"
EMPTY = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"


class ReviewError(RuntimeError):
    """The review cannot start; the text says why."""


def git(folder, *args, own=False, **env) -> bytes:
    """Reads only: no locks, no hooks. own: a repository of ours, bytes stay as they are."""
    more = ("-c", "core.autocrlf=false", "-c", "core.safecrlf=false") if own else ()
    r = subprocess.run(["git", "--no-optional-locks", "--literal-pathspecs", "-c", f"core.hooksPath={os.devnull}",
                        "-c", "core.quotepath=false", "-c", "core.fsmonitor=false", *more, *map(str, args)],
                       cwd=folder, capture_output=True, env={**os.environ, "LANGUAGE": "en", **env})
    if r.returncode:
        raise ReviewError(f"git {args[0]}: {r.stderr.decode(errors='replace').strip()[-600:]}")
    return r.stdout


def _names(out: bytes) -> list[str]:
    return [os.fsdecode(x) for x in out.split(b"\0") if x]


@dataclass
class States:
    old: Path
    new: Path
    base: str = ""                                          # commit of `old`, "" = none
    unversioned: list[str] = field(default_factory=list)
    files: list[str] = field(default_factory=list)          # that differ


class Temp:
    """The folder of one run. What a killed run left behind is removed by the next one (S16)."""

    def __init__(self):
        import psutil
        self.id = uuid.uuid4().hex[:8]
        self.folder = Path(tempfile.mkdtemp(prefix=PREFIX)).resolve()
        self.boxes: list[str] = []
        self.closed, self.places = False, []
        self._owner = {"pid": os.getpid(), "started": psutil.Process().create_time()}
        self._save()

    def _save(self) -> None:
        (self.folder / "owner.json").write_text(json.dumps({**self._owner, "boxes": self.boxes}))

    def note_box(self, name: str) -> None:
        """Before the container starts, so that it is found again in any case."""
        self.boxes.append(name)
        self._save()

    def remove(self) -> None:
        """Threads may still be at work: first nothing new starts, then everything stops."""
        self.closed = True
        for place in self.places:
            place.stop()
        _remove(self.folder, self.boxes)

    @staticmethod
    def sweep() -> None:
        import psutil
        for folder in Path(tempfile.gettempdir()).glob(f"{PREFIX}*"):
            try:
                owner = json.loads((folder / "owner.json").read_text())
            except (OSError, ValueError):
                if folder.is_dir() and time.time() - folder.stat().st_mtime > 3600:     # not one that is just being made
                    shutil.rmtree(folder, ignore_errors=True)
                continue
            try:
                alive = psutil.Process(owner["pid"]).create_time() == owner["started"]
            except psutil.NoSuchProcess:
                alive = False
            except psutil.AccessDenied:                                                  # of somebody else
                alive = True
            if not alive:
                _remove(folder, owner["boxes"])


def _remove(folder: Path, boxes: list[str]) -> None:
    from toolboxv2.mods.isaa.base.patch.sandbox_backend import DockerLifecycle
    for name in boxes:
        DockerLifecycle(name, private_global=str(folder)).stop()
    shutil.rmtree(folder, ignore_errors=True)


def project_root(folder: str | Path) -> Path:
    folder = Path(folder).expanduser()
    if not folder.is_dir():
        raise ReviewError(T("Ordner {0} gibt es nicht", folder))
    return Path(os.fsdecode(git(folder, "rev-parse", "--show-toplevel")).rstrip("\r\n"))


def commit(root: Path, name: str) -> str:
    try:
        return git(root, "rev-parse", "--verify", "--end-of-options", f"{name}^{{commit}}").decode().strip()
    except ReviewError:
        raise ReviewError(T("Commit {0} gibt es nicht", name)) from None


def export(root: Path, temp: Path, commits: str = "") -> States:
    """HEAD against the versioned files as they lie there, or commit a against commit b ("a..b")."""
    old, new, unversioned = temp / "old", temp / "new", []
    if commits:
        a, dots, b = commits.partition("..")
        if not a or b.startswith("."):
            raise ReviewError(T("range={0}: erwartet wird a..b", commits))
        base, end = commit(root, a), commit(root, b if dots and b else "HEAD")
        _checkout(root, end, new)
    else:
        base = commit(root, "HEAD")
        _copy(root, new)
        unversioned = _names(git(root, "ls-files", "-z", "--others", "--exclude-standard"))
    _checkout(root, base, old)
    return States(old, new, base, unversioned, facts.differing(old, new))


def drop_ignored(root: Path, folder: Path, files: list[str]) -> None:
    """Logs and the like that Git ignores are no part of a patch."""
    r = subprocess.run(["git", "--no-optional-locks", "check-ignore", "--no-index", "-z", "--stdin"], cwd=root, capture_output=True,
                       input=b"\0".join(os.fsencode(f) for f in files))
    if r.returncode > 1:                                        # 1: none of them
        raise ReviewError(f"git check-ignore: {r.stderr.decode(errors='replace').strip()}")
    versioned = set(_names(git(root, "ls-files", "-z")))
    for f in set(_names(r.stdout)) - versioned:
        (folder / f).unlink(missing_ok=True)


def _checkout(root: Path, sha: str, target: Path) -> None:
    target.mkdir()
    index = str(target.with_suffix(".index"))                   # never the one of the user
    git(root, "read-tree", sha, GIT_INDEX_FILE=index)
    git(root, "checkout-index", "-a", "-q", f"--prefix={target.as_posix()}/", GIT_INDEX_FILE=index)


def _copy(root: Path, target: Path) -> None:
    target.mkdir()
    for name in dict.fromkeys(_names(git(root, "ls-files", "-z"))):
        source = root / name
        if source.is_symlink() or source.is_file():             # deleted ones and submodules are not there
            (target / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target / name, follow_symlinks=False)


class History:
    """A repository of our own, only to compare folders. Knows nothing of the project."""

    def __init__(self, temp: Path):
        self.temp = temp
        self.repo = temp / "history.git"
        git(temp, "init", "-q", "--bare", self.repo, own=True)
        (self.repo / "info").mkdir(exist_ok=True)
        (self.repo / "info/attributes").write_text("* -text !eol !ident !filter !working-tree-encoding\n")
        (self.repo / "info/exclude").write_text("__pycache__/\n*.pyc\n.pytest_cache/\n.ruff_cache/\n")

    def _tree(self, folder: Path, files: list[str]) -> str:
        """A tree with these files only: the others are the same on both sides."""
        env = {"GIT_DIR": str(self.repo), "GIT_WORK_TREE": str(folder), "GIT_INDEX_FILE": str(self.temp / f"{uuid.uuid4().hex}.index")}
        there = [f for f in files if (folder / f).is_file()]
        for i in range(0, len(there), 200):
            git(folder, "add", "-f", "--", *there[i:i + 200], own=True, **env)
        return git(folder, "write-tree", own=True, **env).decode().strip() if there else EMPTY

    def diff(self, a: Path, b: Path, files: list[str], *options, old="old/", new="new/") -> str:
        if not files:
            return ""
        trees = self._tree(a, files), self._tree(b, files)
        out = git(self.temp, "diff", "--no-ext-diff", "--no-textconv", "--no-color", f"--src-prefix={old}", f"--dst-prefix={new}",
                  *options, *trees, own=True, GIT_DIR=str(self.repo))
        return out.decode("utf-8", "surrogateescape")

    def patch(self, a: Path, b: Path, files: list[str]) -> str:
        """For `git apply` in the project"""
        return self.diff(a, b, files, "--binary", "--full-index", "--no-renames", old="a/", new="b/")
