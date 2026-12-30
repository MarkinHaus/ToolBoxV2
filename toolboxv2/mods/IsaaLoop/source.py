"""The repository of a run: taken from the project, changed by the agents, given back by `apply` (specs §2)."""
import json
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import uuid
from pathlib import Path, PurePosixPath

from toolboxv2.mods.isaa.base.bench.core import write_atomic
from toolboxv2.tb_core.lang import T

from .package import Package, git_env, git_root

MAX_BYTES = 200 * 1024 ** 2
JUNK = {"__pycache__", ".pytest_cache", ".git"}
# The run compares bytes: no attribute of the project may change files on their way in or out
ATTRIBUTES = "* -text !eol !working-tree-encoding !filter !ident\n"
PEERS = ".peers"                                        # here an agent finds the state of another one


class SourceError(RuntimeError):
    pass


class Undecided(SourceError):
    """The project has changes that are not committed, and nobody said what to do with them."""


class TooLarge(SourceError):
    pass


def git(folder, *args, env=None, input=None, text=True):
    """No hooks, no signing, no lock files in a repository that is only read."""
    r = subprocess.run(["git", "--no-optional-locks", "--literal-pathspecs", "-c", f"core.hooksPath={os.devnull}", "-c", "commit.gpgsign=false",
                        "-c", "core.autocrlf=false", "-c", "core.quotepath=false", "-c", "protocol.file.allow=always",
                        "-c", "diff.noprefix=false", "-c", "diff.mnemonicPrefix=false", "-c", "diff.relative=false",
                        "-c", "diff.context=3", "-c", "diff.interHunkContext=0",
                        *map(str, args)],
                       cwd=folder, capture_output=True, input=input, env={**git_env(), "LANGUAGE": "en", **(env or {})})
    if r.returncode:
        raise SourceError(f"git {' '.join(map(str, args[:3]))}: {r.stderr.decode(errors='replace').strip()[-800:]}")
    return r.stdout.decode(errors="surrogateescape").strip() if text else r.stdout


AUTHOR = ("-c", "user.name=isaa loop", "-c", "user.email=isaa-loop@localhost")


def _remove(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)


def _junk(path: PurePosixPath) -> bool:
    """Also every name that git takes for .git on some system."""
    return any(p in JUNK or re.fullmatch(r"\.git[ .]*|git~\d", p, re.I) for p in path.parts)


def _place(tree: Path, name: str) -> Path:
    """tree/name; never through a link, that could lead into the real project."""
    path = tree / name
    if path != tree and path.parent.resolve() != tree.resolve() / PurePosixPath(name).parent:
        raise SourceError(T("{0} führt über einen Link", name))
    return path


def _inside(path: PurePosixPath, folders) -> bool:
    return any(path.is_relative_to(PurePosixPath(f)) for f in folders)


def changes(project: Path) -> list[str]:
    """Paths that differ from HEAD, new files included, ignored ones not."""
    return [name for _, name in _status(project)]


def _status(project: Path) -> list[tuple[str, str]]:
    """(two letters of git, path)"""
    out = git(project, "status", "--porcelain=v1", "-z", "--no-renames", "-uall", text=False)
    return [(x[:2].decode(), os.fsdecode(x[3:])) for x in out.split(b"\0") if x]


class Workspace:
    """folder/repo: the history of the run; folder/tree: the checkout the results of the agent go into."""

    def __init__(self, folder: Path, package: Package):
        self.folder, self.package = Path(folder), package
        self.repo, self.tree = self.folder / "repo", self.folder / "tree"
        self.whole = self.folder / "whole"              # there: the project has no git, a .gitignore in it means nothing
        self.left_out: list[str] = []                   # what git ignores in the last result

    # -- take -----------------------------------------------------------------------
    def create(self, with_changes=None) -> dict:
        """-> {"base": commit to start from, "head": commit of the project, "" = a repository without one, None = no git}"""
        root, head = self.package.root, None
        is_git = self.package.source.path is not None and git_root(root) is not None
        changed = []
        if is_git:
            try:
                head = git(root, "rev-parse", "HEAD")
            except SourceError:
                head = ""                               # just made by `git init`
            changed = changes(root)
            if changed and with_changes is None:
                raise Undecided(T("In {0} sind {1} Änderungen nicht committet. Mit changes=with-changes gehören sie zum "
                                  "Ausgangsstand, mit changes=only-committed nicht.", root, len(changed)))
        self.repo.mkdir(parents=True)
        git(self.repo, "init", "-q", f"--object-format={git(root, 'rev-parse', '--show-object-format') if is_git else 'sha1'}")
        git(self.repo, "config", "gc.auto", "0")
        git(self.repo, "config", "core.excludesFile", os.devnull)       # what the user ignores everywhere is their affair
        (self.repo / ".git/info").mkdir(exist_ok=True)
        (self.repo / ".git/info/attributes").write_text(ATTRIBUTES)
        if not is_git:
            self.whole.touch()
        if is_git:
            if head:
                git(self.repo, "fetch", "-q", "--no-tags", "--depth", "1",
                    # git has just accepted the project, but asks once more about its .git
                    "--upload-pack", "git -c safe.directory=* upload-pack", root.as_uri(), "HEAD")
                git(self.repo, "checkout", "-q", "--detach", head)
            else:
                self._commit(self.repo, "start")
            if changed and with_changes:
                self._take_changes(root)
        else:
            if root.is_dir():                           # without a project, `start` may be missing: from nothing
                data = self.folder.parent.parent        # the project may contain the folder with the runs
                shutil.copytree(root, self.repo, symlinks=True, dirs_exist_ok=True,
                                ignore=lambda d, names: [n for n in names if n in JUNK or Path(d, n) == data])
            self._commit(self.repo, "start")
        base = git(self.repo, "rev-parse", "HEAD")
        git(self.repo, "update-ref", "refs/loop/base", base)
        git(self.repo, "worktree", "add", "-q", "--detach", self.tree, base)
        for name in self.package.source.edit:
            if not os.path.lexists(_place(self.tree, name)) and self._left_out(root, name, is_git):
                raise SourceError(T("source.edit: {0} fehlt im Ausgangsstand. Git ignoriert es, oder es ist nicht committet", name))
        size = sum(f.lstat().st_size for name in self.package.source.edit for f in [_place(self.tree, name)] if os.path.lexists(f)
                   for f in ([f] if not f.is_dir() else f.rglob("*")) if not f.is_dir() and ".git" not in f.parts)
        if size > MAX_BYTES:
            raise TooLarge(T("Was die Agents ändern dürfen (edit), ist zusammen größer als {0} MB. Grenze es ein.",
                             MAX_BYTES // 1024 ** 2))
        return {"base": base, "head": head, "submodules": [n for mode, n in self._entries(base) if mode == "160000"],
                "filtered": self._filtered(root, git(root, "ls-files", "-z").split("\0")) if is_git else []}

    @staticmethod
    def _left_out(root: Path, name: str, is_git: bool) -> bool:
        """Is there something, or could never come back, that the start does not have?"""
        path = root / name
        if path.is_file() or path.is_dir() and any(not f.is_dir() and not _junk(f.relative_to(root)) for f in path.rglob("*")):
            return True
        try:
            return is_git and git(root, "check-ignore", "-q", "--", name) == ""
        except SourceError:                             # not ignored
            return False

    def _take_changes(self, root: Path) -> None:
        """A commit of what the user has not committed. Git makes it itself, as `git add` would, but in a copy of its
        index and with the store of the run: line endings, filters, rights and links are its affair, and the project
        stays as it is."""
        def place(what):
            return root / git(root, "rev-parse", "--git-path", what)
        index = self.folder / "index"
        if place("index").exists():
            shutil.copy2(place("index"), index)
        env = {"GIT_INDEX_FILE": str(index), "GIT_OBJECT_DIRECTORY": str(self.repo / ".git/objects"),
               "GIT_ALTERNATE_OBJECT_DIRECTORIES": json.dumps(place("objects").as_posix(), ensure_ascii=False)}
        ends = git(root, "config", "--get-all", "core.autocrlf").split()[:-1]      # the last one is that of git() above
        ask = ("-c", f"core.autocrlf={ends[-1] if ends else 'false'}", "-c", "core.safecrlf=false", "-c", "core.splitIndex=false")

        status = _status(root)
        new = {n for how, n in status if how == "??"}
        subs = {x.partition("\t")[2] for x in git(root, "ls-files", "-s", "-z", env=env).split("\0") if x.startswith("160000")}
        idle = {n for n in subs if (root / n).is_dir() and not any((root / n).iterdir())}      # never fetched: unchanged
        subs = {n for n in subs if os.path.lexists(root / n / ".git")}         # still a repository of its own
        dropped = {n for how, n in status if how == "D "}       # the user does not want them in git any more

        def gone(name):                                 # also when a folder or a link took the place of it or of its folder
            path = root / name
            return name in dropped and name not in new or not os.path.lexists(path) \
                or any((root / p).is_symlink() for p in PurePosixPath(name).parents if p.name) \
                or path.is_dir() and not path.is_symlink() and name not in subs
        names = list(dict.fromkeys(n for _, n in status if not n.endswith("/") and n not in idle))    # "/": another repository, never added
        for how, some in ((["--force-remove"], [n for n in names if gone(n)]),
                          (["--ignore-skip-worktree-entries", "--add", "--replace"], [n for n in names if not gone(n)])):
            git(root, *ask, "update-index", *how, "-z", "--stdin", input=b"".join(os.fsencode(n) + b"\0" for n in some), env=env)
        parent = git(self.repo, "rev-parse", "HEAD")
        new = git(root, *AUTHOR, "commit-tree", git(root, *ask, "write-tree", env=env), "-p", parent,
                  "-m", "changes that were not committed", env=env)
        # What was staged before lies in the store of the project only
        pack = git(root, "pack-objects", "--revs", "--stdout", "-q", input=f"{new}\n^{parent}\n".encode(), text=False, env=env)
        git(self.repo, "index-pack", "--stdin", input=pack)
        git(self.repo, "checkout", "-q", "--detach", "--force", new)
        index.unlink()

    @staticmethod
    def _filtered(root: Path, names: list[str]) -> list[str]:
        """Files that git stores in another form than the user sees them, e.g. with LFS. The run sees what is stored."""
        got = git(root, "check-attr", "-z", "--stdin", "filter", text=False,
                  input=b"".join(os.fsencode(n) + b"\0" for n in names if n))
        parts = got.decode(errors="surrogateescape").split("\0")
        return [name for name, value in zip(parts[::3], parts[2::3]) if value not in ("unspecified", "unset")]

    def _entries(self, commit: str) -> list[tuple[str, str]]:
        """(mode, path) of every file"""
        lines = git(self.repo, "ls-tree", "-r", "-z", commit).split("\0")
        return [(x.split(" ", 1)[0], x.partition("\t")[2]) for x in lines if x]

    def unlock(self) -> None:
        """A process that was killed leaves its lock files behind. Only for the one process that works on the run."""
        for lock in (self.repo / ".git").rglob("*.lock"):
            lock.unlink()

    def _commit(self, tree: Path, message: str) -> str:
        git(tree, "add", "-A", *(["-f"] if self.whole.exists() else []))
        git(tree, *AUTHOR, "commit", "-q", "--allow-empty", "-m", message)
        return git(tree, "rev-parse", "HEAD")

    # -- to the agent and back ------------------------------------------------------
    def export(self, commit: str, folder: Path) -> Path:
        """The files of a commit, without git."""
        _remove(folder)
        folder.mkdir(parents=True)
        return self._fill(commit, folder)

    def _fill(self, commit: str, folder: Path) -> Path:
        index = {"GIT_INDEX_FILE": str(self.folder / f"index-{uuid.uuid4().hex[:8]}")}
        try:
            git(self.repo, "read-tree", commit, env=index)
            git(self.repo, "checkout-index", "-a", f"--prefix={folder}/", env=index)
        finally:
            Path(index["GIT_INDEX_FILE"]).unlink(missing_ok=True)
        return folder

    def pack(self, commit: str, target: Path, peer: str | None = None) -> Path:
        """peer: a commit whose edit paths go along below .peers/best"""
        with tempfile.TemporaryDirectory(dir=self.folder) as tmp:
            files = self.export(commit, Path(tmp) / "f")
            _remove(files / PEERS)
            with tarfile.open(target, "w") as tar:
                tar.add(files, arcname=".")
                if peer:
                    best = self.export(peer, Path(tmp) / "peer")
                    _remove(best / PEERS)
                    for name in self.package.source.edit:
                        if os.path.lexists(best / name):
                            tar.add(best / name, arcname=PurePosixPath(PEERS, "best", name).as_posix())
        return target

    def same(self, commit: str) -> str:
        """Equal for commits with equal files."""
        return git(self.repo, "rev-parse", f"{commit}^{{tree}}")

    def take(self, archive: Path, commit: str, base: str, message: str):
        """Put the edit paths of an archive from the sandbox on top of `commit`. -> new commit, None = no change.

        The archive is foreign data: only plain files count, only below the edit paths, never below forbid."""
        source, tree = self.package.source, self.tree
        git(tree, "checkout", "-q", "--detach", "--force", commit)
        git(tree, "clean", "-qfdx")
        with tempfile.TemporaryDirectory(dir=self.folder) as tmp:
            links = self._unpack(archive, Path(tmp))
            for name in source.edit:
                target, new = _place(tree, name), Path(tmp) / name
                if PurePosixPath(name) == PurePosixPath("."):
                    for old in tree.iterdir():
                        if old.name != ".git":
                            _remove(old)
                    shutil.copytree(new, tree, dirs_exist_ok=True)
                    continue
                _remove(target)
                if new.is_dir():
                    shutil.copytree(new, target)
                elif new.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(new, target)
        for mode, name in self._entries(commit):        # what never comes back from the sandbox
            path = PurePosixPath(name)
            if not _inside(path, source.edit):
                continue
            if mode == "160000":                        # a submodule: an empty folder means "unchanged"
                _remove(_place(tree, name))
                (tree / name).mkdir(parents=True)
            elif _junk(path) or mode == "120000" and links.get(name) == git(tree, "show", f"{commit}:{name}"):
                git(tree, "checkout", "-q", commit, "--", name)
        for name in (*source.forbid, PEERS):
            _remove(_place(tree, name))
            if git(tree, "ls-tree", base, "--", name):
                git(tree, "checkout", "-q", base, "--", name)
        new = self._commit(tree, message)
        self.left_out = [x for x in git(tree, "ls-files", "-z", "-o", "-i", "--exclude-standard", "--directory").split("\0") if x]
        return None if git(tree, "rev-parse", f"{new}^{{tree}}") == git(tree, "rev-parse", f"{commit}^{{tree}}") else new

    def _unpack(self, archive: Path, folder: Path) -> dict:
        source, total, links = self.package.source, 0, {}
        with tarfile.open(archive, "r:") as tar:
            for member in tar:
                path = PurePosixPath(member.name)
                if path.is_absolute() or ".." in path.parts or _junk(path) \
                        or not _inside(path, source.edit) or _inside(path, source.forbid):
                    continue
                target = folder / path
                if member.issym():
                    links[path.as_posix()] = member.linkname
                elif member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                elif member.isreg() or member.islnk():
                    data = tar.extractfile(member)      # of a hard link: the file it stands for
                    total += data.seek(0, os.SEEK_END)
                    data.seek(0)
                    if total > MAX_BYTES:
                        raise TooLarge(T("Das Ergebnis ist größer als {0} MB", MAX_BYTES // 1024 ** 2))
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with target.open("wb") as f:
                        shutil.copyfileobj(data, f)
                    target.chmod(0o755 if member.mode & 0o100 else 0o644)
        return links

    def variant(self, base: str, files: dict, name: str) -> str:
        """`base` with some files replaced -> commit"""
        source, tree = self.package.source, self.tree
        git(tree, "checkout", "-q", "--detach", "--force", base)
        git(tree, "clean", "-qfdx")
        for file, content in files.items():
            path, target = PurePosixPath(file), tree / file
            if path.is_absolute() or ".." in path.parts or _junk(path) or not _inside(path, source.edit) \
                    or _inside(path, source.forbid) or not target.resolve().is_relative_to(tree.resolve()):
                raise SourceError(f"{name}: {file} is not below source.edit")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(str(content), encoding="utf-8")
        new = self._commit(tree, name)
        if git(tree, "rev-parse", f"{new}^{{tree}}") == git(tree, "rev-parse", f"{base}^{{tree}}"):
            raise SourceError(f"{name} changes nothing")
        return new

    def remember(self, commit: str, number: int | str) -> None:
        """Discarded states stay readable too."""
        git(self.repo, "update-ref", f"refs/loop/round-{number}", commit)

    # -- give back --------------------------------------------------------------------
    def diff(self, a: str, b: str) -> str:
        return git(self.repo, "diff", "--no-ext-diff", "--no-textconv", "--no-color", "--submodule=short", a, b)

    def changed(self, a: str, b: str) -> list[str]:
        return [x for x in git(self.repo, "diff", "--name-only", "--no-renames", "-z", a, b).split("\0") if x]

    def to_branch(self, head: str, best: str, message: str) -> str:
        """One commit on top of the commit the run started from ("" = the first one). Neither the files nor HEAD of the project change."""
        root, branch = self.package.root, f"loop/{self.package.name}"
        patch = git(self.repo, "diff", "--binary", "--full-index", "--no-ext-diff", "--no-textconv", "--no-color", "--submodule=short",
                    head or git(self.repo, "hash-object", "-t", "tree", "--stdin", input=b""), best, text=False)
        with tempfile.TemporaryDirectory(dir=self.folder) as tmp:
            index = {"GIT_INDEX_FILE": str(Path(tmp) / "index")}
            git(root, "read-tree", *([head] if head else ["--empty"]), env=index)
            if patch:
                git(root, "apply", "--cached", "--whitespace=nowarn", "-", env=index, input=patch)
            tree = git(root, "write-tree", env=index)
        commit = git(root, *(AUTHOR if not self._has_user(root) else ()), "commit-tree", tree,
                     *(["-p", head] if head else []), "-m", message)
        try:
            git(root, "update-ref", f"refs/heads/{branch}", commit, "0" * len(commit))      # only if it is new
        except SourceError as e:
            try:
                git(root, "rev-parse", "--verify", "-q", f"refs/heads/{branch}")
            except SourceError:
                raise SourceError(T("Der Branch {0} lässt sich nicht anlegen: {1}", branch, e)) from None
            raise SourceError(T("Den Branch {0} gibt es schon. Benenne ihn um oder lösche ihn, dann noch einmal.",
                                branch)) from None
        return branch

    @staticmethod
    def _has_user(root: Path) -> bool:
        try:
            return bool(git(root, "config", "user.email") and git(root, "config", "user.name"))
        except SourceError:
            return False

    def _blobs(self, commits: list[str], names: list[str]) -> dict:
        """{commit: {name: (content, mode)}} for files and links. The content of a link is where it leads."""
        names, found = set(names), {}
        for commit in commits:
            lines = (x.split(" ", 2) for x in git(self.repo, "ls-tree", "-r", "-z", commit).split("\0") if x)
            found[commit] = {name: (id_, mode) for mode, kind, rest in lines if kind == "blob"
                             for id_, _, name in [rest.partition("\t")] if name in names}
        ids = sorted({id_ for files in found.values() for id_, _ in files.values()})
        out = git(self.repo, "cat-file", "--batch", input="".join(x + "\n" for x in ids).encode(), text=False)
        content, at = {}, 0
        for id_ in ids:                                 # "<id> blob <size>", the content, an empty line
            begin = out.index(b"\n", at) + 1
            end = begin + int(out[at:begin].split()[2])
            content[id_], at = out[begin:end], end + 1
        return {c: {n: (content[id_], mode) for n, (id_, mode) in files.items()} for c, files in found.items()}

    def to_folder(self, base: str, best: str) -> list[str]:
        """Copy the changes into a project without git. Files that changed since the start stop everything."""
        root, note = self.package.root, self.folder / "applied"
        # What was copied before is ours too, also by a copy that broke off
        states = [base, best] + (note.read_text().split() if note.exists() else [])
        names = sorted({n for s in states for n in self.changed(s, best)})
        blobs = self._blobs(list(dict.fromkeys(states)), names)
        new = {n: blobs[best].get(n) for n in names}
        gone = {n for n in names if new[n] is None}

        def untouched(name: str, state: str) -> bool:
            now, old = root / name, blobs[state].get(name)
            for p in PurePosixPath(name).parents:       # a link or a file stands where its folder would be: it is not there
                if p.name and ((root / p).is_symlink() or os.path.lexists(root / p) and not (root / p).is_dir()):
                    return old is None and (p.as_posix() in gone or name in gone)
            if old is None:                             # a folder may stand there, if all of it is ours
                return not os.path.lexists(now) or now.is_dir() and not now.is_symlink() and all(
                    ours(f.relative_to(root).as_posix()) for f in now.rglob("*") if f.is_symlink() or not f.is_dir())
            if now.is_symlink():
                return old[1] == "120000" and os.fsencode(os.readlink(now)) == old[0]
            return old[1] != "120000" and now.is_file() and now.read_bytes() == old[0]

        def ours(name: str) -> bool:
            return any(untouched(name, s) for s in states)
        if moved := [n for n in names if not ours(n)]:
            raise SourceError(T("Seit dem Start geändert, nichts wurde kopiert: {0}", ", ".join(moved)))
        try:
            write_atomic(note, "\n".join(dict.fromkeys(states[1:])))
            self._copy(root, new, gone)
        except OSError as e:
            raise SourceError(T("Nicht alles ließ sich kopieren: {0}. Behebe das, dann noch einmal übernehmen", e)) from None
        return names

    @staticmethod
    def _copy(root: Path, new: dict, gone: set) -> None:
        for name in sorted(gone):                       # a link before what seems to be in it
            if any((root / p).is_symlink() for p in PurePosixPath(name).parents if p.name):
                continue
            if os.path.lexists(root / name) and ((root / name).is_symlink() or not (root / name).is_dir()):
                (root / name).unlink()
        for name in new:
            if new[name] is None:
                continue
            content, mode = new[name]
            target = root / name
            if target.is_dir() and not target.is_symlink():
                shutil.rmtree(target)                   # only empty folders are left in it
            target.parent.mkdir(parents=True, exist_ok=True)
            part = target.with_name(f".{uuid.uuid4().hex}.part")    # a full disk must not cost the old file
            try:
                if mode == "120000":
                    part.symlink_to(os.fsdecode(content))
                    os.replace(part, target)
                    continue
                part.write_bytes(content)
                rights = (target if target.exists() and not target.is_symlink() else part).stat().st_mode & 0o777
                part.chmod(rights | 0o111 if mode == "100755" else rights & ~0o111)
                os.replace(part, target)
            except OSError:
                part.unlink(missing_ok=True)
                raise

    def to_new(self, best: str, folder: Path) -> None:
        if folder.exists() and (not folder.is_dir() or any(folder.iterdir())):
            raise SourceError(T("{0} ist nicht leer", folder))
        folder.mkdir(parents=True, exist_ok=True)       # an empty one stays, somebody may stand in it
        try:
            self._fill(best, folder)
        except BaseException:                           # a half copy would stand in the way of the next try
            for part in folder.iterdir():
                _remove(part)
            raise
