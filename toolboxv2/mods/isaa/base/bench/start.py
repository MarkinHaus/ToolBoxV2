"""Startstand einer Aufgabe als Git-Repo mit genau einem Commit: ein alter Stand der ToolBox (Commit) oder der Ordner
`files/` der Aufgabe (Specs v2 §1, G10, G30). `origin` ist das eine (str) oder das andere (Path)."""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import tempfile
import time
import uuid
from pathlib import Path

from toolboxv2.mods.isaa.base.bench import paths
from toolboxv2.tb_core.lang import T

GITHUB = "https://github.com/MarkinHaus/ToolBoxV2"
# erzeugt, nie Arbeit des Agenten
IGNORED = "toolboxv2/tb_web/tbjs/dist/\n__pycache__/\n.pytest_cache/\n"
ATTRIBUTES = "* -text -filter\n"        # Dateien genau so, wie sie im Commit stehen: keine Zeilenenden, kein LFS
WHO = {f"GIT_{a}_{b}": v for a in ("AUTHOR", "COMMITTER")
       for b, v in (("NAME", "tb"), ("EMAIL", "tb@localhost"), ("DATE", "2026-01-01T00:00:00Z"))}


def _git(*args, cwd=None, user_config=False, **env) -> str:
    """Ohne die Git-Einstellungen des Nutzers (Zeilenenden, Hooks, Signatur), ausser zum Holen aus dem Netz."""
    quiet = {} if user_config else {"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}
    base = {k: v for k, v in os.environ.items() if k not in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE")}
    r = subprocess.run(["git", "-c", "core.autocrlf=false", "-c", "core.longpaths=true", "-c", "safe.directory=*", *args],
                       cwd=cwd, env={**base, **quiet, "GIT_TERMINAL_PROMPT": "0", **WHO, **env}, capture_output=True)
    if r.returncode:
        raise ValueError(f"git {next(a for a in args if a[0] != '-')}: {r.stderr.decode('utf-8', 'replace').strip()[-600:]}")
    return r.stdout.decode("utf-8", "replace")


def _local_repo(sha: str) -> Path | None:
    import toolboxv2
    root = Path(toolboxv2.__file__).resolve().parents[1]
    if not (root / ".git").exists():
        return None
    try:
        _git("cat-file", "-e", f"{sha}^{{commit}}", cwd=root)
    except ValueError:
        return None
    return root


def _fetch(sha: str, git_dir: Path) -> None:
    fetch = ("fetch", "-q", "--no-tags", "--depth", "1")
    if repo := _local_repo(sha):
        _git("-c", "uploadpack.allowAnySHA1InWant=true", *fetch, repo.as_uri(), sha, cwd=git_dir)
        return
    try:
        _git(*fetch, GITHUB, sha, cwd=git_dir, user_config=True)
    except ValueError as e:
        raise ValueError(T("Start-Commit {0} gibt es weder im lokalen Git noch auf GitHub: {1}", sha, e)) from e


def _tree(git_dir: Path, folder: Path) -> str:
    """Inhalt eines Ordners als Git-Tree. Die Kennung ist zugleich der Schluessel fuer den Zwischenspeicher."""
    _rules(git_dir)
    with tempfile.TemporaryDirectory() as t:
        env = {"GIT_INDEX_FILE": str(Path(t) / "index")}
        _git(f"--git-dir={git_dir}", f"--work-tree={folder}", "add", "-A", cwd=folder, **env)
        return _git(f"--git-dir={git_dir}", "write-tree", cwd=folder, **env).strip()


def resolve(ref: str) -> str:
    """HEAD, Branch oder kurzer Commit -> voller Commit, aus dem lokalen Git."""
    import toolboxv2
    return _git("rev-parse", "--verify", f"{ref}^{{commit}}", cwd=Path(toolboxv2.__file__).resolve().parents[1]).strip()


def prepare(origin: str | Path) -> Path:
    """Nacktes Repo mit genau einem Commit ohne Vorgaenger. Einmal je Stand, danach aus dem Zwischenspeicher."""
    if not shutil.which("git"):
        raise ValueError(T("Der Bench braucht git, es ist nicht installiert"))
    cache = paths.bench_dir() / "start"
    if isinstance(origin, str) and (done := cache / f"{origin}.git").exists():
        _rules(done)
        return done
    cache.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="new-", dir=cache))
    try:
        _git("init", "-q", "--bare", str(tmp))
        if isinstance(origin, Path):
            tree = _tree(tmp, origin)
            done = cache / f"files-{tree}.git"
            if done.exists():
                return done
        else:
            _fetch(origin, tmp)
            tree = f"{origin}^{{tree}}"
        commit = _git("commit-tree", tree, "-m", "Start", cwd=tmp).strip()
        _git("update-ref", "refs/heads/main", commit, cwd=tmp)
        _git("symbolic-ref", "HEAD", "refs/heads/main", cwd=tmp)
        _rules(tmp)
        try:
            tmp.rename(done)
        except OSError:                 # ein anderer Auftrag war schneller
            if not done.exists():
                raise
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return done


def _rules(git_dir: Path) -> None:
    (git_dir / "info").mkdir(exist_ok=True)
    for name, text in (("exclude", IGNORED), ("attributes", ATTRIBUTES)):
        f = git_dir / "info" / name
        # der Zwischenspeicher gehoert allen Aufgaben, die gerade laufen: nur anfassen, wenn noetig, und nie halb
        if not f.exists() or f.read_text(encoding="utf-8") != text:
            tmp = f.with_name(f"{name}.{uuid.uuid4().hex}")
            tmp.write_text(text, encoding="utf-8")
            os.replace(tmp, f)


def checkout(origin: str | Path, work: Path) -> None:
    _git("clone", "-q", "--no-hardlinks", "--no-checkout", "-b", "main", str(prepare(origin)), str(work))
    _git("remote", "remove", "origin", cwd=work)
    _rules(work / ".git")
    # neu festhalten: in aelteren Zwischenspeichern steht der Bench als Autor (G39)
    _git("update-ref", "refs/heads/main", _git("commit-tree", "main^{tree}", "-m", "Start", cwd=work).strip(), cwd=work)
    _git("checkout", "-q", "main", cwd=work)
    if isinstance(origin, Path):        # ein Ordner mit Belegen ist kein Git-Repo, und seine Dateien sind nicht alle von eben (G71)
        _remove(work / ".git")
        for p in work.rglob("*"):
            if p.is_file():
                age = 1 + int(hashlib.sha256(p.relative_to(work).as_posix().encode()).hexdigest(), 16) % (11 * 86400) / 86400
                os.utime(p, (t := time.time() - age * 86400, t))


def _remove(folder: Path) -> None:
    """Windows loescht schreibgeschuetzte Dateien nicht, und Git schuetzt seine Objekte."""
    for p in folder.rglob("*"):
        if p.is_file() and not p.is_symlink():
            p.chmod(0o600)
    shutil.rmtree(folder)


def add_git(origin: str | Path, work: Path) -> None:
    """Fuer die Checks: `git ls-files -mo` zeigt, was der Agent geaendert hat. Er selbst hatte bei `files/` kein Repo."""
    if not isinstance(origin, Path):
        return
    if (work / ".git").is_dir():
        _remove(work / ".git")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
        _git("clone", "-q", "--no-hardlinks", "--no-checkout", "-b", "main", str(prepare(origin)), str(Path(t) / "r"))
        shutil.copytree(Path(t) / "r" / ".git", work / ".git")
    _rules(work / ".git")
    _git("read-tree", "main", cwd=work)


def _with_index(origin: str | Path, work: Path, *commands) -> str:
    """Gegen den Zwischenspeicher, nicht gegen .git der Arbeitskopie: der Agent darf dort committen oder es loeschen."""
    repo = prepare(origin)
    with tempfile.TemporaryDirectory() as t:
        out = ""
        for c in commands:
            out = _git(f"--git-dir={repo}", f"--work-tree={work}", *c, cwd=work, GIT_INDEX_FILE=str(Path(t) / "index"))
    return out


def diff(origin: str | Path, work: Path) -> str:
    return _with_index(origin, work, ["read-tree", "main"], ["add", "-A"],
                       ["diff", "--cached", "--no-color", "--no-ext-diff", "main"])


def restore(origin: str | Path, work: Path, files: list[str]) -> None:
    if files:
        _with_index(origin, work, ["read-tree", "main"], ["checkout", "-f", "main", "--", *files])


def apply(patch: Path, work: Path) -> None:
    _git("apply", "--whitespace=nowarn", str(patch), cwd=work)
