"""Inside of the eval container: what eval.py gets. This file starts eval.py itself.

    from loop_eval import NEW, BASE, HOLDOUT, REPEAT, run, result

NEW and BASE are copies of the project: the state to measure and the one the run started from. Code of the project
belongs into run(): it runs as another user, who can neither read holdout/ nor write the result. After each run() the
paths in source.forbid are as they were, and links that lead out of NEW are gone: what eval.py reads there is safe.
run(...).seconds is the time of the program alone. result() ends the eval. Only the standard library, any Python from 3.8 on."""
import json
import os
import runpy
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

# These lie in a folder that only root may enter
FROM = {n: Path(os.environ["LOOP_" + n.upper()]) for n in ("new", "base", "holdout", "eval", "out")}
HOLDOUT, REPEAT = FROM["holdout"], int(os.environ.get("LOOP_REPEAT", "1"))
WORK = Path(tempfile.mkdtemp(prefix="loop-"))
NEW, BASE = WORK / "new", WORK / "base"
USERS = {"new": 65534, "base": 65533}
FORBID = json.loads(os.environ.get("LOOP_FORBID", "[]"))
KNOWN = {}                                              # links of the project: path -> where they lead


def _copy():
    WORK.chmod(0o755)
    for name, uid in USERS.items():
        shutil.copytree(str(FROM[name]), str(WORK / name), symlinks=True)
        (WORK / ("home-" + name)).mkdir()
        if os.geteuid() == 0:
            for top in (WORK / name, WORK / ("home-" + name)):
                os.chown(str(top), uid, uid)
                for folder, dirs, files in os.walk(str(top)):
                    for x in dirs + files:
                        os.lchown(os.path.join(folder, x), uid, uid)
    KNOWN.update((p, os.readlink(p)) for p in _links())


def _links():
    for folder, dirs, files in os.walk(str(NEW)):
        for x in dirs + files:
            path = os.path.join(folder, x)
            if os.path.islink(path):
                yield path


def _own(path, uid):
    if os.geteuid() == 0:
        os.lchown(str(path), uid, uid)


def _restore():
    """Undo what a program did to files that eval.py relies on. It must never write through a link."""
    for path in list(_links()):
        inside = os.path.realpath(path).startswith(str(NEW) + os.sep)
        if not inside and KNOWN.get(path) != os.readlink(path):
            os.unlink(path)
    for name in FORBID:
        source, target, step = FROM["new"] / name, NEW / name, NEW
        for part in Path(name).parts[:-1]:
            step = step / part
            if step.is_symlink() or not step.is_dir():
                if os.path.lexists(str(step)):
                    step.unlink()
                step.mkdir()
                _own(step, USERS["new"])
        if target.is_dir() and not target.is_symlink():
            shutil.rmtree(str(target))
        elif os.path.lexists(str(target)):
            target.unlink()
        if source.is_dir() and not source.is_symlink():
            shutil.copytree(str(source), str(target), symlinks=True)
            for folder, dirs, files in os.walk(str(target)):
                for x in [folder] + [os.path.join(folder, y) for y in dirs + files]:
                    _own(x, USERS["new"])
        elif os.path.lexists(str(source)):
            shutil.copy2(str(source), str(target), follow_symlinks=False)
            _own(target, USERS["new"])


def _end(process, uid):
    """Nothing that was started may go on and disturb the next measurement."""
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    if os.getpid() == 1:                                # in the container, every process of this user is ours
        for p in Path("/proc").iterdir():
            try:
                if p.name.isdigit() and p.stat().st_uid == uid:
                    os.kill(int(p.name), signal.SIGKILL)
            except OSError:
                pass


def run(cmd, cwd=NEW, timeout=None, env=None, input=None):
    """Run a command (list) in NEW or BASE. -> CompletedProcess with text; no exception for an exit code."""
    who = "base" if BASE == Path(cwd) or BASE in Path(cwd).parents else "new"
    uid = USERS[who]
    drop = ["setpriv", "--reuid=%d" % uid, "--regid=%d" % uid, "--clear-groups", "--no-new-privs"]
    full = {"PATH": os.environ["PATH"], "LANG": "C.UTF-8", "HOME": str(WORK / ("home-" + who)), **(env or {})}
    began = time.perf_counter()
    p = subprocess.Popen(drop + [str(c) for c in cmd], cwd=str(cwd), env=full, start_new_session=True, text=True,
                         stdin=subprocess.PIPE if input is not None else subprocess.DEVNULL,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, errors="replace")
    try:
        out, err = p.communicate(input, timeout=timeout)
        seconds = time.perf_counter() - began
    finally:
        _end(p, uid)
        if who == "new":
            _restore()
    done = subprocess.CompletedProcess(cmd, p.returncode, out, err)
    done.seconds = seconds
    return done


def result(passed, score, metrics=None, notes=""):
    """The verdict. Ends the eval."""
    text = json.dumps({"pass": bool(passed), "score": float(score), "metrics": metrics or {}, "notes": str(notes)})
    (FROM["out"] / "result.json").write_text(text, encoding="utf-8")
    raise SystemExit(0)


if __name__ == "__main__":
    sys.modules["loop_eval"] = sys.modules["__main__"]
    try:
        _copy()
        runpy.run_path(str(FROM["eval"] / "eval.py"), run_name="__main__")
        sys.exit("eval.py ended without result(...)")
    finally:
        shutil.rmtree(str(WORK), ignore_errors=True)
