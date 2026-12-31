"""What the ToolBox knows of IsaaLoop: `tb -c IsaaLoop <function>`, the local UI, flows and agents.

The work is done by the commands of cli.py in processes of their own, so a run goes on when the caller ends.
Only the talk for a new package needs the terminal."""
import functools
import subprocess
import sys
import time
from pathlib import Path
from typing import Literal

from toolboxv2 import Result, __init_cwd__, get_app
from toolboxv2.tb_core.lang import T

from . import Name, version

export = get_app("IsaaLoop.Export").tb


def _told(fn):
    """What a person did wrong is an answer, not a crash."""
    @functools.wraps(fn)
    def wrapper(*a, **kw):
        from .loop import LoopError
        try:
            return fn(*a, **kw)
        except (ValueError, LoopError) as e:
            return Result.default_user_error(str(e))
    return wrapper


def _path(text: str) -> Path:
    return Path(__init_cwd__) / Path(text).expanduser()


def _options(**given) -> list[str]:
    return [x for name, value in given.items() if value for x in (f"--{name}", str(value))]


def _here(*args):
    """A command that has the terminal."""
    code = subprocess.call([sys.executable, "-m", "toolboxv2.mods.IsaaLoop", *map(str, args)])
    return Result.ok(data="") if not code else Result.default_user_error(T("{0} endete mit Code {1}", args[0], code))


@export(mod_name=Name, version=version, test=False)
def new(package: str, source: str = "", model: str = "", fast: str = "", complex: str = ""):
    """Make a package in a talk, or go on with a draft. Needs a terminal; the app has the same talk."""
    if not sys.stdin.isatty():
        return Result.default_user_error(T("Das Gespräch braucht ein Terminal. Im Browser geht es in der App isaa loop."))
    return _here("new", _path(package), *(["--source", _path(source)] if source else []),
                 *_options(model=model, fast=fast, complex=complex))


@export(mod_name=Name, version=version, test=False)
@_told
def check(package: str, model: str = "", fast: str = "", complex: str = ""):
    """Check a package and this machine, start nothing."""
    from .web import _command
    return _command("check", _path(package), *_options(model=model, fast=fast, complex=complex))


@export(mod_name=Name, version=version, test=False)
@_told
def start(package: str, model: str = "", fast: str = "", complex: str = "",
          changes: Literal["", "with-changes", "only-committed"] = "", rounds: int = 0, minutes: float = 0):
    """Measure the start and begin a run in the background; returns the name of the run."""
    from .web import Start
    return _begun(Start(package, "start", _path(package), *([f"--{changes}"] if changes else []),
                        *_options(model=model, fast=fast, complex=complex, rounds=rounds, minutes=minutes)))


@export(mod_name=Name, version=version, test=False)
@_told
def resume(run: str = "", model: str = "", fast: str = "", complex: str = "", rounds: int = 0, minutes: float = 0):
    """Go on after the last finished round, with more rounds or other models if given."""
    from . import loop
    from .web import Start
    id_ = loop.get(run or None).id
    return _begun(Start(id_, "resume", id_, *_options(model=model, fast=fast, complex=complex, rounds=rounds,
                                                      minutes=minutes)))


def _begun(s) -> str:
    """Wait until the run has begun."""
    while not (view := s.view())["run"]:
        if view["failed"]:
            raise ValueError(view["text"])
        time.sleep(0.2)
    return view["run"]


@export(mod_name=Name, version=version, test=False)
@_told
def status(run: str = "") -> list:
    """All runs, or one: state, round, score."""
    from . import loop
    return [r.summary() for r in ([loop.get(run)] if run else loop.every())]


@export(mod_name=Name, version=version, test=False)
@_told
def pause(run: str = ""):
    """Hold a run after its current round. Without a name: the last one."""
    from .web import _command
    return _command("pause", *filter(None, [run]))


@export(mod_name=Name, version=version, test=False)
@_told
def stop(run: str = ""):
    """End a run for good, its best state stays. Without a name: the last one."""
    from .web import _command
    return _command("stop", *filter(None, [run]))


@export(mod_name=Name, version=version, test=False)
@_told
def apply(run: str = "", to: str = "", yes: bool = False):
    """Take over the best state: as a branch, or into the new folder `to`. A project without git also needs yes."""
    from .web import _command
    return _command("apply", *filter(None, [run]), *(["--to", _path(to)] if to else []), *(["--yes"] if yes else []))


@export(mod_name=Name, version=version, test=False)
def ui(port: int = 8792):
    """The web UI on a port of its own, until Ctrl+C. `tb local-ui` shows the same as an app."""
    return _here("ui", "--port", port)
