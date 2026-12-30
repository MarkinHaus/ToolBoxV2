"""The loop package: agenttask.md, eval.py, env.yaml, optional holdout/ and start/ (specs §3)."""
import math
import os
import shlex
import shutil
import subprocess
from pathlib import Path
from typing import Annotated, Literal, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from toolboxv2.tb_core.lang import T

DRAFT = "draft.json"                                    # lies in a package that is not approved yet
Positive = Annotated[float, Field(gt=0, allow_inf_nan=False)]
Count = Annotated[int, Field(gt=0)]


class PackageError(ValueError):
    """Everything that is wrong with a package, one problem per line."""


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Source(Strict):
    path: Optional[str] = None                  # None: the folder start/ of the package
    edit: Annotated[list[Annotated[str, Field(min_length=1)]], Field(min_length=1)]
    forbid: list[str] = []


class Limits(Strict):
    cpus: Optional[Positive] = None
    memory: Optional[Annotated[str, Field(pattern=r"^\d+[bkmgBKMG]?$")]] = None


class Time(Strict):
    round_min: Positive
    eval_min: Positive


class Mode(Strict):
    agents: Count = 1
    share: Literal["half", "all", "none"] = "half"
    team: Literal["off", "shared", "isolated"] = "off"

    @field_validator("team", mode="before")
    @classmethod
    def _off(cls, v):
        return "off" if v is False else v       # YAML reads a bare `off` as False


class Score(Strict):
    direction: Literal["max", "min"]
    min_delta: Annotated[float, Field(ge=0, allow_inf_nan=False)] = 0
    repeat: Count = 1


class Stop(Strict):
    rounds: Optional[Count] = None
    plateau: Optional[Count] = None             # rounds in a row without an improvement
    score: Optional[Annotated[float, Field(allow_inf_nan=False)]] = None
    tokens: Optional[Count] = None
    hours: Optional[Positive] = None


class Package(Strict):
    name: Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,39}$")]
    source: Source
    image: Annotated[str, Field(min_length=1, pattern=r"^[^\s-]\S*$")]
    setup: list[str] = []
    limits: Limits = Limits()
    network: bool = True
    time: Time
    mode: Mode = Mode()
    score: Score
    stop: Stop
    seed: int = 1

    _folder: Path = None

    @property
    def folder(self) -> Path:
        return self._folder

    @property
    def root(self) -> Path:
        """The project on this machine; it is only read until `apply`."""
        path = self.source.path
        return (self.folder / "start" if path is None else self.folder / Path(path).expanduser()).resolve()

    def better(self, score: float, than: float) -> bool:
        gain = score - than if self.score.direction == "max" else than - score
        # 0.3 - 0.2 is a little less than 0.1
        return gain > 0 and (gain >= self.score.min_delta or math.isclose(gain, self.score.min_delta, rel_tol=1e-9))


def git_env() -> dict:
    """The environment for git. An alias or a hook of git hands down which repository it was called in, that is not ours."""
    return {k: v for k, v in os.environ.items() if k not in (
        "GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR", "GIT_PREFIX", "GIT_OBJECT_DIRECTORY", "GIT_NAMESPACE",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES", "GIT_IMPLICIT_WORK_TREE", "GIT_SHALLOW_FILE", "GIT_GRAFT_FILE")}


def command(action: str, folder: Path, model: str = "") -> str:
    """A command that works when it is pasted."""
    return f"python -m toolboxv2.mods.IsaaLoop {action} {shlex.quote(str(folder))}" + (f" --model {model}" if model else "")


def git_root(folder: Path) -> Optional[Path]:
    if not shutil.which("git"):
        raise PackageError(T("git ist nicht installiert"))
    r = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=folder, env=git_env(), capture_output=True, text=True)
    if r.returncode == 0:
        return Path(r.stdout.strip()).resolve()
    # Without git nothing is ignored, so a repository that git refuses must never pass for a plain folder
    for place in (Path(folder).resolve(), *Path(folder).resolve().parents):
        if (place / ".git").is_file() or (place / ".git/HEAD").exists():
            raise PackageError(T("Git kann {0} nicht lesen: {1}", place, r.stderr.strip()))
    return None


def _paths(package: Package) -> list[str]:
    root, out = package.root, []
    if not root.is_dir() and package.source.path is None and package.source.edit == ["."]:
        return []                                       # from nothing
    if not root.is_dir():
        return [T("source.path: Ordner {0} gibt es nicht", root)]
    if package.source.path is not None and (top := git_root(root)) and top != root:
        inner = root.relative_to(top)
        edit = ", ".join((inner / e).as_posix() for e in package.source.edit)
        out.append(T("source.path liegt in einem Git-Repo. Nimm dessen Wurzel: path: {0}, edit: [{1}]", top, edit))
    for field, names in (("edit", package.source.edit), ("forbid", package.source.forbid)):
        for name in names:
            path = Path(name)
            if path.is_absolute() or ".." in path.parts or ".git" in path.parts:
                out.append(T("source.{0}: {1} muss ein Pfad innerhalb der Quelle sein", field, name))
            elif not (root / path).exists() and field == "edit":
                out.append(T("source.{0}: {1} gibt es in {2} nicht", field, name, root))
            elif not (root / path).resolve().is_relative_to(root):
                out.append(T("source.{0}: {1} ist ein Link nach außerhalb", field, name))
            elif (root / path).resolve() != root / path and (field == "edit" or (root / path).parent.resolve() != (root / path).parent):
                out.append(T("source.{0}: {1} führt über einen Link. Nenne den echten Pfad", field, name))
    hidden = package.folder / "holdout"
    if package.source.path is not None and hidden.is_dir() and hidden.is_relative_to(root) and _visible(root, hidden):
        out.append(T("holdout/ liegt im Projekt, die Agents könnten es lesen. Leg das Paket außerhalb von {0} ab", root))
    return out


def _visible(root: Path, folder: Path) -> bool:
    """Would it be part of the state that the agents get?"""
    if git_root(root) is None:
        return True
    return bool(subprocess.run(["git", "ls-files", "-co", "--exclude-standard", "--", folder.relative_to(root)], cwd=root, env=git_env(),
                               capture_output=True).stdout)


def load(folder, draft: bool = False, project: bool = True) -> Package:
    """Read and check a package. PackageError names every problem at once. project: it has to be there too"""
    folder = Path(folder).expanduser().resolve()
    if not folder.is_dir():
        raise PackageError(T("Paket-Ordner {0} gibt es nicht", folder))
    if (folder / DRAFT).exists() and not draft:
        raise PackageError(T("{0} ist ein Entwurf ohne Freigabe. Weiter mit: {1}", folder, command("new", folder)))
    problems = [T("{0} fehlt", n) for n in ("agenttask.md", "eval.py", "env.yaml") if not (folder / n).is_file()]
    package = None
    if (folder / "env.yaml").is_file():
        try:
            package = Package.model_validate(yaml.safe_load((folder / "env.yaml").read_text(encoding="utf-8")) or {})
        except (yaml.YAMLError, UnicodeDecodeError) as e:
            problems.append(f"env.yaml: {e}")
        except ValidationError as e:
            problems += [f"env.yaml: {'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors()]
    if package:
        package._folder = folder
        if project:
            problems += _paths(package)
        if not package.stop.model_dump(exclude_none=True):
            problems.append(T("stop: mindestens ein Ende angeben (rounds, plateau, score, tokens oder hours)"))
        if not package.network:
            problems.append(T("network: false gibt es für den Agent noch nicht; das Eval läuft immer ohne Netz"))
    if problems:
        raise PackageError("\n".join(problems))
    return package
