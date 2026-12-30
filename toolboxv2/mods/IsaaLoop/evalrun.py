"""The eval: one fresh container without network per measurement (specs §5)."""
import hashlib
import json
import math
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from toolboxv2.tb_core.lang import T

from .package import Package
from .source import Workspace, _remove

IN = "/loop/private"                                    # a tmpfs that only root may enter


class DockerError(RuntimeError):
    """Docker itself does not work. Says nothing about the state that was to be measured."""


@dataclass
class Verdict:
    passed: bool
    score: float | None
    metrics: dict = field(default_factory=dict)
    notes: str = ""
    crashed: bool = False                               # the eval gave no result


def docker(*args, timeout=60, input=None) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(["docker", *map(str, args)], capture_output=True, text=True, errors="replace",
                              timeout=timeout, input=input)
    except FileNotFoundError:
        raise DockerError(T("docker ist nicht installiert")) from None
    except subprocess.TimeoutExpired:
        raise DockerError(T("docker {0} antwortet seit {1} s nicht", args[0], timeout)) from None


def alive() -> None:
    r = docker("info")
    if r.returncode:
        raise DockerError(T("docker läuft nicht: {0}", r.stderr.strip()[-500:]))


def sandbox_image() -> None:
    """The image the agents work in; pulled when it is missing."""
    from toolboxv2.mods.isaa.base.patch.sandbox_backend import AIO_IMAGE
    if docker("image", "inspect", AIO_IMAGE).returncode:
        r = docker("pull", AIO_IMAGE, timeout=3600)
        if r.returncode:
            raise DockerError(T("Image {0} lässt sich nicht bereitstellen: {1}", AIO_IMAGE, r.stderr.strip()[-1500:]))


def processors() -> int | None:
    """How many docker can give; None = it does not say."""
    out = docker("info", "--format", "{{.NCPU}}").stdout.strip()
    return int(out) if out.isdigit() else None


def image(package: Package) -> str:
    """The image of the eval with its setup steps in it, built or pulled when it is missing."""
    name = package.image
    if package.setup:
        text = "\n".join([f"FROM {package.image}", "USER 0", *(f"RUN {json.dumps(['/bin/sh', '-c', s])}" if "\n" in s
                                                               else f"RUN {s}" for s in package.setup)])
        name = f"tb-loop-eval:{hashlib.sha256(text.encode()).hexdigest()[:16]}"
    if docker("image", "inspect", name).returncode == 0:
        return name
    r = docker("build", "-t", name, "-", input=text, timeout=3600) if package.setup else docker("pull", name, timeout=3600)
    if r.returncode:
        raise DockerError(T("Image {0} lässt sich nicht bereitstellen: {1}", package.image, r.stderr.strip()[-1500:]))
    return name


class Eval:
    def __init__(self, folder: Path, package: Package, space: Workspace, run_id: str, base: str):
        self.folder, self.package, self.space, self.base = Path(folder) / "eval", package, space, base
        self.container = f"tb-loop-{run_id}-eval"
        self.failed = 0                                 # states in a row that did not pass

    def measure(self, commit: str) -> Verdict:
        """Blocks until the container is gone."""
        p, code = self.package, self.folder / "code"
        self.remove()
        out = self.folder / "out"
        for d in (out, code):
            _remove(d)
            d.mkdir(parents=True)
        shutil.copy(Path(__file__).with_name("loop_eval.py"), code)
        shutil.copy(p.folder / "eval.py", code)
        new, base = self.space.export(commit, self.folder / "new"), self.folder / "base"
        if not base.exists():
            self.space.export(self.base, base)
        holdout = p.folder / "holdout"
        if not holdout.is_dir():
            holdout = self.folder / "no-holdout"
            holdout.mkdir(exist_ok=True)
        args = ["run", "--rm", "--name", self.container, "--label", "tb.loop=1", "--network", "none", "--user", "0",
                "--pids-limit=4096", *(f"--{k}={v}" for k, v in p.limits.model_dump(exclude_none=True).items()),
                "--tmpfs", f"{IN}:mode=0700"]
        for host, name, ro in ((new, "new", ":ro"), (base, "base", ":ro"), (code, "eval", ":ro"),
                               (holdout, "holdout", ":ro"), (out, "out", "")):
            args += ["-v", f"{host}:{IN}/{name}{ro}", "-e", f"LOOP_{name.upper()}={IN}/{name}"]
        args += ["-e", f"LOOP_REPEAT={p.score.repeat}", "-e", f"LOOP_FORBID={json.dumps(p.source.forbid)}", "--entrypoint=",
                 image(p), "python3", f"{IN}/eval/loop_eval.py"]
        log = self.folder / "log.txt"
        limit = p.time.eval_min * 60
        with log.open("wb") as f:
            process = subprocess.Popen(["docker", *args], stdin=subprocess.DEVNULL, stdout=f, stderr=f)
            try:
                code_, late = process.wait(limit), False
            except subprocess.TimeoutExpired:
                code_, late = None, True
            finally:
                if process.poll() is None:
                    self.remove()
                    process.kill()
                    process.wait()
        with log.open("rb") as f:
            f.seek(max(0, log.stat().st_size - 3000))
            tail = f.read().decode(errors="replace").strip()
        if late:
            return Verdict(False, None, notes=T("Zeitlimit von {0} min erreicht. {1}", f"{p.time.eval_min:g}", tail),
                           crashed=True)
        verdict = self._read(out / "result.json") if code_ == 0 else None
        if verdict:
            return verdict
        if code_ == 125:                                # docker could not start the container
            raise DockerError(tail)
        alive()
        return Verdict(False, None, notes=T("Eval ohne Ergebnis (Exit {0}): {1}", code_, tail), crashed=True)

    @staticmethod
    def _read(file: Path) -> Verdict | None:
        try:
            r = json.loads(file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not math.isfinite(r["score"]):
            return Verdict(False, None, r["metrics"], T("Der Score ist keine Zahl. {0}", r["notes"]))
        return Verdict(r["pass"], r["score"], r["metrics"], r["notes"][:4000])

    def remove(self) -> None:
        docker("rm", "-f", self.container)
