"""Where code runs: a container per role, or with local=true a folder without any protection (specs §3).

A place holds the states `old` and `new`. A box is one fresh copy of them, for one conversation or one check."""
import contextlib
import hashlib
import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import uuid
from pathlib import Path

from toolboxv2.mods.isaa.extras.review import facts
from toolboxv2.mods.isaa.extras.review.states import ReviewError, Temp
from toolboxv2.tb_core.lang import T

IMAGE = Path(__file__).parent / "image"
LABEL = "tb-review"
TOOLS = "/opt/tb/bin"                                           # see image/Dockerfile
OUTPUT = 400_000                                                # characters of a command that are read
TIMED_OUT = 124
GRACE = 25                                                      # seconds in which `tb --test` still says what was red so far
PRIVATE = re.compile(r"(KEY|TOKEN|SECRET|PASSWORD|CREDENTIALS?)$", re.I)


def ensure_image(say) -> str:
    """Built once, on top of the sandbox of isaa; new only when an ingredient changes (S12)."""
    from toolboxv2.mods.isaa.base.bench import paths
    from toolboxv2.mods.isaa.base.patch.sandbox_backend import AIO_IMAGE
    packages = (paths.PKG / "image/requirements.txt").read_text(encoding="utf-8") + "\n" \
        + (IMAGE / "requirements.txt").read_text(encoding="utf-8")
    recipe = (IMAGE / "Dockerfile").read_text(encoding="utf-8")
    tag = f"{LABEL}:{hashlib.sha256(f'{AIO_IMAGE}{recipe}{packages}'.encode()).hexdigest()[:12]}"
    if _docker("image", "inspect", tag).returncode == 0:
        return tag
    say(T("Das Image für die Sandbox wird gebaut, einmalig einige Minuten"))
    with tempfile.TemporaryDirectory() as t:
        (Path(t) / "requirements.txt").write_text(packages, encoding="utf-8")
        (Path(t) / "Dockerfile").write_text(recipe, encoding="utf-8", newline="\n")
        ca = next((v for k in ("SSL_CERT_FILE", "REQUESTS_CA_BUNDLE") if (v := os.getenv(k)) and Path(v).is_file()), None)
        (Path(t) / "ca.crt").write_bytes(Path(ca).read_bytes() if ca else b"")
        proxies = {k: v for k in ("HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY") if (v := os.getenv(k) or os.getenv(k.lower()))}
        args = [x for k, v in {"BASE": AIO_IMAGE, **proxies}.items() for x in ("--build-arg", f"{k}={v}")]
        if any(h in v for k, v in proxies.items() if k != "NO_PROXY" for h in ("127.0.0.1", "localhost")):
            args += ["--network", "host"]
        r = _docker("build", "--progress", "plain", "-t", tag, *args, t, timeout=3600)
    if r.returncode:
        raise ReviewError(T("Das Image lässt sich nicht bauen: {0}", _why(r.stderr)))
    return tag


def _why(stderr: str) -> str:
    """What the failed step has said. Behind it docker repeats the whole Dockerfile."""
    parts = stderr.split("\n------\n")
    return (parts[0] if len(parts) == 1 else parts[-2]).strip()[-1500:]


def _docker(*args, timeout=60) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(["docker", *args], capture_output=True, text=True, errors="replace", timeout=timeout,
                              stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise ReviewError(f"docker {args[0]}: {e}") from None


def _cores() -> int:
    """Those that docker has; on Windows and macOS fewer than the computer."""
    r = _docker("info", "--format", "{{.NCPU}}")
    return int(r.stdout) if r.stdout.strip().isdigit() else 2


def _pack(target: Path, **states: Path) -> Path:
    with tarfile.open(target, "w") as tar:
        for name, folder in states.items():
            tar.add(folder, arcname=name)
    return target


class DockerPlace:
    """One container for one role. What lies in it, no other role sees (S41)."""
    tools = ("sandbox_shell", "sandbox_edit", "sandbox_view")

    def __init__(self, temp: Temp, role: str, image: str, old: Path, new: Path):
        from toolboxv2.mods.isaa.base.patch.sandbox_backend import (
            SandboxOptions,
            SandboxRegistry,
        )
        self.temp, self.lock, self.archive = temp, threading.Lock(), None
        self.states, self.name = {"old": old, "new": new}, f"review_{temp.id}_{role}"
        self.options = {"import_dirs": [], "export_dirs": [], "memory": "4g", "cpus": 2, "alone": True, "image": image}
        if role == "program":                                   # the tests: nearly the whole computer
            cpus = min(8, max(2, _cores() - 1))
            self.options.update(cpus=cpus, memory=f"{max(4, cpus)}g")
        self.registry = SandboxRegistry(self.name, SandboxOptions(**self.options), str(temp.folder / f"global_{role}"))
        temp.note_box(self.name)
        temp.places.append(self)

    def stop(self) -> None:
        with self.lock:                                         # a container that is just starting is waited for
            self.registry.shutdown()

    def box(self, name: str) -> "DockerBox":
        with self.lock:                                         # the first one starts the container and brings the states
            if self.temp.closed:
                raise ReviewError(T("Der Lauf ist zu Ende"))
            session = f"{name}_{uuid.uuid4().hex[:6]}"
            backend = self.registry.backend_for_session(session)
            if isinstance(backend, dict):
                raise ReviewError(T("Die Sandbox startet nicht: {0}", backend.get("stderr")))
            backend.jobs = f"{backend.workdir}.jobs"
            if self.archive is None:
                archive = _pack(self.temp.folder / f"{self.name}.tar", **self.states)
                _good(backend.exec("mkdir -p /work/.states"))
                _good(backend.upload(str(archive), "/work/.states/in.tar"))
                archive.unlink()
                self.archive = "/work/.states/in.tar"
        _good(backend.exec(f"rmdir out; mkdir -p '{backend.jobs}' '{backend.workdir}.home' && tar -xf '{self.archive}'", timeout=300))
        return DockerBox(backend, self.options["cpus"])


def _good(r: dict) -> dict:
    if not r["success"] or r["returncode"]:
        raise ReviewError(T("Die Sandbox antwortet nicht: {0}", r.get("stderr") or r.get("stdout")))
    return r


class DockerBox:
    def __init__(self, backend, cpus: int):
        self.backend, self.root, self.cpus = backend, backend.workdir, cpus

    def prelude(self) -> str:
        return (f"export PATH={TOOLS}:$PATH PYTHONDONTWRITEBYTECODE=1 TB_HOME={self.root}.home HOME={self.root}.home "
                f"LANG=C.UTF-8 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTEST_XDIST_AUTO_NUM_WORKERS={self.cpus}\n")

    def run(self, command: str, state: str = "new", timeout: float = 60) -> tuple[int, str]:
        """(exit code, output). The command starts in the top folder of the state."""
        job = f"{self.backend.jobs}/{uuid.uuid4().hex[:8]}"
        script = (f"{self.prelude()}cd '{self.root}/{state}' || exit 125\nexport PYTHONPATH='{self.root}/{state}'\n"
                  f"timeout -k {GRACE} {timeout:.0f} bash -c {shlex.quote(command)}\n")
        _good(self.backend.write(f"{job}.cmd.sh", script))
        self.backend._exec_raw(f"{{ nohup bash -c 'bash \"{job}.cmd.sh\" > \"{job}.log\" 2>&1 < /dev/null; echo $? > \"{job}.tmp\"; "
                               f"mv \"{job}.tmp\" \"{job}.exit\"' > /dev/null 2>&1 < /dev/null & }}", timeout=20)
        end, pause = time.monotonic() + timeout + GRACE + 10, 0.1
        while True:
            code = self.backend._exec_raw(f"cat '{job}.exit' 2>/dev/null", timeout=20).strip()
            if code or time.monotonic() > end:
                break
            time.sleep(pause)
            pause = min(pause * 1.5, 2)
        out = self.backend._exec_raw(f"tail -c {OUTPUT} '{job}.log'", timeout=60)
        return int(code) if code.isdigit() else TIMED_OUT, out

    def read(self, state: str, name: str) -> str | None:
        r = self.backend.read(f"{self.root}/{state}/{name}")
        return r["content"] if r["success"] else None

    def write(self, state: str, name: str, content: str) -> None:
        _good(self.backend.write(f"{self.root}/{state}/{name}", content))

    def fetch(self, state: str, target: Path) -> None:
        """The state as it is now, as a folder on the host."""
        archive = target.with_suffix(".tar")
        _good(self.backend.exec(f"tar -cf '{self.backend.jobs}/out.tar' --exclude=__pycache__ --exclude=.pytest_cache -C '{state}' .",
                                timeout=300))
        _good(self.backend.download(f"{self.backend.jobs}/out.tar", str(archive)))
        target.mkdir()
        with tarfile.open(archive) as tar:                      # an agent has filled it: nothing may lead outside
            root = str(target.resolve())
            for m in tar.getmembers():
                place = os.path.realpath(os.path.join(root, m.name))
                if (m.isfile() or m.isdir()) and (place == root or place.startswith(root + os.sep)):
                    m.mode |= 0o600
                    tar.extract(m, root, **({"filter": "data"} if hasattr(tarfile, "data_filter") else {}))
        archive.unlink()

    def close(self) -> None:
        self.backend._exec_raw(f"rm -rf '{self.root}' '{self.root}.jobs' '{self.root}.home'", timeout=60)


class LocalPlace:
    """No protection: commands have the rights of the user. Only with local=true (S14)."""
    tools = ()

    def __init__(self, temp: Temp, role: str, image: str, old: Path, new: Path):
        self.temp, self.states, self.name = temp, {"old": old, "new": new}, f"review_{temp.id}_{role}"
        self.options = {"import_dirs": [], "export_dirs": []}
        self.running: set[subprocess.Popen] = set()
        temp.places.append(self)

    def stop(self) -> None:
        for p in list(self.running):
            _kill(p)

    def box(self, name: str) -> "LocalBox":
        if self.temp.closed:
            raise ReviewError(T("Der Lauf ist zu Ende"))
        root = self.temp.folder / f"{self.name}_{name}_{uuid.uuid4().hex[:6]}"
        for state, folder in self.states.items():
            shutil.copytree(folder, root / state, symlinks=True)
        return LocalBox(root, self.running)


class LocalBox:
    def __init__(self, root: Path, running: set):
        self.root, self.home, self.running = root, root.with_name(root.name + "_home"), running
        self.home.mkdir()

    def run(self, command: str, state: str = "new", timeout: float = 60) -> tuple[int, str]:
        folder = self.root / state if state else self.root
        env = {k: v for k, v in os.environ.items() if not PRIVATE.search(k) and not k.startswith(("TB_", "PYTEST_"))}
        env |= {"TB_HOME": str(self.home), "PYTHONPATH": str(folder if state else self.root / "new"), "PYTHONDONTWRITEBYTECODE": "1",
                "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ.get('PATH', '')}", "PYTHONIOENCODING": "utf-8"}
        own = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
        with tempfile.TemporaryFile(dir=self.home) as log:
            shell = command if os.name == "nt" else ["bash", "-c", command]
            p = subprocess.Popen(shell, shell=os.name == "nt", cwd=folder, env=env, stdin=subprocess.DEVNULL,  # nosec B602
                                 stdout=log, stderr=subprocess.STDOUT, **own)
            self.running.add(p)
            try:
                code = p.wait(timeout)
            except subprocess.TimeoutExpired:
                code = TIMED_OUT
                _ask_to_stop(p)
            finally:
                _kill(p)
                self.running.discard(p)
            size = log.seek(0, os.SEEK_END)
            log.seek(max(0, size - OUTPUT))
            return code, log.read().decode("utf-8", "replace")

    def read(self, state: str, name: str) -> str | None:
        path = self.root / state / name
        return path.read_bytes().decode("utf-8", "replace") if path.is_file() else None

    def write(self, state: str, name: str, content: str) -> None:
        (self.root / state / name).write_bytes(content.encode("utf-8"))

    def fetch(self, state: str, target: Path) -> None:
        shutil.copytree(self.root / state, target, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))

    def close(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)
        shutil.rmtree(self.home, ignore_errors=True)


class ReadPlace:
    """Nothing runs here: without Docker and without local=true (S13)."""
    tools = ()

    def __init__(self, temp: Temp, role: str, image: str, old: Path, new: Path):
        self.temp, self.states = temp, {"old": old, "new": new}
        self.options = {"import_dirs": [], "export_dirs": []}

    def box(self, name: str) -> "ReadBox":
        return ReadBox(self.states)


class ReadBox:
    def __init__(self, states: dict):
        self.states = states

    def _path(self, name: str) -> Path | None:
        state, _, rest = name.strip().partition("/")
        root = self.states.get(state)
        path = (root / rest).resolve() if root else None
        return path if path and path.is_relative_to(root.resolve()) else None

    def show(self, name: str, start: int) -> str:
        path = self._path(name)
        if path is None or not path.exists():
            return f"Error: {name} is not there. Paths begin with old/ or new/"
        if path.is_dir():
            return "\n".join(sorted(p.name + "/" * p.is_dir() for p in path.iterdir())[:500])
        lines = path.read_bytes().decode("utf-8", "replace").splitlines()
        return "\n".join(f"{n}: {x}" for n, x in enumerate(lines[max(0, start - 1):max(0, start - 1) + 400], max(1, start)))

    def find(self, words: str, name: str) -> str:
        path, out = self._path(name), []
        if path is None or not path.exists() or not words:
            return f"Error: {name} is not there. Paths begin with old/ or new/"
        root = self.states[name.partition("/")[0]]
        for p in [path] if path.is_file() else sorted(path / x for x in facts.tree(path)):
            data = p.read_bytes()
            if words.encode() in data and b"\0" not in data[:8000]:
                place = f"{name.partition('/')[0]}/{p.relative_to(root.resolve()).as_posix()}"
                out += [f"{place}:{n}: {x.strip()[:300]}" for n, x in enumerate(data.decode("utf-8", "replace").splitlines(), 1) if words in x]
            if len(out) > 200:
                break
        return "\n".join(out[:200]) or "not found"

    def close(self) -> None:
        pass


def _ask_to_stop(p: subprocess.Popen) -> None:
    if os.name != "nt":                                         # Windows has no way to ask
        p.terminate()
        with contextlib.suppress(subprocess.TimeoutExpired):
            p.wait(GRACE)


def _kill(p: subprocess.Popen) -> None:
    """With everything that it has started."""
    if os.name == "nt":
        if p.poll() is None:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
    else:
        import signal
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            p.poll()                                            # already gone
    p.wait()
