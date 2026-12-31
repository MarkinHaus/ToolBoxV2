"""
Wo der Agent arbeitet und der Grader prueft (Specs v2 §3).

    docker   Container ohne Netz, nur die Arbeitskopie eingehaengt, mit Grenzen
    local    Ordner unter ~/toolbox-projekte. KEIN Schutz: der Agent hat die Rechte des Nutzers

`key` = ein Auftrag, `task_key(key, i)` = eine Aufgabe darin. `sweep(key)` raeumt alles weg, was er hinterlassen hat, auch
wenn sein Prozess getoetet wurde: mit dem Schluessel des Auftrags auch alle Aufgaben, mit dem einer Aufgabe nur sie.
"""
from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

from toolboxv2.mods.isaa.base.bench import paths
from toolboxv2.tb_core.lang import N_, T

KINDS = ("docker", "local")
LABELS = {"docker": N_("isoliert"), "local": N_("nicht isoliert")}
LABEL = "isaa-bench"            # Image und Container. Was der Agent sieht (Pfade, Umgebung), nennt den Bench nicht (G39)
MARK = "TB_BOX_ID"         # steht in der Umgebung aller Prozesse einer lokalen Sandbox
LIMITS = ("--memory", "4g", "--memory-swap", "4g", "--cpus", "2", "--pids-limit", "512")
DIST = Path("toolboxv2") / "tb_web" / "tbjs" / "dist"
# beendet alles, was in einer Shell-Session des Containers gestartet wurde
STOP = ("import os,sys,glob\nfor p in glob.glob('/proc/[0-9]*/environ'):\n try:\n  n=int(p.split('/')[2])\n"
        "  if n!=os.getpid() and sys.argv[1].encode() in open(p,'rb').read(): os.kill(n,9)\n except OSError: pass\n")


def _docker(*args, timeout=60, check=True) -> str:
    r = subprocess.run(["docker", *args], capture_output=True, timeout=timeout, stdin=subprocess.DEVNULL)
    if r.returncode and check:
        raise ValueError(f"docker {args[0]}: {r.stderr.decode('utf-8', 'replace').strip()[-1500:]}")
    return r.stdout.decode("utf-8", "replace")


def docker_problem() -> str:
    """Warum Docker nicht geht. Leer = geht."""
    if not shutil.which("docker"):
        return T("Docker ist nicht installiert")
    try:
        _docker("version", "--format", "{{.Server.Version}}", timeout=10)
    except (ValueError, subprocess.TimeoutExpired) as e:
        return T("Docker antwortet nicht: {0}", str(e).splitlines()[-1])
    return ""


def tbjs_dist() -> Path:
    import toolboxv2
    return Path(toolboxv2.__file__).resolve().parent / "tb_web" / "tbjs" / "dist"


def check(kind: str, tasks=()) -> None:
    """Vor dem Lauf. Nie ein stiller Wechsel der Sandbox."""
    if kind not in KINDS:
        raise ValueError(T("Sandbox {0} gibt es nicht: docker oder local", kind))
    if kind == "docker" and (why := docker_problem()):
        raise ValueError(T("{0}. Ohne Docker geht nur --sandbox local: ohne Schutz, der Agent hat dann deine Rechte.", why))
    if kind == "local" and any(t.web for t in tasks) and not (tbjs_dist() / "tbjs.css").exists():
        raise ValueError(T("tbjs ist nicht gebaut, Aufgaben mit einer Seite brauchen es. In {0} ausführen: "
                           "npm ci && npm run build", tbjs_dist().parent))
    if any(not t.start and next(t.origin.rglob("*.pdf"), None) for t in tasks) and not any(map(importlib.util.find_spec, ("pypdf", "PyPDF2"))):
        raise ValueError(T("Aufgaben mit PDFs brauchen pypdf: pip install pypdf"))


# -- Image ---------------------------------------------------------------------

def _image_files() -> dict[str, Path]:
    tbjs = tbjs_dist().parent
    files = {p.name: p for p in sorted((paths.PKG / "image").iterdir()) if p.is_file()}
    for p in sorted([*tbjs.glob("*.js*"), *(tbjs / "src").rglob("*")]):
        if p.is_file():
            files[f"tbjs/{p.relative_to(tbjs).as_posix()}"] = p
    return files


def image_tag() -> str:
    h = hashlib.sha256()
    for name, p in _image_files().items():
        h.update(name.encode() + b"\0" + p.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return f"{LABEL}:{h.hexdigest()[:12]}"


def ensure_image(say=print) -> str:
    """Einmal bauen, dann wiederverwenden. Aendert sich eine Zutat, entsteht ein neues."""
    tag = image_tag()
    if _docker("image", "ls", "-q", tag).strip():
        return tag
    say(T("Das Image für die Sandbox wird gebaut, einmalig einige Minuten"))
    with tempfile.TemporaryDirectory() as t:
        for name, p in _image_files().items():
            (Path(t) / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, Path(t) / name)
        ca = next((v for k in ("SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "NODE_EXTRA_CA_CERTS")
                   if (v := os.getenv(k)) and Path(v).is_file()), None)      # Firmen-Proxy
        (Path(t) / "ca.crt").write_bytes(Path(ca).read_bytes() if ca else b"")
        proxies = {k: v for k in ("HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY") if (v := os.getenv(k) or os.getenv(k.lower()))}
        args = [x for k, v in proxies.items() for x in ("--build-arg", f"{k}={v}")]
        if any(h in v for k, v in proxies.items() if k != "NO_PROXY" for h in ("127.0.0.1", "localhost")):
            args += ["--network", "host"]
        _docker("build", "-q", "-t", tag, *args, t, timeout=3600)
    for old in _docker("image", "ls", "--format", "{{.Repository}}:{{.Tag}}", LABEL).split():
        if old != tag:
            _docker("image", "rm", old, check=False)            # noch benutzt: bleibt bis zum naechsten Mal
    return tag


# -- Sandbox -------------------------------------------------------------------

def task_key(key: str, i: int) -> str:
    return f"{key}.{i}"


def _name(key: str) -> str:
    """Anfang des Ordnernamens. Nennt weder Auftrag noch Zeit, denn der Agent sieht den Pfad (G71)."""
    job, _, i = key.rpartition(".")
    job, i = (job, f"{i}-") if job and i.isdigit() else (key, "")
    return f"{hashlib.sha256(job.encode()).hexdigest()[:10]}-{i}"


def _root() -> Path:
    """Nicht im Temp-Ordner: daran erkannten Agenten einen Test."""
    try:
        (d := Path.home() / "toolbox-projekte").mkdir(exist_ok=True)
        return d
    except (OSError, RuntimeError):
        return Path(tempfile.gettempdir())


def new_work_dir(key: str) -> Path:
    """Elternordner fuer eine Arbeitskopie. Der Name gehoert zum Auftrag, damit sweep() ihn findet."""
    try:
        return Path(tempfile.mkdtemp(prefix=_name(key), dir=_root()))
    except FileNotFoundError:       # ein anderer Auftrag hat den leeren Ordner gerade weggeraeumt
        return Path(tempfile.mkdtemp(prefix=_name(key), dir=_root()))


def project_name(task) -> str:
    """So heisst der Ordner, in dem der Agent arbeitet."""
    return "ToolBoxV2" if task.start else "Ablage"


def left_over(key: str) -> list[Path]:
    return list(_root().glob(f"{_name(key)}*"))


class LocalBox:
    kind = "local"
    shell = ""                      # die Shell dieses Rechners

    def __init__(self, key: str, work: Path, lifetime: float, grader: Path | None = None):
        self.key, self.work, self.grader = key, Path(work).resolve(), grader
        self.id = f"{key}:{uuid.uuid4().hex}"
        self.dir = new_work_dir(key)
        (self.dir / "home").mkdir()
        self.shell_cwd = str(self.work)
        dist = tbjs_dist()
        if dist.is_dir() and (self.work / DIST.parent).is_dir():
            shutil.copytree(dist, self.work / DIST, dirs_exist_ok=True)

    def env(self) -> dict:
        return {**os.environ, MARK: self.id, "TB_HOME": str(self.dir / "home"), "PYTHONPATH": str(self.work),
                "PYTHONIOENCODING": "utf-8", "NO_COLOR": "1",
                "PATH": os.pathsep.join([str(Path(sys.executable).parent), os.environ.get("PATH", "")])}

    def launch(self) -> dict:
        """Fuer SHELL_CONTEXT der isaa-Shell."""
        return {"cwd": str(self.work), "env": self.env(), "script_dir": str(self.dir)}

    def run(self, args: list[str], timeout: float) -> subprocess.CompletedProcess:
        with open(self.dir / "out", "w+b") as f:
            p = subprocess.Popen([sys.executable, *(a.replace("{grader}", str(self.grader)) for a in args)], cwd=self.work,
                                 env=self.env(), stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
            try:
                code = p.wait(timeout)
            except subprocess.TimeoutExpired:
                _kill_marked(self.id)
                p.wait()
                raise
            f.seek(0)
            return subprocess.CompletedProcess(args, code, f.read().decode("utf-8", "replace"))

    def close(self) -> None:
        _kill_marked(self.id)
        shutil.rmtree(self.dir, ignore_errors=True)


class DockerBox:
    kind = "docker"
    shell = "bash (Linux)"
    shell_cwd = "/project"

    def __init__(self, key: str, work: Path, lifetime: float, grader: Path | None = None):
        self.key, self.work = key, Path(work).resolve()
        self.dir = new_work_dir(key)
        self.dir.chmod(0o755)
        self.name = f"{LABEL}-{uuid.uuid4().hex[:12]}"
        env = {"HOME": "/tmp/home", "TB_HOME": "/tmp/tb_home", "PYTHONPATH": "/project", "PYTHONIOENCODING": "utf-8",
               "NO_COLOR": "1", "GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": "safe.directory", "GIT_CONFIG_VALUE_0": "*"}
        user = ["--user", f"{os.getuid()}:{os.getgid()}"] if hasattr(os, "getuid") else []
        mounts = [f"{self.work}:/project", f"{self.dir}:/tb/sh:ro", *([f"{grader}:/tb/grader:ro"] if grader else [])]
        try:
            _docker("run", "-d", "--init", "--rm", "--name", self.name, "--label", f"{LABEL}={key}", "--network", "none",
                    *LIMITS, "--cap-drop", "ALL", "--security-opt", "no-new-privileges", *user,
                    *(x for m in mounts for x in ("-v", m)), "-w", "/project",
                    *(x for k, v in env.items() for x in ("-e", f"{k}={v}")), image_tag(),
                    "sleep", str(int(lifetime) + 600))       # stirbt auch dann, wenn niemand mehr aufraeumt
            _docker("exec", self.name, "sh", "-c", "mkdir -p /tmp/home /tmp/tb_home && if [ -d toolboxv2/tb_web/tbjs ]; "
                                                   f"then cp -r /opt/tbjs/dist {DIST.parent.as_posix()}/; fi")
        except BaseException:
            self.close()
            raise

    def launch(self) -> dict:
        return {"args": ["docker", "exec", "-i", "-e", "__TB_SESSION_ID__={id}", self.name, "/bin/bash"],
                "stop": ["docker", "exec", self.name, "python", "-c", STOP, "{id}"],
                "script_dir": str(self.dir), "script_path": "/tb/sh"}

    def run(self, args: list[str], timeout: float) -> subprocess.CompletedProcess:
        cmd = ["docker", "exec", self.name, "python", *(a.replace("{grader}", "/tb/grader") for a in args)]
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, timeout=timeout)
        return subprocess.CompletedProcess(cmd, r.returncode, r.stdout.decode("utf-8", "replace"))

    def close(self) -> None:
        _docker("rm", "-f", self.name, check=False)
        shutil.rmtree(self.dir, ignore_errors=True)


def open_box(kind: str, key: str, work: Path, lifetime: float, grader: Path | None = None) -> LocalBox | DockerBox:
    return (DockerBox if kind == "docker" else LocalBox)(key, work, lifetime, grader)


def _kill_marked(mark: str | tuple[str, ...]) -> None:
    """Auch Prozesse, die sich vom Baum geloest haben: die Marke steht in ihrer Umgebung."""
    import psutil
    for _ in range(3):
        hit = []
        for p in psutil.process_iter():
            try:
                if p.pid != os.getpid() and p.environ().get(MARK, "").startswith(mark) and \
                        p.status() != psutil.STATUS_ZOMBIE:
                    p.kill()
                    hit.append(p)
            except (psutil.Error, OSError):
                continue
        if not hit:
            return
        psutil.wait_procs(hit, timeout=3)


def sweep(key: str, kind: str) -> None:
    """Rest eines Auftrags: Container, Prozesse, Ordner."""
    if kind == "docker" and shutil.which("docker"):
        rows = [z.split("\t") for z in _docker("ps", "-a", "--filter", f"label={LABEL}", "--format",
                                               f'{{{{.ID}}}}\t{{{{.Label "{LABEL}"}}}}', check=False).splitlines()]
        if left := [r[0] for r in rows if r[-1] == key or r[-1].startswith(f"{key}.")]:
            _docker("rm", "-f", *left, check=False)
    elif kind == "local":
        _kill_marked((f"{key}:", f"{key}."))
    for d in left_over(key):
        for _ in range(5):                   # Windows gibt Dateien toter Prozesse verzoegert frei
            shutil.rmtree(d, ignore_errors=True)
            if not d.exists():
                break
            time.sleep(0.2)
    with contextlib.suppress(OSError):          # nur wenn leer
        (Path.home() / "toolbox-projekte").rmdir()
