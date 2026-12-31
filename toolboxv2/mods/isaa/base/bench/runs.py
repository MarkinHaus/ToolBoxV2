"""
Laeufe: Modelle x Adapter, jeder Auftrag ein eigener Prozess. Der Zustand liegt nur auf der Platte:

    runs/<lauf>/run.json                     Auftraege des Laufs
    runs/<lauf>/cancelled                    Marke
    runs/<lauf>/jobs/<auftrag>/start.json    pid; exklusiv angelegt = genau ein Start
    runs/<lauf>/jobs/<auftrag>/events.jsonl  Fortschritt
    runs/<lauf>/jobs/<auftrag>/step_<n>.json letzter Schritt einer laufenden Aufgabe
    runs/<lauf>/jobs/<auftrag>/tasks/<id>.json   fertige Aufgabe; `retry` macht nur, was hier fehlt. Ab dem zweiten Durchgang <id>~<n>
    runs/<lauf>/jobs/<auftrag>/report.json   fertig
    runs/<lauf>/jobs/<auftrag>/before.json   Bericht vor `retry`; kommt zurueck, wenn das Nachholen abgebrochen wird

CLI und Web-UI sehen dieselben Laeufe; ein Neustart der UI verliert nichts (Specs S25).
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from contextlib import contextmanager, suppress
from datetime import datetime
from itertools import product
from pathlib import Path

from toolboxv2.mods.isaa.base.bench import paths, sandbox, start
from toolboxv2.mods.isaa.base.bench.adapters import BUILTIN, check_target, create_adapter
from toolboxv2.mods.isaa.base.bench.core import MAX_REPEAT, Report, TaskResult, round_key, with_round, write_atomic
from toolboxv2.mods.isaa.base.bench.harness import kill_tree
from toolboxv2.mods.isaa.base.bench.llm import join_models, runs_here, split_models
from toolboxv2.mods.isaa.base.bench.loader import fingerprint, load_tasks, with_prompt
from toolboxv2.mods.isaa.base.bench.runner import run_task, run_tasks
from toolboxv2.tb_core import lang
from toolboxv2.tb_core.lang import N_, T

WAITING, RUNNING, DONE, FAILED, CANCELLED = (
    N_("wartet"), N_("läuft"), N_("fertig"), N_("fehlgeschlagen"), N_("abgebrochen"))
MODULE = "toolboxv2.mods.isaa.base.bench"


@contextmanager
def ctrl_c():
    """Strg+C wirkt sofort. `asyncio.run` faengt das erste ab und bricht nur die Aufgabe ab, was bei
    blockierendem Code (Server, Warten auf Prozesse) nichts bewirkt."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    before = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, before)


def job_label(model_id: str, adapter: str, adapters, prompt: str) -> str:
    """Name im Bericht. Nur was vom Ueblichen abweicht, steht dabei."""
    return "_".join([model_id, *([adapter] if len(set(adapters)) > 1 else []), *([prompt] if prompt != "good" else [])])


def retry_command(run_id: str) -> str:
    return f"python -m {MODULE} retry {run_id}"


def safe_name(name: str) -> str:
    return re.sub(r"[^\w.-]", "_", name).strip(".") or "_"


def _read(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, PermissionError, json.JSONDecodeError):  # noch nicht da oder gerade im Schreiben
        return default


def _write(path: Path, obj) -> None:
    write_atomic(path, json.dumps(obj, indent=2, ensure_ascii=False))


def _finished(job_dir: Path) -> set[str]:
    """Siehe TaskResult.key."""
    return {p.stem for p in (job_dir / "tasks").glob("*.json")}


def _keep(job_dir: Path, r: TaskResult) -> None:
    """Technische Fehler und nicht Bewertetes gelten als fehlend. Rote Checks und Zeitlimit sind ein Ergebnis."""
    if not r.error and not r.grader_error:
        (job_dir / "tasks").mkdir(exist_ok=True)
        Report("", results=[r]).save(job_dir / "tasks" / f"{r.key}.json")


def _alive(start: dict) -> bool:
    import psutil
    if not start.get("pid"):  # angelegt, Prozess entsteht gerade
        return time.time() - start.get("claimed", 0) < 15
    try:
        p = psutil.Process(start["pid"])
        # create_time: dieselbe PID kann laengst ein anderes Programm sein
        return p.status() != psutil.STATUS_ZOMBIE and abs(p.create_time() - start["create_time"]) < 2
    except psutil.NoSuchProcess:
        return False


def _task_processes(d: Path) -> list[int]:
    import psutil
    return [p.pid for p in psutil.process_iter(["cmdline"]) if (p.info["cmdline"] or [])[-3:-1] == ["_job", str(d)]]


def task_slots(parallel: bool | None, models: str, tasks: int, jobs: int) -> int:
    """So viele Aufgaben eines Auftrags laufen gleichzeitig. parallel: True, False oder None = ja, ausser das Modell rechnet
    auf diesem Rechner. Der Agent wartet meist auf das Modell, darum zwei je Kern; jede braucht aber Speicher."""
    import psutil
    if parallel is False or parallel is None and runs_here(models):
        return 1
    room = min(2 * (os.cpu_count() or 2), int(psutil.virtual_memory().available / 1.5e9))
    return max(1, min(tasks, room // max(1, jobs)))


class RunManager:
    def __init__(self, root: Path | None = None, max_workers: int = 3):
        self.root = Path(root or paths.runs_dir())
        self.max_workers = max_workers
        self._procs: dict[Path, subprocess.Popen] = {}
        self._lock = threading.Lock()

    # -- anlegen ---------------------------------------------------------------

    def create(self, models: dict[str, str], adapters: list[str], task_dir: str | Path, only: list[str] | None = None,
               timeout: float | None = None, kind: str = "docker", prompts: tuple[str, ...] | list[str] = ("good",),
               out=None, parallel: bool | None = None, repeat: int = 1) -> str:
        """Prueft alles, was vorher pruefbar ist (ValueError mit Grund), und legt den Lauf an.
        models: Name -> "fast" oder "fast,complex", siehe llm.split_models.
        timeout: ueberschreibt das Zeitlimit jeder Aufgabe. prompts: "good", "poor" oder beide, je ein Auftrag.
        parallel: Aufgaben nebeneinander, siehe task_slots. repeat: so oft jede Aufgabe, fuer Mittel und Spanne.
        out(name) -> Pfad: wohin der Bericht am Ende kopiert wird, auch nach `retry`. None: gar nicht."""
        if not models or not adapters:
            raise ValueError(T("Mindestens ein Modell und ein Adapter nötig"))
        if timeout is not None and not 1 <= float(timeout) <= 7200:
            raise ValueError(T("timeout muss zwischen 1 und 7200 Sekunden liegen"))
        if type(repeat) is not int or not 1 <= repeat <= MAX_REPEAT:
            raise ValueError(T("Jede Aufgabe läuft 1 bis {0} Mal", MAX_REPEAT))
        pairs = {}
        for mid, text in models.items():
            fast, complex_ = split_models(text)
            pairs[mid] = fast, "" if complex_ == fast else complex_
        for a in dict.fromkeys(adapters):
            for fast, complex_ in pairs.values():
                check_target(a, fast, kind, complex_)
        tasks = load_tasks(task_dir, only)
        for p in prompts:
            with_prompt(tasks, p)
        sandbox.check(kind, tasks)
        if (vfs := [t.id for t in tasks if t.tools != "all"]) and (ext := [a for a in adapters if a not in BUILTIN]):
            raise ValueError(T("{0} hat die Werkzeuge für diese Aufgaben nicht: {1}", ", ".join(ext), ", ".join(vfs)))
        self.sweep_dead()
        run_id = datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]
        jobs = []
        for mid, (model, complex_) in pairs.items():
            for a, prompt in product(dict.fromkeys(adapters), dict.fromkeys(prompts)):
                label = job_label(mid, a, adapters, prompt)
                jobs.append({"job_id": f"{len(jobs):02d}_{safe_name(label)}"[:80], "model_id": label,
                             "model": model, "complex": complex_, "adapter": a, "prompt": prompt,
                             "out": str(Path(o).resolve()) if out and (o := out(label)) else ""})
        run = {"id": run_id, "created": datetime.now().isoformat(timespec="seconds"),
               "task_dir": str(Path(task_dir).resolve()), "only": [t.id for t in tasks],
               "timeout": timeout and float(timeout), "sandbox": kind, "language": lang.language(),
               "parallel": parallel, "repeat": repeat, "prints": {t.id: fingerprint(t) for t in tasks}, "jobs": jobs}
        for j in jobs:
            (self.root / run_id / "jobs" / j["job_id"]).mkdir(parents=True)
        _write(self.root / run_id / "run.json", run)  # zuletzt: erst damit gibt es den Lauf
        return run_id

    # -- lesen -----------------------------------------------------------------

    def run_dir(self, run_id: str) -> Path:
        if not re.fullmatch(r"\d{8}-\d{6}-[0-9a-f]{4}", run_id or "") or not (self.root / run_id / "run.json").exists():
            raise KeyError(run_id)
        return self.root / run_id

    def list(self) -> list[dict]:
        out = []
        for i in sorted((p.parent.name for p in self.root.glob("*/run.json")), reverse=True):
            with suppress(KeyError):        # ein anderer Prozess hat ihn gerade geloescht
                out.append(self.status(i))
        return out

    def status(self, run_id: str) -> dict:
        d = self.run_dir(run_id)
        if (run := _read(d / "run.json")) is None:
            raise KeyError(run_id)
        cancelled = (d / "cancelled").exists()
        run.setdefault("sandbox", "")
        # Laeufe des alten Frage-Bench haben keine Sandbox und lassen sich nicht nachholen
        repeat = run.setdefault("repeat", 1)
        wanted = {round_key(t, n) for t in run.get("only") or [] for n in range(1, repeat + 1)} if run["sandbox"] else set()
        run["jobs"] = [{**j, **self._job_status(d / "jobs" / j["job_id"], cancelled, wanted)} for j in run["jobs"]]
        run["missing"] = sum(j["missing"] for j in run["jobs"])
        states = {j["status"] for j in run["jobs"]}
        run["status"] = next((s for s in (RUNNING, WAITING, CANCELLED, FAILED) if s in states), DONE)
        if run["status"] == WAITING and states != {WAITING}:
            run["status"] = RUNNING
        return run

    def _job_status(self, d: Path, cancelled: bool, wanted: set[str]) -> dict:
        # gerade angelegt und noch leer = startet
        start = _read(d / "start.json", {"claimed": time.time()}) if (d / "start.json").exists() else None
        own = self._procs.get(d)  # selbst gestartet: poll() ist genau. psutil meldet "zombie", solange Threads noch enden
        alive = own.poll() is None if own else start is not None and _alive(start)
        out = {"done": 0, "total": 0, "score": None, "range": None, "report": False, "passed": 0, "apart": 0, "ungraded": 0, "error": "", "errors": 0,
               "legacy": False, "pid": (start or {}).get("pid"), "last": "", "steps": []}
        for ev in self.events(d):
            if ev["type"] == "start":
                out.update(total=ev["total"], apart=ev.get("apart", 0))
            elif ev["type"] == "prepare":
                out["last"] = ev["text"]
            elif ev["type"] == "task":
                out.update(done=ev["done"], total=ev["total"], last=with_round(ev["task_id"], ev.get("round", 1), ev.get("rounds", 1)))
                out["errors"] += bool(ev["error"])
                out["passed"] += ev.get("passed") is True and not ev.get("behavior")
        missing = wanted - _finished(d)
        if rep := _read(d / "report.json"):
            r = Report.from_dict(rep)
            out.update(score=r.total, range=r.spread, passed=r.tasks_passed, ungraded=r.tasks_ungraded, error=r.error, report=True,
                       done=len(r.results), legacy=r.legacy, tokens=r.to_dict()["cost"]["total_tokens"],
                       time_s=r.total_time_s, aborted=r.metadata.get("aborted") and r.metadata.get("abort_reason", "?"))
            out["total"] = out["total"] or len(r.results)
            missing -= {x.key for x in r.results if not x.error and not x.grader_error}
        out["missing"] = len(missing)
        if alive:  # auch mit Bericht: erst nach dem Prozessende ist der Agent-Ordner frei
            out["status"] = RUNNING
            steps = sorted(d.glob("step_*.json"), key=lambda p: int(p.stem[5:]))
            out["steps"] = [s["text"] for p in steps if (s := _read(p))]
        elif rep:
            out["status"] = FAILED if rep["error"] else DONE
        elif cancelled:
            out["status"] = CANCELLED
        elif start is None:
            out["status"] = WAITING
        else:
            out["status"] = FAILED
            out["error"] = T("Prozess beendet ohne Bericht: {0}", self.log(d)[-400:].strip() or T("kein Log"))
        return out

    @staticmethod
    def events(job_dir: Path) -> list[dict]:
        try:
            lines = (job_dir / "events.jsonl").read_text(encoding="utf-8").split("\n")
        except FileNotFoundError:
            return []
        return [json.loads(z) for z in lines[:-1] if z]  # letzte Zeile kann halb geschrieben sein

    @staticmethod
    def log(job_dir: Path) -> str:
        f = job_dir / "job.log"
        return f.read_text(encoding="utf-8", errors="replace") if f.exists() else ""

    def report_paths(self, run_id: str) -> list[Path]:
        d = self.run_dir(run_id)
        paths_ = [d / "jobs" / j["job_id"] / "report.json" for j in _read(d / "run.json")["jobs"]]
        return [p for p in paths_ if p.exists()]

    # -- steuern ---------------------------------------------------------------

    def tick(self, only: str | None = None) -> None:
        """Wartende Auftraege starten, solange Plaetze frei sind; fertige Agent-Ordner aufraeumen."""
        with self._lock:
            runs = [self.status(only)] if only else [r for r in self.list() if r["status"] in (WAITING, RUNNING)]
            busy = sum(j["status"] == RUNNING for r in runs for j in r["jobs"])
            for run in reversed(runs):  # aelteste zuerst
                for j in run["jobs"]:
                    d = self.root / run["id"] / "jobs" / j["job_id"]
                    if j["status"] == WAITING and busy < self.max_workers:
                        busy += self._start(run, j, d)
            for d, p in list(self._procs.items()):
                if p.poll() is not None:
                    del self._procs[d]
                    self._sweep(d)
                    if (d / "report.json").exists():
                        shutil.rmtree(d / "home", ignore_errors=True)

    @staticmethod
    def _sweep(d: Path) -> None:
        """Container, Prozesse und Ordner eines beendeten Auftrags."""
        spec = _read(d / "spec.json", {})
        for pid in _task_processes(d):          # der Auftrag starb, seine Aufgaben fragen sonst weiter das Modell
            kill_tree(pid)
        if spec.get("key"):
            sandbox.sweep(spec["key"], spec["sandbox"])

    def sweep_dead(self) -> None:
        """Reste von Auftraegen, deren Prozess starb, als niemand zusah (Absturz, Neustart des Rechners)."""
        for start in self.root.glob("*/jobs/*/start.json"):
            d = start.parent
            if not (d / "report.json").exists() and not (d / "swept").exists() and d not in self._procs \
                    and not _alive(_read(start, {"claimed": time.time()})):
                self._sweep(d)
                (d / "swept").touch()

    def _start(self, run: dict, job: dict, d: Path) -> bool:
        import psutil
        try:
            with open(d / "start.json", "x", encoding="utf-8") as f:
                json.dump({"claimed": time.time()}, f)
        except FileExistsError:
            return False
        spec = {k: run.get(k) for k in ("task_dir", "only", "timeout", "sandbox", "language", "repeat")}
        spec.update(run=run["id"], model_id=job["model_id"], model=job["model"], complex=job.get("complex", ""), adapter=job["adapter"], prompt=job.get("prompt", "good"),
                    key=f"{run['id']}-{job['job_id'].split('_')[0]}", bench_dir=str(paths.bench_dir()),
                    slots=task_slots(run.get("parallel"), join_models(job["model"], job.get("complex", "")), len(run["only"]) * run["repeat"],
                                     min(self.max_workers, len(run["jobs"]))))
        _write(d / "spec.json", spec)
        import toolboxv2
        src = str(Path(toolboxv2.__file__).resolve().parents[1])
        env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1",
               "PYTHONPATH": os.pathsep.join(p for p in (os.environ.get("PYTHONPATH", ""), src) if p)}
        if job["adapter"] in BUILTIN:  # der Agent des Nutzers bleibt unberuehrt (Specs S3)
            # auch die Nebenaufrufe des Agenten (Skill-Auswahl, Zusammenfassen) macht das gemessene Fast-Modell
            env.update(dict.fromkeys(("BLITZMODEL", "FASTMODEL", "SUMMARYMODEL"), job["model"]),
                       COMPLEXMODEL=job.get("complex") or job["model"])
            env["TB_HOME"] = str(d / "home")        # je Aufgabe ein eigener darunter, siehe run_job
            (d / "home").mkdir(exist_ok=True)
        # eigene Prozessgruppe: Strg+C in der UI beendet laufende Auftraege nicht
        group = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt"
                 else {"start_new_session": True})
        with open(d / "job.log", "ab") as log:
            p = subprocess.Popen([sys.executable, "-m", MODULE, "_job", str(d)], cwd=d, env=env, stdout=log,
                                 stderr=log, stdin=subprocess.DEVNULL, **group)
        self._procs[d] = p
        try:
            created = psutil.Process(p.pid).create_time()
        except psutil.NoSuchProcess:
            created = 0.0
        _write(d / "start.json", {"claimed": time.time(), "pid": p.pid, "create_time": created})
        return True

    def cancel(self, run_id: str) -> None:
        d = self.run_dir(run_id)
        with self._lock:
            (d / "cancelled").touch()
            for j in self.status(run_id)["jobs"]:
                job = d / "jobs" / j["job_id"]
                start = _read(job / "start.json", {})
                if j["status"] == RUNNING and start.get("pid") and _alive(start):
                    kill_tree(start["pid"])
                if start:
                    self._sweep(job)
                if (job / "before.json").exists() and not (job / "report.json").exists():
                    os.replace(job / "before.json", job / "report.json")

    def delete(self, run_id: str) -> None:
        """Endgueltig, mit Berichten und Logs. Mit `-o` oder als HTML gespeicherte Berichte liegen woanders und bleiben."""
        d = self.run_dir(run_id)
        with self._lock:
            if self.status(run_id)["status"] in (WAITING, RUNNING):
                raise ValueError(T("Lauf {0} läuft noch", run_id))
            for job in (d / "jobs").glob("*"):
                if (job / "start.json").exists() and not (job / "report.json").exists() and not (job / "swept").exists():
                    self._sweep(job)
                self._procs.pop(job, None)
            # erst umbenennen: Haelt Windows eine Datei fest, scheitert es hier und der Lauf ist noch ganz
            trash = self.root / "deleted"
            trash.mkdir(exist_ok=True)
            os.rename(d, trash / run_id)
            shutil.rmtree(trash, ignore_errors=True)    # Reste nimmt das naechste Loeschen mit

    def retry(self, run_id: str) -> int:
        """Macht nur, was fehlt: nicht gelaufen, technischer Fehler, nicht bewertet. Rueckgabe: Anzahl der Aufgaben."""
        d = self.run_dir(run_id)
        with self._lock:
            run = self.status(run_id)
            if run["status"] in (WAITING, RUNNING):
                raise ValueError(T("Lauf {0} läuft noch", run_id))
            jobs = [j for j in run["jobs"] if j["missing"]]
            if not jobs:
                raise ValueError(T("In Lauf {0} fehlt nichts", run_id))
            for j in jobs:      # alles Pruefbare, bevor sich etwas aendert
                check_target(j["adapter"], j["model"], run["sandbox"], j.get("complex", ""))
            sandbox.check(run["sandbox"], self._same_tasks(run))
            for j in jobs:
                self._reset(d / "jobs" / j["job_id"])
            (d / "cancelled").unlink(missing_ok=True)       # zuletzt: bis hier startet keine andere UI etwas
        return sum(j["missing"] for j in jobs)

    @staticmethod
    def _same_tasks(run: dict) -> list:
        """Die Aufgaben eines Laufs, wenn sie noch dieselben sind. Sonst stuende im Bericht Altes neben Neuem."""
        there = {t.id: t for t in load_tasks(run["task_dir"])}
        old = run.get("prints")
        if old is None:         # Laeufe von frueher: Die mitgelieferten Aufgaben sind seitdem alle anders
            own_ones = Path(run["task_dir"]) != paths.PKG_TASKS.resolve()
            old = {i: fingerprint(there[i]) if own_ones and i in there else "" for i in run["only"]}
        changed = [i for i in run["only"] if i not in there or fingerprint(there[i]) != old[i]]
        if changed:
            raise ValueError(T("Lauf {0} lässt sich nicht fortsetzen, diese Aufgaben haben sich seitdem geändert: {1}. Bitte neu starten",
                               run["id"], ", ".join(changed)))
        return [there[i] for i in run["only"]]

    def _reset(self, d: Path) -> None:
        """Auftrag wieder auf „wartet“. Fertige Aufgaben bleiben in tasks/."""
        self._procs.pop(d, None)
        self._sweep(d)
        shutil.rmtree(d / "home", ignore_errors=True)
        if (d / "report.json").exists():
            r = Report.load(d / "report.json")
            for x in r.results:
                _keep(d, x)
            if r.error:
                (d / "report.json").unlink()
            else:
                os.replace(d / "report.json", d / "before.json")
        for f in (*d.glob("step_*.json*"), *d.glob("task_*.json*")):
            f.unlink()
        for name in ("events.jsonl", "swept", "start.json"):     # start.json zuletzt: danach darf er starten
            (d / name).unlink(missing_ok=True)

    def wait(self, run_id: str, on_event=None) -> dict:
        """Bis zum Ende fahren. on_event(job, ereignis). Strg+C bricht den Lauf ab."""
        seen: dict[str, int] = {}
        try:
            with ctrl_c():
                return self._wait(run_id, on_event, seen)
        except KeyboardInterrupt:
            self.cancel(run_id)
            print("\n  " + T("Fehlende Aufgaben nachholen: {0}", retry_command(run_id)))
            raise

    def _wait(self, run_id: str, on_event, seen: dict[str, int]) -> dict:
        while True:
            self.tick(only=run_id)
            run = self.status(run_id)
            for j in run["jobs"]:
                evs = self.events(self.root / run_id / "jobs" / j["job_id"])
                for ev in evs[seen.get(j["job_id"], 0):]:
                    if on_event:
                        on_event(j, ev)
                seen[j["job_id"]] = len(evs)
            if run["status"] not in (WAITING, RUNNING):
                self.tick(only=run_id)
                return run
            time.sleep(0.15)


# -- der Auftrag selbst (eigener Prozess) --------------------------------------

def _open_job(job_dir: str | Path):
    d = Path(job_dir)
    spec = json.loads((d / "spec.json").read_text(encoding="utf-8"))
    paths.bench_dir = lambda: Path(spec["bench_dir"])   # TB_HOME ist hier ein frischer Agent-Ordner
    lang.use(spec["language"])

    def emit(**ev):
        with open(d / "events.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(ev, ensure_ascii=False) + "\n")
    return d, spec, emit


def run_job(job_dir: str | Path) -> int:
    d, spec, emit = _open_job(job_dir)
    meta = {"adapter": spec["adapter"], "model": spec["model"], "complex": spec.get("complex", ""), "sandbox": spec["sandbox"],
            "prompt": spec["prompt"], "run": spec["run"]}
    repeat = spec["repeat"]

    def say(text):
        emit(type="prepare", text=text)

    def one(tasks, i) -> TaskResult:
        """Eigener Prozess und eigenes TB_HOME je Aufgabe: isaa merkt sich Geloestes und schriebe es sonst der naechsten
        in den Kontext. Das Ergebnis hinge davon ab, was vorher lief."""
        env, out, step = dict(os.environ), d / f"task_{i}.json", d / f"step_{i}.json"
        key = sandbox.task_key(spec["key"], i)
        t = tasks[i % len(tasks)]
        _write(step, {"text": f"{with_round(t.id, i // len(tasks) + 1, repeat)}: {T('startet')}"})
        home = sandbox.new_work_dir(key)        # nicht unter runs/: der Agent sieht den Pfad (G39)
        if spec["adapter"] in BUILTIN:
            env["TB_HOME"] = str(home)
        code = subprocess.run([sys.executable, "-m", MODULE, "_job", str(d), str(i)], env=env, cwd=d,
                              stdin=subprocess.DEVNULL).returncode
        shutil.rmtree(home, ignore_errors=True)
        step.unlink(missing_ok=True)
        if out.exists():
            res = Report.load(out).results[0]
            _keep(d, res)
            out.unlink()
        else:
            res = t.result(error=T("Prozess beendet ohne Bericht: {0}", f"Exit {code}"))
            sandbox.sweep(key, spec["sandbox"])     # nur diese: die anderen laufen noch
        return res

    def go() -> Report:
        tasks = with_prompt(load_tasks(spec["task_dir"], spec["only"]), spec["prompt"])
        total = len(tasks) * repeat
        emit(type="start", total=total, apart=sum(bool(t.behavior) for t in tasks) * repeat)
        keys = [round_key(t.id, n) for n in range(1, repeat + 1) for t in tasks]        # Reihenfolge wie in run_tasks
        kept = {i: Report.load(d / "tasks" / f"{k}.json").results[0] for i, k in enumerate(keys) if k in _finished(d)}
        for origin in dict.fromkeys(t.origin for t in tasks):   # alles Fehlbare vor dem ersten Modellaufruf (G10)
            start.prepare(origin)
        if spec["sandbox"] == "docker":
            sandbox.ensure_image(say)
        slots = spec.get("slots", 1)
        if total - len(kept) > 1:
            say(T("Bis zu {0} Aufgaben gleichzeitig", slots) if slots > 1 else T("Die Aufgaben laufen nacheinander"))
        say(T("Der Agent wird gestartet"))
        report = run_tasks(
            tasks, spec["model_id"], lambda i: kept.get(i) or one(tasks, i),
            slots=slots, repeat=repeat, on_task=lambda done, total, r, i: emit(
                type="task", done=done, total=total, task_id=r.task_id, round=r.round, rounds=repeat, score=r.score,
                passed=r.passed, behavior=r.behavior, error=(r.error or r.grader_error)[:300], stop=r.stop,
                latency_ms=r.latency_ms, kept=i in kept))
        report.metadata.update(meta)
        return report

    try:
        report = go()
    except Exception as e:
        if not isinstance(e, ValueError):       # ValueError: Eingabe oder Umgebung, der Text reicht
            import traceback
            traceback.print_exc()
        report = Report(spec["model_id"], metadata=meta, error=str(e) if isinstance(e, ValueError) else f"{type(e).__name__}: {e}")
    report.save(d / "report.json")
    return 1 if report.error else 0


def run_one(job_dir: str | Path, i: int) -> int:
    """Eine Aufgabe des Auftrags in einem Durchgang, gezaehlt wie in run_tasks. Endet der Prozess ohne Ergebnis, meldet das run_job."""
    d, spec, _ = _open_job(job_dir)
    tasks = with_prompt(load_tasks(spec["task_dir"], spec["only"]), spec["prompt"])
    task, n_round = tasks[i % len(tasks)], i // len(tasks) + 1
    name = with_round(task.id, n_round, spec["repeat"])

    async def go() -> TaskResult:
        return await run_task(task, await create_adapter(spec["adapter"], spec["model"], spec.get("complex", "")), spec["sandbox"],
                              sandbox.task_key(spec["key"], i), spec["timeout"],
                              lambda n, tool: _write(d / f"step_{i}.json", {"text": f"{name}: {n}. {tool}"}))
    res = asyncio.run(go())
    res.round = n_round
    Report(spec["model_id"], results=[res]).save(d / f"task_{i}.json")
    return 0
