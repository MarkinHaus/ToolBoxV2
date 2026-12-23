"""
Laeufe: Modelle x Adapter, jeder Auftrag ein eigener Prozess. Der Zustand liegt nur auf der Platte:

    runs/<lauf>/run.json                     Auftraege des Laufs
    runs/<lauf>/cancelled                    Marke
    runs/<lauf>/jobs/<auftrag>/start.json    pid; exklusiv angelegt = genau ein Start
    runs/<lauf>/jobs/<auftrag>/events.jsonl  Fortschritt
    runs/<lauf>/jobs/<auftrag>/report.json   fertig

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
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from toolboxv2.mods.isaa.base.bench import paths
from toolboxv2.mods.isaa.base.bench.adapters import (
    AGENT_ADAPTERS, adapter_reports_tools, check_target, create_adapter, select_tasks)
from toolboxv2.mods.isaa.base.bench.core import JudgeProfile, Report, write_atomic
from toolboxv2.mods.isaa.base.bench.harness import kill_tree
from toolboxv2.mods.isaa.base.bench.judge import judge_models

WAITING, RUNNING, DONE, FAILED, CANCELLED = "wartet", "läuft", "fertig", "fehlgeschlagen", "abgebrochen"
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


def safe_name(name: str) -> str:
    return re.sub(r"[^\w.-]", "_", name).strip(".") or "_"


def _read(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, PermissionError, json.JSONDecodeError):  # noch nicht da oder gerade im Schreiben
        return default


def _write(path: Path, obj) -> None:
    write_atomic(path, json.dumps(obj, indent=2, ensure_ascii=False))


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


class RunManager:
    def __init__(self, root: Path | None = None, max_workers: int = 3):
        self.root = Path(root or paths.runs_dir())
        self.max_workers = max_workers
        self._procs: dict[Path, subprocess.Popen] = {}
        self._lock = threading.Lock()

    # -- anlegen ---------------------------------------------------------------

    def create(self, models: dict[str, str], adapters: list[str], task_dir: str | Path, suite: str | Path = "",
               modalities: list[str] | None = None, timeout: float = 120.0, mode: str = "standard") -> str:
        """Prueft alles, was vorher pruefbar ist (ValueError/OSError mit Grund), und legt den Lauf an."""
        if not models or not adapters:
            raise ValueError("Mindestens ein Modell und ein Adapter noetig")
        if not 1 <= float(timeout) <= 7200:
            raise ValueError("timeout muss zwischen 1 und 7200 Sekunden liegen")
        modalities = modalities or ["text"]
        for a in dict.fromkeys(adapters):
            for m in models.values():
                check_target(a, m)
            if not select_tasks(task_dir, suite, modalities, adapter_reports_tools(a))[0]:
                raise ValueError(f"Keine passende Aufgabe fuer Adapter '{a}' in {task_dir}")
        run_id = datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]
        jobs = []
        for mid, model in models.items():
            for a in dict.fromkeys(adapters):
                label = f"{mid}_{a}" if len(set(adapters)) > 1 else mid
                jobs.append({"job_id": f"{len(jobs):02d}_{safe_name(label)}"[:80], "model_id": label,
                             "model": model, "adapter": a})
        run = {"id": run_id, "created": datetime.now().isoformat(timespec="seconds"),
               "task_dir": str(Path(task_dir).resolve()), "suite": str(Path(suite).resolve()) if suite else "",
               "modalities": modalities, "timeout": float(timeout), "mode": mode, "jobs": jobs}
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
        ids = sorted((p.parent.name for p in self.root.glob("*/run.json")), reverse=True)
        return [self.status(i) for i in ids]

    def status(self, run_id: str) -> dict:
        d = self.run_dir(run_id)
        run = _read(d / "run.json")
        cancelled = (d / "cancelled").exists()
        run["jobs"] = [{**j, **self._job_status(d / "jobs" / j["job_id"], cancelled)} for j in run["jobs"]]
        states = {j["status"] for j in run["jobs"]}
        run["status"] = next((s for s in (RUNNING, WAITING, CANCELLED, FAILED) if s in states), DONE)
        if run["status"] == WAITING and states != {WAITING}:
            run["status"] = RUNNING
        return run

    def _job_status(self, d: Path, cancelled: bool) -> dict:
        # gerade angelegt und noch leer = startet
        start = _read(d / "start.json", {"claimed": time.time()}) if (d / "start.json").exists() else None
        own = self._procs.get(d)  # selbst gestartet: poll() ist genau. psutil meldet "zombie", solange Threads noch enden
        alive = own.poll() is None if own else start is not None and _alive(start)
        out = {"done": 0, "total": 0, "score": None, "provisional": False, "open_checks": 0, "judge_ok": None,
               "error": "", "errors": 0, "pid": (start or {}).get("pid"), "last": ""}
        for ev in self.events(d):
            if ev["type"] == "start":
                out["total"] = ev["total"]
            elif ev["type"] == "judge":
                out["judge_ok"] = ev["ok"]
            elif ev["type"] == "task":
                out.update(done=ev["done"], total=ev["total"], last=ev["task_id"])
                out["errors"] += bool(ev["error"])
                out["open_checks"] += ev["open"]
        rep = _read(d / "report.json")
        if rep:
            out.update(score=rep["total"], provisional=rep["provisional"], open_checks=rep["open_checks"],
                       error=rep["error"], tokens=rep["cost"]["total_tokens"], cost=rep["cost"]["total_cost"],
                       time_s=rep["cost"]["total_time_s"], aborted=bool(rep["metadata"].get("aborted")),
                       skipped=len(rep["metadata"].get("skipped_tasks", [])),
                       judge_detail=(rep.get("judge") or {}).get("detail", ""))
            if rep.get("judge"):
                out["judge_ok"] = rep["judge"]["ok"]
        if alive:  # auch mit Bericht: erst nach dem Prozessende ist der Agent-Ordner frei
            out["status"] = RUNNING
        elif rep:
            out["status"] = FAILED if rep["error"] else DONE
        elif cancelled:
            out["status"] = CANCELLED
        elif start is None:
            out["status"] = WAITING
        else:
            out["status"] = FAILED
            out["error"] = "Prozess beendet ohne Bericht: " + (self.log(d)[-400:].strip() or "kein Log")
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
                    if (d / "report.json").exists():
                        shutil.rmtree(d / "home", ignore_errors=True)

    def _start(self, run: dict, job: dict, d: Path) -> bool:
        import psutil
        try:
            with open(d / "start.json", "x", encoding="utf-8") as f:
                json.dump({"claimed": time.time()}, f)
        except FileExistsError:
            return False
        spec = {k: run[k] for k in ("task_dir", "suite", "modalities", "timeout", "mode")}
        spec.update(model_id=job["model_id"], model=job["model"], adapter=job["adapter"],
                    judge_profile=str(paths.judge_profile_file()), harness_file=str(paths.harness_file()))
        _write(d / "spec.json", spec)
        import toolboxv2
        src = str(Path(toolboxv2.__file__).resolve().parents[1])
        env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1",
               "PYTHONPATH": os.pathsep.join(p for p in (os.environ.get("PYTHONPATH", ""), src) if p)}
        env["BENCH_JUDGE_MODEL"] = ",".join(judge_models())  # samt Fallbacks aus icli, die nur hier lesbar sind
        if job["adapter"] in AGENT_ADAPTERS:  # der Agent des Nutzers bleibt unberuehrt (Specs S3)
            env["TB_HOME"] = str(d / "home")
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
                if j["status"] == WAITING:
                    continue
                start = _read(d / "jobs" / j["job_id"] / "start.json", {})
                if j["status"] == RUNNING and start.get("pid") and _alive(start):
                    kill_tree(start["pid"])

    def wait(self, run_id: str, on_event=None) -> dict:
        """Bis zum Ende fahren. on_event(job, ereignis). Strg+C bricht den Lauf ab."""
        seen: dict[str, int] = {}
        try:
            with ctrl_c():
                return self._wait(run_id, on_event, seen)
        except KeyboardInterrupt:
            self.cancel(run_id)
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

def run_job(job_dir: str | Path) -> int:
    d = Path(job_dir)
    spec = json.loads((d / "spec.json").read_text(encoding="utf-8"))
    paths.harness_file = lambda: Path(spec["harness_file"])  # TB_HOME kann hier der frische Agent-Ordner sein

    def emit(**ev):
        with open(d / "events.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(ev, ensure_ascii=False) + "\n")

    async def go() -> Report:
        profile = _read(Path(spec["judge_profile"]))
        tasks, _ = select_tasks(spec["task_dir"], spec["suite"], spec["modalities"],
                                adapter_reports_tools(spec["adapter"]))
        emit(type="start", total=len(tasks))
        adapter = await create_adapter(
            spec["adapter"], spec["model"], task_dir=spec["task_dir"], suite_path=spec["suite"],
            model_modalities=spec["modalities"], timeout=spec["timeout"],
            judge_profile=JudgeProfile.from_dict(profile) if profile else None,
            on_judge=lambda info: emit(type="judge", ok=info["ok"], model=info["model"], detail=info["detail"]),
            on_progress=lambda done, total, tid, ok, r: emit(
                type="task", done=done, total=total, task_id=tid, score=r.score, error=r.error[:300],
                open=r.open_checks, latency_ms=r.latency_ms))
        report = await adapter.benchmark(model_id=spec["model_id"], mode=spec["mode"])
        report.metadata.update(adapter=spec["adapter"], model=spec["model"])
        return report

    try:
        report = asyncio.run(go())
    except Exception as e:
        import traceback
        traceback.print_exc()
        report = Report(model_id=spec["model_id"], suite_id="", mode=spec["mode"],
                        error=f"{type(e).__name__}: {e}", metadata={"adapter": spec["adapter"], "model": spec["model"]})
    report.save(d / "report.json")
    return 1 if report.error else 0
