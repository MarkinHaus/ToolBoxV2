"""The manager of the runs: rounds, keep or discard, pause, crash and going on (specs §7, §8).

A run is a folder `data_root()/isaa_loop/runs/<id>`: run.json (what was started), state.json (the last finished
round), results.jsonl, package/, repo/. tb_web.runs executes it and carries pause, stop and progress."""
import asyncio
import json
import os
import shutil
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

from toolboxv2.tb_core.lang import T
from toolboxv2.mods.isaa.base.bench.core import write_atomic
from toolboxv2.tb_web import runs

from .agent import Agent, ModelDead, SandboxDead
from .evalrun import DockerError, Eval, Verdict, alive, image
from .package import Package, load
from .source import TooLarge, Workspace

JOB = "isaa_loop"


class LoopError(RuntimeError):
    """A plain message for the user."""


class Broken(LoopError):
    """The surroundings fail, not the agent: pause instead of counting a round."""


def root() -> Path:
    from toolboxv2.tb_manifest import paths
    return paths.data_root() / "isaa_loop" / "runs"


def _alive(who: dict) -> bool:
    import psutil
    try:
        p = psutil.Process(who["pid"])
        return p.status() != psutil.STATUS_ZOMBIE and abs(p.create_time() - who["created"]) < 2
    except (psutil.NoSuchProcess, KeyError):
        return False


def missing(package: Package, model: str) -> list[str]:
    """Everything that a start would stumble over."""
    out = []
    if not shutil.which("git"):
        out.append(T("git ist nicht installiert"))
    try:
        import agent_sandbox  # noqa: F401
    except ImportError as e:
        out.append(T("agent-sandbox fehlt ({0}): pip install agent-sandbox", e))
    try:
        from toolboxv2.mods.isaa.base.bench.llm import check_model
        check_model(model)
    except ValueError as e:
        out.append(str(e))
    memory = package.limits.memory
    if memory:
        import psutil
        unit = {"b": 1, "k": 1024, "m": 1024 ** 2, "g": 1024 ** 3}.get(memory[-1].lower(), 1)
        need = int(memory.rstrip("bkmgBKMG")) * unit * package.mode.agents
        if need > psutil.virtual_memory().total:
            out.append(T("limits.memory: {0} mal {1} Agent(s) ist mehr als dieser Rechner hat", memory, package.mode.agents))
    try:
        alive()
        image(package)
    except DockerError as e:
        out.append(str(e))
    return out


class Run:
    def __init__(self, id_: str):
        self.id, self.folder = id_, root() / id_
        try:
            self.info = json.loads((self.folder / "run.json").read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise LoopError(T("Es gibt keinen Lauf {0!r}", id_)) from None

    # -- files ----------------------------------------------------------------------
    @property
    def package(self) -> Package:
        package = load(self.folder / "package")
        return package

    @property
    def state(self) -> dict:
        return json.loads((self.folder / "state.json").read_text(encoding="utf-8"))

    def _write(self, name: str, data: dict) -> None:
        write_atomic(self.folder / name, json.dumps(data, ensure_ascii=False, indent=1))

    @property
    def rows(self) -> list[dict]:
        """The finished rounds. A line behind the state belongs to a round that a crash cut off."""
        last, out = self.state["round"], []
        for line in (self.folder / "results.jsonl").read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except ValueError:                          # cut off in the middle
                break
            if row["round"] <= last:
                out.append(row)
        return out

    @property
    def job(self) -> runs.Run | None:
        try:
            return runs.get(self.info["job"])
        except KeyError:                                # deleted after keep_days
            return None

    @property
    def working(self) -> bool:
        """A living process works on it."""
        try:
            return _alive(json.loads((self.folder / "worker.json").read_text(encoding="utf-8")))
        except (OSError, ValueError):
            return False

    @property
    def status(self) -> str:
        job, state = self.job, self.state
        if job is None:
            return state["ended"] or runs.PAUSED
        if job.status in (runs.RUNS, runs.WAITS) and not self.working:
            return "unterbrochen"
        return job.status

    def summary(self) -> dict:
        s, p = self.state, self.info["stop"]
        job = self.job
        reason = s["reason"] or (job.error if job and job.status == runs.FAILED else "")
        return {"id": self.id, "folder": str(self.folder), "state": self.status, "reason": reason, "round": s["round"],
                "rounds": p.get("rounds"), "best": s["best"], "base": s["base"], "tokens": s["tokens"],
                "model": self.info["model"], "source": self.info["source"]}


def every() -> list[Run]:
    found = [Run(f.parent.name) for f in root().glob("*/run.json")]
    return sorted(found, key=lambda r: r.info["created"])


def get(id_: str | None = None) -> Run:
    """A run by its id or the start of it; without one the last."""
    if id_ and (root() / Path(id_).name / "run.json").exists():
        return Run(Path(id_).name)
    found = [r for r in every() if not id_ or r.id.startswith(id_)]
    if not found:
        raise LoopError(T("Es gibt keinen Lauf {0!r}", id_) if id_ else T("Es gibt noch keinen Lauf"))
    if id_ and len(found) > 1:
        raise LoopError(T("Mehrere Läufe passen zu {0!r}: {1}", id_, ", ".join(r.id for r in found)))
    return found[-1]


# -- start and go on ------------------------------------------------------------------
def create(folder, model: str, with_changes: bool | None = None) -> Run:
    """Copy the package, take the source, measure where it starts. Blocks as long as the eval takes."""
    package = load(folder)
    if problems := missing(package, model):
        raise LoopError("\n".join(problems))
    id_ = f"{package.name}-{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:4]}"
    target = root() / id_
    target.mkdir(parents=True)
    try:
        own = target / "package"
        shutil.copytree(package.folder, own)
        if package.source.path is not None:             # relative to the package the user has
            import yaml
            env = yaml.safe_load((own / "env.yaml").read_text(encoding="utf-8"))
            env["source"]["path"] = str(package.root)
            (own / "env.yaml").write_text(yaml.safe_dump(env, allow_unicode=True, sort_keys=False), encoding="utf-8")
        start = package.root
        package = load(own)
        space = Workspace(target, package)
        commits = space.create(with_changes)
        began = time.monotonic()
        test = Eval(target, package, space, id_, commits["base"])
        try:
            verdict = test.measure(commits["base"])
        finally:
            test.remove()
        if not verdict.passed:
            raise LoopError(T("Der Ausgangsstand besteht das Eval nicht: {0}", verdict.notes))
        best = {"round": 0, "agent": 0, "score": verdict.score, "commit": commits["base"]}
        run = {"id": id_, "created": time.time(), "model": model, "job": "", "source": str(start), **commits,
               "stop": package.stop.model_dump(exclude_none=True)}
        state = {"round": 0, "best": best, "base": best, "tokens": 0, "seconds": 0.0, "idle": 0, "reason": "", "ended": ""}
        row = _row(0, 0, commits["base"], verdict, "base", "", 0, time.monotonic() - began)
        (target / "results.jsonl").write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
        write_atomic(target / "state.json", json.dumps(state))
        write_atomic(target / "run.json", json.dumps(run))          # last: from here on the run exists
    except BaseException:
        shutil.rmtree(target, ignore_errors=True)
        raise
    return Run(id_)


def begin(run: Run) -> runs.Run:
    """Let this process work on the run, also after a pause or a crash. A Runner has to be started for it."""
    if run.working:
        raise LoopError(T("{0} läuft schon", run.id))
    if run.state["ended"] or run.status in (runs.DONE, runs.CANCELLED):
        raise LoopError(T("{0} ist beendet", run.id))
    name = f"{JOB}:{run.id}"                            # its own name: no other process picks it up
    runs.register(name, _job)
    me = os.getpid()
    import psutil
    run._write("worker.json", {"pid": me, "created": psutil.Process(me).create_time()})
    old = run.job
    if old and old.status == runs.PAUSED:
        old.resume()
        return old
    if old:                                             # its process died: a fresh job goes on from state.json
        old.cancel()
    job = runs.adopt(name, {"round": run.state["round"]}, id=run.id)
    run.info["job"] = job.id
    run._write("run.json", run.info)
    return job


def stop(run: Run, wait_s: float = 25) -> None:
    """End for good. The best state stays."""
    if run.state["ended"]:
        raise LoopError(T("{0} ist beendet", run.id))
    if job := run.job:
        job.cancel()
    end = time.time() + wait_s
    while run.working and time.time() < end:
        time.sleep(0.2)
    if run.working:
        raise LoopError(T("{0} hört nicht: der Prozess {1} arbeitet noch", run.id,
                          json.loads((run.folder / "worker.json").read_text())["pid"]))
    state = run.state
    if not state["ended"]:                              # nobody was working on it
        _clean(run, run.package)
        run._write("state.json", state | {"ended": runs.CANCELLED})


def pause(run: Run) -> None:
    if not run.working:
        raise LoopError(T("{0} läuft nicht", run.id))
    run.job.pause()


# -- the rounds -------------------------------------------------------------------------
def _row(number, agent, commit, verdict: Verdict, decision, idea, tokens, seconds) -> dict:
    return {"round": number, "agent": agent, "commit": commit, "score": verdict.score, "metrics": verdict.metrics,
            "decision": decision, "idea": idea, "notes": verdict.notes, "tokens": tokens, "seconds": round(seconds, 1)}


def _over(package: Package, state: dict) -> str:
    """Why the run is over, or ''."""
    stop_, best = package.stop, state["best"]["score"]
    if stop_.score is not None and (best >= stop_.score if package.score.direction == "max" else best <= stop_.score):
        return "score"
    for name, now in (("rounds", state["round"]), ("plateau", state["idle"]), ("tokens", state["tokens"]),
                      ("hours", state["seconds"] / 3600)):
        most = getattr(stop_, name)
        if most is not None and now >= most:
            return name
    return ""


def _clean(run: Run, package: Package) -> None:
    Eval(run.folder, package, None, run.id, "").remove()
    Agent(run.folder / "agent-1", package, run.id, run.info["model"]).clean()


interrupted = threading.Event()                         # Ctrl+C: put the round away and pause


async def _job(active, id: str) -> dict:
    run = Run(id)
    package, state = run.package, run.state
    space = Workspace(run.folder, package)
    test = Eval(run.folder, package, space, run.id, run.info["base"])
    (run.folder / "agent-1").mkdir(exist_ok=True)
    agent = Agent(run.folder / "agent-1", package, run.id, run.info["model"])
    keep = run.rows                                     # without the lines of a round that was cut off
    write_atomic(run.folder / "results.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in keep))
    if state["reason"]:
        state["reason"] = ""
        run._write("state.json", state)
    try:
        await asyncio.to_thread(_clean, run, package)   # what a crash left behind
        while not (reason := _over(package, state)):
            active.progress(min(1.0, state["round"] / (package.stop.rounds or state["round"] + 1)),
                            T("Runde {0}", state["round"] + 1))
            row = await _round(run, package, space, test, agent, state)
            with (run.folder / "results.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            better = row["decision"] == "keep"
            state = state | {"round": row["round"], "tokens": state["tokens"] + row["tokens"],
                             "seconds": state["seconds"] + row["seconds"], "idle": 0 if better else state["idle"] + 1}
            if better:
                state["best"] = {k: row[k] for k in ("round", "agent", "score", "commit")}
            run._write("state.json", state)
            active.save({"round": state["round"]})      # ends here if somebody asked for a pause
        run._write("state.json", state | {"reason": reason, "ended": runs.DONE})
        return {"reason": reason, "best": state["best"]}
    except (Broken, DockerError, ModelDead, SandboxDead) as e:
        run._write("state.json", state | {"reason": str(e) or type(e).__name__})
        active.pause()
        active.save({"round": state["round"]})
    except asyncio.CancelledError:
        if interrupted.is_set():
            active.pause()
            active.save({"round": state["round"]})
        run._write("state.json", state | {"ended": runs.CANCELLED})
        raise
    finally:
        try:
            # No await: once "paused" is saved, the runner cancels this job again
            agent.clean()
            _clean(run, package)
        except DockerError:                             # then there is nothing to remove either
            pass


async def _round(run: Run, package: Package, space: Workspace, test: Eval, agent: Agent, state: dict) -> dict:
    number, mine, began = state["round"] + 1, state["best"], time.monotonic()

    def row(commit, verdict, decision, work=None):
        return _row(number, 1, commit, verdict, decision, work.idea if work else "", work.tokens if work else 0,
                    time.monotonic() - began)
    archive = await asyncio.to_thread(space.pack, mine["commit"], run.folder / "agent-1" / "state.tar")
    try:
        work = await agent.work(archive, mine, run.rows, number)
    except TooLarge as e:
        return row(mine["commit"], Verdict(False, None, notes=str(e)), "discard")
    try:
        new = await asyncio.to_thread(space.take, work.archive, mine["commit"], run.info["base"],
                                      f"round {number}: {work.idea or 'no idea given'}"[:500])
    except TooLarge as e:
        return row(mine["commit"], Verdict(False, None, notes=str(e)), "discard", work)
    if new is None and work.failed:                     # would fail the same way in every round
        raise Broken(T("Der Agent bricht ab: {0}", f"{type(work.failed).__name__}: {work.failed}"))
    if new is None:
        return row(mine["commit"], Verdict(False, None, notes=T("nichts geändert")), "discard", work)
    await asyncio.to_thread(space.remember, new, number)
    await asyncio.to_thread(agent.freeze, True)
    verdict = await _measure(test, new)
    if verdict.crashed:                                 # its fault or that of the eval?
        again = await _measure(test, run.info["base"])
        if not again.passed:
            raise Broken(T("Das Eval ist kaputt, auch der Ausgangsstand besteht nicht mehr: {0}", again.notes))
        return row(new, verdict, "crash", work)
    verdict.notes = " ".join(x for x in (verdict.notes, work.notes) if x)
    better = verdict.passed and package.better(verdict.score, mine["score"])
    return row(new, verdict, "keep" if better else "discard", work)


async def _measure(test: Eval, commit: str) -> Verdict:
    """In a thread; when the run is cancelled, the container goes and the thread with it."""
    task = asyncio.ensure_future(asyncio.to_thread(test.measure, commit))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        await asyncio.to_thread(test.remove)
        await asyncio.wait({task}, timeout=20)
        raise
