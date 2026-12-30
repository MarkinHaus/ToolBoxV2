"""The manager of the runs: rounds, keep or discard, pause, crash and going on (specs §7, §8).

A run is a folder `data_root()/isaa_loop/runs/<id>`: run.json (what was started), state.json (the last finished
round), results.jsonl, exchange.jsonl, package/, repo/. tb_web.runs executes it and carries pause, stop and progress."""
import asyncio
import copy
import errno
import json
import os
import random
import shutil
import signal
import tarfile
import threading
import time
import uuid
from contextlib import contextmanager, suppress
from datetime import datetime
from pathlib import Path

from toolboxv2.tb_core.lang import T
from toolboxv2.mods.isaa.base.bench.core import write_atomic
from toolboxv2.tb_web import runs

from .agent import Agent, ModelDead, SandboxDead, check_models, forget
from .evalrun import DockerError, Eval, Verdict, alive, docker, image, processors, sandbox_image
from .package import PackageError, Package, load
from .source import SourceError, Workspace

JOB = "isaa_loop"
SUSPICIOUS = 3                                          # so many states in a row that do not pass: look at the start again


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


def mine(folder: Path, container: str = "", agent: str = "") -> None:
    """This process works in the folder. When it dies without cleaning up, sweep() does it."""
    import psutil
    write_atomic(folder / "owner.json", json.dumps({"pid": os.getpid(), "created": psutil.Process().create_time(),
                                                    "container": container, "agent": agent}))


@contextmanager
def alone(place: Path, name):
    """Only one process at a time talks about a package. `place`: the lock file, `name`: for the message.
    The system holds the lock, so it is free as soon as the process is gone, however it ended."""
    with place.open("a+b") as f:
        try:
            if os.name == "nt":
                import msvcrt
                f.seek(1 << 20)                         # behind the content, others have to read that
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            who = place.read_text(encoding="utf-8")
            raise LoopError(T("An {0} arbeitet schon ein anderes Gespräch, Prozess {1}", name, who or "?")) from None
        f.truncate(0)
        f.write(str(os.getpid()).encode())
        f.flush()
        yield                                           # closing the file gives the lock back


def sweep() -> None:
    """Remove what killed processes left of first measurements and self tests. Runs that exist are never touched."""
    for folder in [*root().glob("*/"), *(root().parent / "drafts").glob("*/")]:
        if (folder / "run.json").exists():
            continue
        try:
            who = json.loads((folder / "owner.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            # isaa writes something down after the end of a talk and creates the folder again
            with suppress(OSError):                     # gone meanwhile
                if folder.name.startswith("new-") and time.time() - folder.stat().st_mtime > 24 * 3600:
                    shutil.rmtree(folder, ignore_errors=True)
            continue
        if not _alive(who):
            if who["container"]:
                docker("rm", "-f", who["container"])
            if who["agent"]:
                forget(who["agent"])
            shutil.rmtree(folder, ignore_errors=True)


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
        check_models(model)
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
        cpus, most = package.limits.cpus, processors()
        if cpus and most and cpus > most:
            out.append(T("limits.cpus: {0} ist mehr als docker hat ({1})", f"{cpus:g}", most))
        image(package)
        sandbox_image()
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
        return load(self.folder / "package", project=False)     # the run has its own copy of the project

    @property
    def state(self) -> dict:
        state = json.loads((self.folder / "state.json").read_text(encoding="utf-8"))
        return state if "agents" in state else state | _alone(state["best"])            # started before there were several

    def _write(self, name: str, data: dict) -> None:
        write_atomic(self.folder / name, json.dumps(data, ensure_ascii=False, indent=1))

    @property
    def rows(self) -> list[dict]:
        return self.finished("results.jsonl")

    def finished(self, name: str) -> list[dict]:
        """The lines of the finished rounds. One behind the state belongs to a round that a crash cut off."""
        last, out = self.state["round"], []
        file = self.folder / name
        for line in file.read_text(encoding="utf-8").splitlines() if file.exists() else []:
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
            return state["ended"] or "unterbrochen"
        return job.status

    def summary(self) -> dict:
        s, p = self.state, self.info["stop"]
        job = self.job
        reason = s["reason"] or (job.error if job and job.status == runs.FAILED else "")
        return {"id": self.id, "folder": str(self.folder), "state": self.status, "reason": reason, "round": s["round"],
                "rounds": p.get("rounds"), "best": s["best"], "base": s["base"], "tokens": s["tokens"],
                "agents": [{k: a[k] for k in ("agent", "round", "score", "commit")} for a in s["agents"]],
                "model": self.info["model"], "source": self.info["source"], "created": self.info["created"]}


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


def _alone(start: dict, count: int = 1) -> dict:
    """Every agent begins with the same state. idle: rounds without an own improvement; sure: measured twice."""
    return {"agents": [{**start, "agent": n, "idea": "", "idle": 0, "sure": False} for n in range(1, count + 1)], "shared": ""}


def _lines(rows: list[dict]) -> str:
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


# -- start and go on ------------------------------------------------------------------
def _adjust(folder: Path, rounds: int | None, minutes: float | None) -> None:
    """Other limits for the package of a run; the one of the user stays as it is."""
    import yaml
    file = folder / "env.yaml"
    before = file.read_text(encoding="utf-8")
    env = yaml.safe_load(before)
    if rounds is not None:
        env["stop"]["rounds"] = rounds
    if minutes is not None:
        env["time"]["round_min"] = minutes
    file.write_text(yaml.safe_dump(env, allow_unicode=True, sort_keys=False), encoding="utf-8")
    try:
        load(folder, project=False)
    except PackageError:
        file.write_text(before, encoding="utf-8")
        raise


def _more(run: Run, rounds: int | None, minutes: float | None, model: str | None) -> None:
    """Go on with other limits or models, also when the run came to its end."""
    state = run.state
    if rounds is not None and rounds <= state["round"]:
        raise LoopError(T("{0} Runden sind schon gelaufen. Gib mit --rounds an, wie viele es insgesamt werden sollen", state["round"]))
    if state["ended"] == runs.CANCELLED or run.status == runs.CANCELLED:
        raise LoopError(T("{0} ist beendet", run.id))
    if model:
        try:
            check_models(model)
        except ValueError as e:
            raise LoopError(str(e)) from None
    env = run.folder / "package/env.yaml"
    before = env.read_text(encoding="utf-8")
    _adjust(run.folder / "package", rounds, minutes)
    if rounds is not None:                              # wanted: so many rounds more, improvement or not
        state["idle"] = 0
    if state["ended"]:
        if reason := _over(run.package, state):
            env.write_text(before, encoding="utf-8")
            raise LoopError(T("{0} bleibt beendet, die Grenze {1} ist erreicht", run.id, reason))
        run.info["job"] = ""                            # the old one is done, it gets a new one
    run.info["stop"] = run.package.stop.model_dump(exclude_none=True)
    run.info["model"] = model or run.info["model"]
    run._write("run.json", run.info)
    run._write("state.json", state | {"ended": "", "reason": ""})


def create(folder, model: str, with_changes: bool | None = None, rounds: int | None = None, minutes: float | None = None) -> Run:
    """Copy the package, take the source, measure where it starts. Blocks as long as the eval takes."""
    package = load(folder)
    if problems := missing(package, model):
        raise LoopError("\n".join(problems))
    id_ = f"{package.name}-{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:4]}"
    target = root() / id_
    sweep()
    target.mkdir(parents=True)
    mine(target, f"tb-loop-{id_}-eval")
    try:
        own = target / "package"
        shutil.copytree(package.folder, own)
        if package.source.path is not None:             # relative to the package the user has
            import yaml
            env = yaml.safe_load((own / "env.yaml").read_text(encoding="utf-8"))
            env["source"]["path"] = str(package.root)
            (own / "env.yaml").write_text(yaml.safe_dump(env, allow_unicode=True, sort_keys=False), encoding="utf-8")
        start = package.root
        _adjust(own, rounds, minutes)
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
        state = {"round": 0, "best": best, "base": best, "tokens": 0, "seconds": 0.0, "idle": 0, "reason": "", "ended": "",
                 **_alone(best, package.mode.agents)}
        row = _row(0, 0, commits["base"], verdict, "base", "", 0, time.monotonic() - began)
        (target / "results.jsonl").write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
        write_atomic(target / "state.json", json.dumps(state))
        write_atomic(target / "run.json", json.dumps(run))          # last: from here on the run exists
    except BaseException:
        shutil.rmtree(target, ignore_errors=True)
        raise
    return Run(id_)


def begin(run: Run, rounds: int | None = None, minutes: float | None = None, model: str | None = None) -> runs.Run:
    """Let this process work on the run, also after a pause or a crash. A Runner has to be started for it.
    rounds: how many there will be in total, with it a run that is done goes on; minutes: the time of a round;
    model: other ones, see choose_models"""
    with _claim(run):
        if (rounds or minutes or model) and not run.working:
            _more(run, rounds, minutes, model)
        return _begin(run)


@contextmanager
def _claim(run: Run):
    """Two processes at the same moment: only one of them may look and sign in."""
    door = run.folder / "claim"
    if door.exists() and time.time() - door.stat().st_mtime > 30:       # left behind by a crash
        door.rmdir()
    try:
        door.mkdir()
    except FileExistsError:
        raise LoopError(T("{0} läuft schon", run.id)) from None
    try:
        yield
    finally:
        door.rmdir()


def _begin(run: Run) -> runs.Run:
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
    for agent in _agents(run, package):
        agent.clean()


def _agents(run: Run, package: Package) -> list[Agent]:
    return [Agent(run.folder / f"agent-{n}", package, run.id, run.info["model"], n)
            for n in range(1, package.mode.agents + 1)]


interrupted = threading.Event()                         # Ctrl+C: put the round away and pause


def on_signals(handler) -> None:
    """Ctrl+C, a request to end and a closed terminal all mean the same. nohup keeps its meaning."""
    for name in ("SIGINT", "SIGBREAK", "SIGTERM", "SIGHUP"):            # SIGBREAK: Windows, from the web UI
        if (number := getattr(signal, name, None)) and (name != "SIGHUP" or signal.getsignal(number) != signal.SIG_IGN):
            signal.signal(number, handler)


def _full(e: Exception) -> bool:
    """Is it the disk? git does not always give the reason."""
    return any(os.strerror(n) in str(e) for n in (errno.ENOSPC, errno.EDQUOT, errno.EIO)) \
        or shutil.disk_usage(root()).free < 1024 ** 2


async def _job(active, id: str) -> dict:
    run = Run(id)
    package, state = run.package, run.state
    space = Workspace(run.folder, package)
    test = Eval(run.folder, package, space, run.id, run.info["base"])
    agents = _agents(run, package)
    space.unlock()
    for agent in agents:
        agent.folder.mkdir(exist_ok=True)
    for name in ("results.jsonl", "exchange.jsonl"):    # without the lines of a round that was cut off
        write_atomic(run.folder / name, _lines(run.finished(name)))
    if state["reason"]:
        state["reason"] = ""
        run._write("state.json", state)
    try:
        await asyncio.to_thread(_clean, run, package)   # what a crash left behind
        while not (reason := _over(package, state)):
            active.progress(min(1.0, state["round"] / (package.stop.rounds or state["round"] + 1)),
                            T("Runde {0}", state["round"] + 1))
            state, rows, exchange = await _round(run, package, space, test, agents, state)
            for name, new in (("results.jsonl", rows), ("exchange.jsonl", exchange)):
                with (run.folder / name).open("a", encoding="utf-8") as f:
                    f.write(_lines(new))
            run._write("state.json", state)
            active.save({"round": state["round"]})      # ends here if somebody asked for a pause
        run._write("state.json", state | {"reason": reason, "ended": runs.DONE})
        return {"reason": reason, "best": state["best"]}
    except Exception as e:
        if not isinstance(e, (Broken, DockerError, ModelDead, SandboxDead)) and not _full(e):
            raise
        run._write("state.json", run.state | {"reason": str(e) or type(e).__name__})
        active.pause()
        active.save({"round": state["round"]})
    except asyncio.CancelledError:
        if interrupted.is_set():
            active.pause()
            active.save({"round": state["round"]})
        run._write("state.json", run.state | {"ended": runs.CANCELLED})
        raise
    finally:
        try:
            # No await: once "paused" is saved, the runner cancels this job again
            for agent in agents:
                agent.clean()
            test.remove()
        except DockerError:                             # then there is nothing to remove either
            pass


def _best(package: Package, base: dict, agents: list[dict]) -> dict:
    """The best state of all; of equal ones the one that was first there."""
    sign = -1 if package.score.direction == "max" else 1
    top = min([base, *agents], key=lambda a: (sign * a["score"], a["round"], a["agent"]))
    return {k: top[k] for k in ("round", "agent", "score", "commit")}


async def _round(run: Run, package: Package, space: Workspace, test: Eval, agents: list[Agent], state: dict):
    """-> (state afterwards, lines for results.jsonl, lines for exchange.jsonl). `state` itself stays as it was:
    a round that breaks off counts for nobody."""
    state, began = copy.deepcopy(state), time.monotonic()
    number, rows = state["round"] + 1, run.rows
    to = await _exchange(package, space, test, state, number)
    peer = state["agents"][state["best"]["agent"] - 1] if to else None
    exchange = [{"round": number, "from": peer["agent"], "to": to, "commit": peer["commit"], "score": peer["score"]}] if to else []

    async def one(agent: Agent, mine: dict):
        start, given = time.monotonic(), peer if mine["agent"] in to else None
        archive = await asyncio.to_thread(space.pack, mine["commit"], agent.folder / "state.tar", given and given["commit"])
        work = await agent.work(archive, mine, [r for r in rows if r["agent"] == mine["agent"]], number, given)
        return work, time.monotonic() - start
    works = await _all([one(*x) for x in zip(agents, state["agents"])])
    for agent in agents:
        await asyncio.to_thread(agent.freeze, True)
    known = {space.same(a["commit"]): dict(a) for a in state["agents"] if a["commit"] != run.info["base"]}
    out = []
    for mine, (work, seconds) in zip(state["agents"], works):
        start = time.monotonic()
        row = await _judge(run, package, space, test, mine, known, number, work)
        row["seconds"] = round(seconds + time.monotonic() - start, 1)
        out.append(row)
        mine["idle"] += 1
        if row["decision"] in ("keep", "adopted"):
            other = known.get(space.same(row["commit"])) if row["decision"] == "adopted" else None
            before = {k: mine[k] for k in ("round", "score", "commit", "idea", "idle", "sure")}
            mine.update(round=number, score=row["score"], commit=row["commit"], idea=other["idea"] if other else row["idea"],
                        sure=bool(other and other["sure"]), before=before)
            if not other:
                mine["idle"] = 0
    best = _best(package, state["base"], state["agents"])
    better = package.better(best["score"], state["best"]["score"])
    if better:
        state["best"] = best
    state.update(round=number, tokens=state["tokens"] + sum(r["tokens"] for r in out),
                 seconds=state["seconds"] + time.monotonic() - began, idle=0 if better else state["idle"] + 1)
    return state, out, exchange


async def _all(jobs) -> list:
    """All at the same time; when one fails, the others end before it goes on."""
    tasks = [asyncio.ensure_future(j) for j in jobs]
    try:
        return await asyncio.gather(*tasks)
    except BaseException:
        for t in tasks:
            t.cancel()
        await asyncio.wait(tasks, timeout=60)
        raise


async def _exchange(package: Package, space: Workspace, test: Eval, state: dict, number: int) -> list[int]:
    """Who gets the best state in this round (S29-S31). It is measured once more before; the worse value counts."""
    count, share = package.mode.agents, package.mode.share
    if count == 1 or share == "none" or number < 2 or (count == 2 and number % 2 == 0):
        return []
    while True:
        best = state["best"]
        if not best["agent"] or best["commit"] == state["shared"]:
            return []
        same = space.same(best["commit"])
        others = [a for a in state["agents"] if space.same(a["commit"]) != same]
        if not others:
            return []
        owner = state["agents"][best["agent"] - 1]
        if owner["sure"]:
            break
        verdict = await _measured(test, best["commit"])
        before = owner["before"]
        if not verdict.passed or not package.better(verdict.score, (before or state["base"])["score"]):
            # It was luck: back to the state before, or to the start if that one was luck too
            back = before or {**{k: state["base"][k] for k in ("round", "score", "commit")}, "idea": "", "sure": True}
            owner.update({"sure": False, **back}, before=None)
        else:
            worse = min if package.score.direction == "max" else max
            owner.update(score=worse(owner["score"], verdict.score), sure=True)
        state["best"] = _best(package, state["base"], state["agents"])
    chance = random.Random(f"{package.seed}-{number}")
    others.sort(key=lambda a: (-a["idle"], chance.random()))
    state["shared"] = best["commit"]
    return sorted(a["agent"] for a in (others if share == "all" else others[:count // 2]))


async def _judge(run: Run, package: Package, space: Workspace, test: Eval, mine: dict, known: dict, number: int, work) -> dict:
    """Take what one agent handed in and measure it. -> its line for results.jsonl"""
    many = package.mode.agents > 1

    def row(commit, verdict, decision):
        return _row(number, mine["agent"], commit, verdict, decision, work.idea, work.tokens, 0)
    if work.archive is None:
        return row(mine["commit"], Verdict(False, None, notes=work.notes), "discard")
    who = f"round {number}, agent {mine['agent']}" if many else f"round {number}"
    try:
        new = await asyncio.to_thread(space.take, work.archive, mine["commit"], run.info["base"],
                                      f"{who}: {work.idea or 'no idea given'}"[:500])
    except (SourceError, tarfile.TarError, KeyError, FileExistsError, NotADirectoryError, IsADirectoryError, shutil.Error) as e:
        # Files that no project can have. Anything else that git reports is not the fault of the agent
        if type(e) is SourceError and "invalid path" not in str(e):
            raise
        if _full(e):
            raise Broken(str(e)) from None
        return row(mine["commit"], Verdict(False, None, notes=f"{type(e).__name__}: {e}"), "discard")
    if new is None and work.failed:                     # would fail the same way in every round
        raise Broken(T("Der Agent bricht ab: {0}", f"{type(work.failed).__name__}: {work.failed}"))
    if space.left_out:
        shown = ", ".join(space.left_out[:3]) + (" …" if len(space.left_out) > 3 else "")
        work.notes = " ".join(x for x in (work.notes, T("Von Git ignoriert, zählt nicht: {0}.", shown)) if x)
    if new is None:
        return row(mine["commit"], Verdict(False, None, notes=" ".join(x for x in (T("nichts geändert"), work.notes) if x)), "discard")
    if other := known.get(space.same(new)):             # taken over as it is: already measured
        better = package.better(other["score"], mine["score"])
        return row(other["commit"], Verdict(True, other["score"], notes=work.notes), "adopted" if better else "discard")
    await asyncio.to_thread(space.remember, new, f"{number}-{mine['agent']}" if many else number)
    verdict = await _measured(test, new)
    verdict.notes = " ".join(x for x in (verdict.notes, work.notes) if x)
    if verdict.crashed:
        return row(new, verdict, "crash")
    better = verdict.passed and package.better(verdict.score, mine["score"])
    return row(new, verdict, "keep" if better else "discard")


async def _measured(test: Eval, commit: str) -> Verdict:
    """Without a result, or failed again and again: its fault or that of the eval?"""
    verdict = await _measure(test, commit)
    test.failed = 0 if verdict.passed else test.failed + 1
    if verdict.crashed or test.failed == SUSPICIOUS:
        test.failed = 0
        again = await _measure(test, test.base)
        if not again.passed:
            raise Broken(T("Das Eval ist kaputt, auch der Ausgangsstand besteht nicht mehr: {0}", again.notes))
    return verdict


async def _measure(test: Eval, commit: str) -> Verdict:
    """In a thread; when the run is cancelled, the container goes and the thread with it."""
    task = asyncio.ensure_future(asyncio.to_thread(test.measure, commit))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        await asyncio.to_thread(test.remove)
        await asyncio.wait({task}, timeout=20)
        raise
