"""`tb -m review`: checks a change against its state before, with agents that have to prove what they say.
Commits nothing and changes nothing in the project. Rules: docs/devdocs/tb_way/code_review/specs.md"""
import asyncio
import json
import logging
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from toolboxv2.tb_core.lang import T
from toolboxv2.tb_logger import get_logger

NAME = "review"
TITLE = "Code-Review"
TIMEOUT = 7200                                                  # for localUI; the review ends itself long before (S18)
OPTIONS = ("range", "full", "task", "model", "fast", "complex", "settings", "local", "project", "run", "fix", "reject")
LIMIT = {False: 600, True: 2400}                                # seconds for a whole run (S18)
AT_ONCE = 4                                                     # agents
SAVED = "code_review"                                           # namespace in tb_data


async def run(app, _, range: str = "", full: bool | None = None, task: str = "", model: str = "", fast: str = "",  # noqa: A002
              complex: str = "", settings: bool = False, local: bool = False, project: str = "", run: str = "",    # noqa: A002
              fix: str = "", reject: str = "", **unknown):
    """Prüft offene Änderungen oder Commits: Specs, Verlust, TB-Regeln, Sicherheit, Tests. Ändert nichts im Projekt."""
    from toolboxv2.mods.isaa.extras.review.states import ReviewError, Temp
    try:
        if unknown:
            raise ReviewError(T("Unbekannte Angabe: {0}. Es gibt: {1}", ", ".join(unknown), ", ".join(OPTIONS)))
        memory = Memory(app)
        if settings:
            return _settings(memory, fast, complex)
        if reject:
            return memory.reject(run, reject)
        models = _models(memory, model, fast, complex)
        logging.getLogger("httpx").setLevel(logging.WARNING)    # one line for every call into the sandbox
        Temp.sweep()
        temp = Temp()
        try:
            job = Job(temp, memory, models, full, local, _task(task))
            data = await (_fix(job, run, fix) if fix else _review(job, project, range))
        finally:
            await asyncio.to_thread(temp.remove)
        return data
    except (ReviewError, ValueError) as e:
        print(f"review: {e}", file=sys.stderr)
        raise Refused(str(e)) from None


class Refused(SystemExit):
    """Exit code 2 on the command line, the reason in localUI."""

    def __init__(self, reason: str):
        super().__init__(2)
        self.reason = reason

    def __str__(self):
        return self.reason


# -- what stays between the runs ------------------------------------------------------

class Memory:
    """Reports as files, small things in tb_data."""

    def __init__(self, app):
        from toolboxv2 import tb_data
        self.folder = Path(app.data_dir) / "review"
        self.store = tb_data.open_store(app.id).namespace(SAVED)

    def get(self, key: str, default):
        value = self.store.get_json(key)
        return default if value is None else value

    def new_run(self) -> tuple[int, Path]:
        self.folder.mkdir(parents=True, exist_ok=True)
        n = max((int(p.name) for p in self.folder.iterdir() if p.name.isdigit()), default=0)
        while True:
            n += 1
            try:
                (self.folder / str(n)).mkdir()
                return n, self.folder / str(n)
            except FileExistsError:                             # a second review at the same time
                continue

    def finding(self, run: str, name: str) -> tuple[dict, dict]:
        """(report, finding). Without a number: the last review that was no repair."""
        from toolboxv2.mods.isaa.extras.review.states import ReviewError
        numbers = [run] if run else sorted((p.name for p in self.folder.glob("[0-9]*")), key=int, reverse=True)
        for n in numbers:
            file = self.folder / str(n) / "bericht.json"
            if not str(n).isdigit() or not file.is_file():
                continue
            data = json.loads(file.read_text(encoding="utf-8"))
            if data.get("fix") and not run:
                continue
            found = next((f for f in data["findings"] if f["id"] == name.strip().upper()), None)
            if found:
                return data, found
            known = ", ".join(f["id"] for f in data["findings"]) or "-"
            raise ReviewError(T("Lauf {0} hat keinen Fund {1}. Es gibt: {2}", n, name, known))
        raise ReviewError(T("Lauf {0} gibt es nicht", run) if run else T("Es gibt noch keinen Lauf"))

    def reject(self, run: str, name: str) -> dict:
        data, found = self.finding(run, name)
        self.store.update_json(f"rejected/{_id(data['project'])}", lambda known: [*(known or []), found["key"]])
        said = T("{0} aus Lauf {1} wird nicht wieder gemeldet: {2}", found["id"], data["run"], found["effect"])
        print(said)
        from html import escape

        from toolboxv2.mods.isaa.extras.review.report import Outcome
        return Outcome({"rejected": found["id"], "run": data["run"]}, f"<p>{escape(said)}</p>")


def _id(text: str) -> str:
    import hashlib
    return hashlib.sha256(text.encode()).hexdigest()[:24]


def _settings(memory: Memory, fast: str, complex_: str) -> None:
    """Two questions, only here (S8). Whoever names the models is not asked, so it works in localUI too."""
    from toolboxv2.mods.isaa.base.bench.llm import check_model
    from toolboxv2.mods.isaa.extras.review.states import ReviewError
    if fast or complex_:
        new = {**memory.get("models", {}), **({"fast": fast} if fast else {}), **({"complex": complex_} if complex_ else {})}
        for given in filter(None, new.values()):
            check_model(given)
        memory.store.set_json("models", new)
        print(T("Gespeichert."))
        return
    if not sys.stdin.isatty():
        raise ReviewError(T("settings=true braucht ein Terminal oder fast= und complex= dazu"))
    now, new = memory.get("models", {}), {}
    print(T("Modelle für den Code-Review, anbieter/name. Leer: wie im Manifest."))
    for name in ("fast", "complex"):
        while True:
            print(f"{name} [{now.get(name) or T('wie Manifest')}]: ", end="", flush=True)
            given = sys.stdin.readline().strip()
            try:
                if given:
                    check_model(given)
                new[name] = given
                break
            except ValueError as e:
                print(e)
    memory.store.set_json("models", new)
    print(T("Gespeichert."))


def _models(memory: Memory, both: str, fast: str, complex_: str) -> str:
    """Call, then own settings, then manifest (S7). Checked before anything starts."""
    from toolboxv2.mods.IsaaLoop.agent import check_models, choose_models
    from toolboxv2.tb_manifest import get_manifest
    saved = {} if both else memory.get("models", {})
    isaa = get_manifest().isaa                                  # None: not in the manifest, then only $FASTMODEL and $COMPLEXMODEL
    given = [os.getenv(k) or (getattr(isaa.models, name) if isaa else "") for k, name in (("FASTMODEL", "fast"), ("COMPLEXMODEL", "complex"))]
    models = choose_models(both, fast or saved.get("fast", ""), complex_ or saved.get("complex", ""), ",".join(given) if all(given) else "")
    check_models(models)
    return models


def _task(given: str) -> str:
    return Path(given).read_text(encoding="utf-8", errors="replace") if given and os.path.isfile(given) else given


# -- one review ------------------------------------------------------------------------

@dataclass
class Job:
    """One call of the flow."""
    temp: object
    memory: Memory
    models: str
    full: bool | None
    local: bool
    task: str
    began: float = field(default_factory=time.monotonic)
    limit: float = LIMIT[True]
    open: list = field(default_factory=list)                    # what was not checked
    place: str = "docker"                                       # docker | local | none
    image: str = ""
    tokens: int = 0
    times: dict = field(default_factory=dict)                   # seconds from the start until each part was done

    def done(self, part: str) -> None:
        self.times[part] = round(time.monotonic() - self.began, 1)

    def left(self) -> float:
        return max(1.0, self.limit - (time.monotonic() - self.began))

    def unchecked(self, what: str, reason, blocks: bool = True) -> None:
        """blocks: the result is incomplete because of it."""
        self.open.append({"what": what, "reason": str(reason), "blocks": blocks})

    def at(self, role: str, old: Path, new: Path):
        from toolboxv2.mods.isaa.extras.review import places
        kind = {"docker": places.DockerPlace, "local": places.LocalPlace, "none": places.ReadPlace}[self.place]
        return kind(self.temp, role, self.image, old, new)

    async def talk(self, name: str, system: str, task: str, tools: list, place, seconds: float):
        """One agent in a fresh box."""
        from toolboxv2.mods.isaa.extras.review import agents
        name = f"review_{self.temp.id}_{name}"
        box = await asyncio.to_thread(place.box, name)
        try:
            talk = await agents.talk(name, agents.role(system, self.place != "none"), task, tools, place, box, self.models,
                                     min(seconds, self.left()))
            self.tokens += talk.tokens
            return talk
        finally:
            await asyncio.to_thread(box.close)


async def _review(job: Job, project: str, commits: str) -> dict:
    from toolboxv2 import tb_root_dir
    from toolboxv2.mods.isaa.extras.review import states
    root = states.project_root(project or tb_root_dir.parent)
    both = await asyncio.to_thread(states.export, root, job.temp.folder, commits)
    if both.unversioned:
        job.unchecked(T("Dateien, die nicht in Git sind"), ", ".join(both.unversioned), blocks=False)
    if not job.task:
        job.unchecked(T("Auftrag"), T("keiner angegeben"), blocks=False)
    await _prepare(job)
    data = await Review(job, root, both).run()
    return _finish(job, data)


async def _prepare(job: Job) -> None:
    """Where may something run? (S12-S14)"""
    from toolboxv2.mods.isaa.base.patch.sandbox_backend import (
        DockerLifecycle,
        sandbox_sdk_unavailable,
    )
    from toolboxv2.mods.isaa.extras.review import places
    from toolboxv2.mods.isaa.extras.review.states import ReviewError
    if job.local:
        job.place = "local"
        print(T("Achtung: kein Schutz. Der geprüfte Code und die Befehle der Agents laufen mit deinen Rechten."), flush=True)
        return
    reason = sandbox_sdk_unavailable()
    if not reason and not await asyncio.to_thread(DockerLifecycle("review").docker_available):
        reason = T("Docker läuft nicht")
    if not reason:
        try:
            job.image = await asyncio.to_thread(places.ensure_image, lambda text: print(text, flush=True))
            return
        except ReviewError as e:
            reason = str(e)
    job.place = "none"
    job.unchecked(T("Ausführung"), reason)


def _finish(job: Job, data: dict, patch: str = "") -> dict:
    """Write, show, return."""
    from toolboxv2.mods.isaa.base.bench.llm import split_models
    from toolboxv2.mods.isaa.extras.review import report
    number, folder = job.memory.new_run()
    fast, complex_ = split_models(job.models)
    if patch:
        file = folder / f"{data['fix']['finding']}.patch"
        file.write_bytes(patch.encode("utf-8", "surrogateescape"))
        data["fix"]["patch"] = str(file)
    status = "incomplete" if any(x["blocks"] for x in job.open) else "findings" if data["findings"] else "clean"
    data = report.clean({"run": number, "status": status, **data, "place": job.place, "task": job.task, "not_checked": job.open,
                         "models": {"fast": fast, "complex": complex_}, "seconds": round(time.monotonic() - job.began),
                         "times": job.times, "tokens": job.tokens})
    text = report.render(data)
    (folder / "bericht.md").write_text(text, encoding="utf-8")
    (folder / "bericht.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    print(text, flush=True)
    return report.Outcome({"status": status, "reliable": data["reliable"], "findings": len(data["findings"]),
                           "not_checked": len(job.open), "report": str(folder / "bericht.md")}, report.page(data, report.clean(patch)))


class Stopped(Exception):
    """The facts are enough to know that a repair is none."""


class Review:
    """old against new, from the facts to the findings."""

    def __init__(self, job: Job, root: Path, both, gate=None):
        from toolboxv2.mods.isaa.extras.review.agents import Reported
        from toolboxv2.mods.isaa.extras.review.states import History
        self.job, self.root, self.both, self.gate = job, root, both, gate
        self.old, self.new, self.files = both.old, both.new, both.files
        self.history = History(job.temp.folder)
        self.full, self.facts, self.red, self.judge, self.planter = False, {}, [], None, None
        self.seeds, self.why_none = [], ""
        self.got, self.first = Reported(), {}
        self.findings, self.discarded, self.known = [], [], 0

    async def run(self) -> dict:
        if self.files:
            await self._facts()
            await self._agents()
        return self._result()

    # -- facts ---------------------------------------------------------------------------
    async def _facts(self) -> None:
        from toolboxv2.mods.isaa.extras.review import facts
        from toolboxv2.mods.isaa.extras.review.proof import Judge
        from toolboxv2.utils.extras.code_analyzer.tb_analyze_diff import compare_folders
        job, old, new, files = self.job, self.old, self.new, self.files
        analyze = asyncio.create_task(asyncio.to_thread(compare_folders, old, new))
        try:
            self.facts = await asyncio.to_thread(facts.compare, old, new, files)
            why = await asyncio.to_thread(facts.needs_full, old, new, files, self.facts)
            self.full = bool(why) if job.full is None else job.full
            job.limit = LIMIT[self.full]
            print(T("Stufe: {0}", T("voll") if self.full else T("schnell")) + (f" ({why})" if why and job.full is None else ""), flush=True)
            areas = facts.areas(new, files)
            self.judge = Judge(None if job.place == "none" else job.at("program", old, new), old, new, files, areas, self.full, job.left() / 3)
            hiding = asyncio.create_task(self._hide()) if self.full else None
            try:
                self.facts["tests"] = await self._tests(areas)
                job.done("tests")
                if hiding:
                    await hiding
            finally:
                if hiding:
                    hiding.cancel()
        finally:
            await asyncio.wait({analyze})
        try:
            report = analyze.result().to_dict()
            for metric, state in report["metrics"].items():
                if state["status"] == "failed":
                    job.unchecked(f"tb analyze: {metric}", state["reason"])
            self.facts["analyze"] = report
        except Exception as e:                                  # the rest goes on (S26)
            get_logger().error("review: tb analyze broke off", exc_info=e)
            job.unchecked("tb analyze", f"{type(e).__name__}: {e}")
        if self.gate and (reason := self.gate(self.facts)):
            raise Stopped(reason)
        if self.full and not self.why_none:
            await self._examine_seeds()
        job.done("facts")

    async def _tests(self, areas: list[str]) -> dict:
        """Newly red ones, seen twice, the second time alone (S19)."""
        from toolboxv2.mods.isaa.extras.review.proof import run_only, run_tests
        job, judge = self.job, self.judge
        out = {"areas": areas, "tier": "fast + slow" if self.full else "fast", "new_red": [], "old_red": [], "problem": ""}
        if judge.program is None or not areas:
            out["problem"] = T("Docker läuft nicht") if judge.program is None else T("kein Testbereich gehört zu den Dateien")
            job.unchecked("Tests", out["problem"], blocks=judge.program is None)
            return out
        end = time.monotonic() + judge.seconds                  # for all of it together (S18)

        def left():
            return max(30, end - time.monotonic())

        def before(red):
            key = f"tests/{_id(json.dumps([self.both.base, sorted(red), self.full, job.place, job.image]))}"
            known = job.memory.get(key, None) if self.both.base else None
            if known is not None:
                return set(known)
            box = judge.program.box("old")
            run = run_only(box, "old", self.old, red, self.full, left())
            box.close()
            if run.problem:
                raise ReviewError(T("alter Stand: {0}", run.problem))
            if self.both.base:
                job.memory.store.set_json(key, sorted(run.red))
            return run.red

        def work():
            box = judge.program.box("new")
            run = run_tests(box, "new", areas, self.full, judge.seconds * 0.7)
            if run.problem:                                     # red so far still counts, "all green" does not
                out["problem"] = T("neuer Stand: {0}", run.problem)
                job.unchecked("Tests", out["problem"])
            else:
                judge.red_now = run.red
            old_red = before(run.red) if run.red else set()
            red = run.red - old_red
            if red:
                again = run_only(box, "new", self.new, red, self.full, left())
                if again.problem:
                    raise ReviewError(T("zweiter Lauf: {0}", again.problem))
                if moody := red - again.red:                    # the order decides, not surely the change
                    job.unchecked(T("Tests, die nur zusammen mit anderen rot sind"), ", ".join(sorted(moody)), blocks=False)
                red &= again.red
                red -= before(red) if red else set()            # alone in both states, so that nothing else differs
            box.close()
            self.red = [self._red(x, areas) for x in sorted(red)]
            out.update(new_red=sorted(red), old_red=sorted(old_red))

        from toolboxv2.mods.isaa.extras.review.states import ReviewError
        try:
            await asyncio.to_thread(work)
        except Exception as e:                                  # the rest goes on (S26)
            if not isinstance(e, ReviewError):
                get_logger().error("review: the tests broke off", exc_info=e)
            out["problem"] = str(e) or type(e).__name__
            job.unchecked("Tests", out["problem"])
        return out

    def _red(self, node: str, areas: list[str]) -> dict:
        from toolboxv2.mods.isaa.extras.review import facts, proof
        file, _, rest = node.partition("::")
        name = rest.replace("::", ".")
        bare = name.rsplit(".", 1)[-1].split("[")[0]
        return {"id": node, "name": name or file, "before": proof.exists(self.old, node), "file": file, "line": facts.tests_of(facts.read(self.new, file)).get(name, 1),
                "command": f"python -m toolboxv2 --test {' '.join(areas)} -- " + (f"-k {bare}" if bare else file)}

    # -- hidden errors --------------------------------------------------------------------
    async def _hide(self) -> None:
        """Agent C, while the facts are collected (S37, S38)."""
        from toolboxv2.mods.isaa.extras.review import agents, facts
        from toolboxv2.mods.isaa.extras.review.seeds import Planter
        code = [f for f in self.files if f.endswith((".py", ".js", ".ts", ".html")) and not facts.is_test(f) and (self.new / f).is_file()]
        if self.judge.program is None:
            self.why_none = T("ohne Ausführung nicht möglich")
        elif not code:
            self.why_none = T("kein Code geändert")
        else:
            self.planter = Planter(self.judge, facts.changed_lines(self.old, self.new, self.files))
            text = agents.brief(self.history.diff(self.old, self.new, code), code, {}, "", agents.documents(self.old, self.files))
            place = self.job.at("seeds", self.old, self.new)
            await self._safely(T("Versteckte Fehler"), self.job.talk("C", agents.ROLE_C, text, agents.tools_c(self.planter), place, self.job.limit / 5),
                               blocks=False)

    async def _examine_seeds(self) -> None:
        if not self.planter or not self.planter.seeds:
            self.why_none = T("es fand sich keine passende Stelle")
            return
        kept = await self._safely(T("Versteckte Fehler"), asyncio.to_thread(self.planter.survivors), blocks=False)
        if kept:
            self.seeds = kept
        else:
            self.why_none = T("die Tests haben kein Ergebnis") if kept is None else T("die vorhandenen Tests finden alle versteckten Fehler")

    async def _safely(self, what: str, work, blocks: bool = True):
        """One part may fail, the rest goes on (S26)."""
        from toolboxv2.mods.isaa.extras.review.agents import ModelFailed, Talk
        from toolboxv2.mods.isaa.extras.review.states import ReviewError
        try:
            out = await work
            if isinstance(out, Talk) and out.late:
                self.job.unchecked(what, T("Zeit war zu Ende, es zählt, was bis dahin da war"), blocks)
            return out
        except (ReviewError, ModelFailed) as e:
            self.job.unchecked(what, e, blocks)
        except Exception as e:
            get_logger().error(f"review: {what} broke off", exc_info=e)
            self.job.unchecked(what, f"{type(e).__name__}: {e}", blocks)
        return None

    # -- search and prove -------------------------------------------------------------------
    async def _agents(self) -> None:
        from toolboxv2.mods.isaa.extras.review import agents, facts, report
        from toolboxv2.mods.isaa.extras.review.seeds import copy_with
        missing = facts.missing_imports(self.new, self.files, self.both.unversioned)
        self.findings = report.from_facts(self.facts, self.red, missing)
        shown = await asyncio.to_thread(copy_with, self.seeds, self.new, self.job.temp.folder / "shown") if self.seeds else self.new
        self.place_a, self.place_b = self.job.at("search", self.old, shown), self.job.at("prove", self.old, self.new)
        files = sorted({*self.files, *(s.file for s in self.seeds)})
        sheet = {**self.facts, "analyze": (self.facts.get("analyze") or {}).get("issues", [])}
        self.brief = agents.brief(self.history.diff(self.old, shown, files), files, sheet, self.job.task,
                                  agents.documents(self.old, files))
        loop, self.checks, self.slots = asyncio.get_running_loop(), {}, asyncio.Semaphore(AT_ONCE)
        self.got.new = lambda s: loop.call_soon_threadsafe(self._suspected, s)
        parts = self._parts(files)
        await self._search([(f"A{n}", p, "") for n, p in enumerate(parts, 1)])
        self.first = {"found": sum(s.found for s in self.seeds)}
        self.job.done("search")
        if kinds := sorted({s.kind for s in self.seeds if not s.found}):
            await self._search([("again", [], " or ".join(kinds))])

    def _parts(self, files: list[str]) -> list[list[str]]:
        """Up to four searchers, whole parts of the project, about the same size. [[]]: one for everything."""
        from toolboxv2.mods.isaa.extras.review import facts
        homes: dict[str, list[str]] = {}
        for f in files:
            homes.setdefault(facts.component(f), []).append(f)
        size = {h: facts.changed_lines(self.old, self.new, fs) for h, fs in homes.items()}
        many = min(AT_ONCE, len(homes), 1 + sum(size.values()) // facts.MANY_LINES) if self.full else 1
        if many < 2:
            return [[]]
        parts = [[] for _ in homes][:many]
        weight = [0] * many
        for h in sorted(homes, key=size.get, reverse=True):
            n = weight.index(min(weight))
            parts[n] += homes[h]
            weight[n] += size[h] + 1
        return parts

    async def _search(self, searchers: list[tuple[str, list[str], str]]) -> None:
        from toolboxv2.mods.isaa.extras.review import agents
        seconds = self.job.left() * 0.6
        await asyncio.gather(*(self._safely(T("Suche"), self.job.talk(
            name, agents.ROLE_A, agents.task_a(self.brief, focus, only), agents.tools_a(self.got), self.place_a, seconds))
            for name, focus, only in searchers))
        await asyncio.sleep(0)                                  # the last suspicion is just coming in
        while waiting := [t for t in self.checks.values() if not t.done()]:
            await asyncio.wait(waiting)

    def _suspected(self, s) -> None:
        """Checked at once, while the search goes on. A hidden error counts, and its place is looked at (S42)."""
        from toolboxv2.mods.isaa.extras.review.agents import Suspicion
        from toolboxv2.mods.isaa.extras.review.seeds import clean_line, meant
        line = clean_line(self.seeds, s.file, s.line)
        seed = meant(self.seeds, s.file, line)
        if seed:
            seed.found = True
            one = Suspicion(s.file, line, s.kind, "", blind=True)
        else:
            one = Suspicion(s.file, line, s.kind, s.effect, s.reason)
        key = (one.file, one.line, one.kind)
        if key not in self.checks:
            self.checks[key] = asyncio.create_task(self._prove(len(self.checks) + 1, one))

    async def _prove(self, number: int, s) -> None:
        """Agent B: a conversation of its own, the clean state, not a word of what A thinks (S31)."""
        from toolboxv2.mods.isaa.extras.review import agents, facts, report
        async with self.slots:
            verdict = agents.Verdict()
            if self.job.left() <= 1:
                self.job.unchecked(f"{s.file}:{s.line}", T("Zeit war zu Ende"))
                return
            diff = self.history.diff(self.old, self.new, [s.file]) if s.file in self.files else ""
            done = await self._safely(T("Beweis für {0}", f"{s.file}:{s.line}"), self.job.talk(
                f"B{number}", agents.ROLE_B, agents.task_b(s, diff, agents.documents(self.old, [s.file])),
                agents.tools_b(self.judge, verdict, s.blind), self.place_b, self.job.limit / 4))
        if verdict.level in ("proven", "reasoned"):
            where = s.file if facts.text(self.new, s.file) or s.file in self.files else ""
            if where:
                self.findings.append(report.finding(s.kind, where, s.line, verdict.effect if s.blind else s.effect, verdict.proof,
                                                    verdict.suggestion, verdict.level, **({"command": verdict.command} if verdict.command else {})))
                return
            verdict.why = "no such file"
        if verdict.level == "old":
            self.known += 1
        elif done:
            self.discarded.append({"file": s.file, "line": s.line, "kind": s.kind, "effect": s.effect, "why": verdict.why or "no proof"})

    # -- result -------------------------------------------------------------------------------
    def _result(self) -> dict:
        from toolboxv2.mods.isaa.extras.review import report
        from toolboxv2.mods.isaa.extras.review.proof import key
        memory = self.job.memory
        rejected = set(memory.get(f"rejected/{_id(str(self.root))}", []))
        findings = []
        for f in self.findings:
            f["key"] = _id(json.dumps([f["kind"], f["file"], f["names"]])) if "names" in f else key(f["kind"], f["file"], f["line"], self.new)
            if f["key"] not in rejected:
                findings.append(f)
        planted, found = len(self.seeds), sum(s.found for s in self.seeds)
        rate = memory.get("rate", {"planted": 0, "found": 0})
        if planted:
            first = self.first.get("found", 0)
            memory.store.update_json("rate", lambda r: {"planted": (r or rate)["planted"] + planted, "found": (r or rate)["found"] + first})
            rate = memory.get("rate", rate)
        elif self.files:
            self.job.unchecked(T("Prüfer"), self.why_none or T("nur in der Stufe voll"), blocks=False)
        rules = dict(self.got.rules)
        if self.seeds and not any(f["kind"] == "spec" for f in findings):       # it was a hidden error that broke it
            rules = {k: "unclear" if v == "violated" else v for k, v in rules.items()}
        return {"project": str(self.root), "reliable": found == planted if planted else None, "files": self.files, "full": self.full,
                "findings": report.ordered(findings), "discarded": self.discarded, "old": self.known, "facts": self.facts,
                "seeds": {"planted": planted, "found": found}, "rate": rate, "spec_rules": rules}


# -- repair ---------------------------------------------------------------------------------

async def _fix(job: Job, run_: str, name: str) -> dict:
    """One finding -> a patch, worked out in a copy, and that patch through the review again (S47-S50, S56)."""
    from toolboxv2.mods.isaa.extras.review import agents, facts, states
    before, finding = job.memory.finding(run_, name)
    root = states.project_root(before["project"])
    both = await asyncio.to_thread(states.export, root, job.temp.folder)
    await _prepare(job)
    if job.place == "none":
        raise states.ReviewError(T("Beheben geht nur mit Docker oder mit local=true: {0}", job.open[-1]["reason"]))
    print(T("Behebe {0}: {1}", finding["id"], finding["effect"]), flush=True)
    job.task = job.task or before.get("task", "")
    now, said, history = both.new, [], states.History(job.temp.folder)
    file = finding["file"]
    text = agents.task_fix(finding, history.diff(both.old, now, [file]), agents.documents(now, [file]),
                           *facts.around(now, file), job.task)
    place = job.at("fix", both.old, now)
    label = f"review_{job.temp.id}_fix"
    box = await asyncio.to_thread(place.box, label)
    fixed = job.temp.folder / "fixed"
    try:
        talk = await agents.talk(label, agents.ROLE_FIX, text, agents.tools_fix(said), place, box, job.models, LIMIT[False])
        job.tokens += talk.tokens
        await asyncio.to_thread(box.fetch, "new", fixed)
    except agents.ModelFailed as e:
        raise states.ReviewError(e) from None
    finally:
        await asyncio.to_thread(box.close)
    states.drop_ignored(root, fixed, facts.differing(now, fixed))
    files = facts.differing(now, fixed)
    after = states.States(now, fixed, "", [], files)
    review = Review(job, root, after)
    job.began = time.monotonic()                                # the review of the patch has its own time
    fix = {"finding": finding["id"], "run": before["run"], "patch": "", "said": said[-1] if said else talk.answer, "verdict": "failed", "reason": ""}

    def gate(found):
        return T("Der Patch macht Tests rot: {0}", ", ".join(x["name"] for x in review.red)) if review.red else ""
    review.gate = gate
    fix["reason"] = await asyncio.to_thread(_not_repaired, job, finding, both.old, now, fixed, files, review)
    if not fix["reason"]:
        try:
            data = await review.run()
            unsure = any(x["blocks"] for x in job.open) or data["reliable"] is False
            fix["verdict"] = "broken" if data["findings"] else "unsure" if unsure else "ok"
            return _finish(job, {**data, "fix": fix}, history.patch(now, fixed, files))
        except Stopped as e:
            fix["reason"] = str(e)
    job.open = [x for x in job.open if x["blocks"]]
    job.unchecked(T("Patch"), T("nicht behoben"))
    review.findings = []
    return _finish(job, {**review._result(), "files": files, "fix": fix})


def _not_repaired(job: Job, finding: dict, old: Path, now: Path, fixed: Path, files: list[str], review: Review) -> str:
    """Why this is no repair, "" if it is one (S48, S49). What cannot be checked makes the patch unsure."""
    from toolboxv2.mods.isaa.extras.review import facts
    if not files:
        return T("es wurde nichts geändert")
    step = facts.compare(now, fixed, files)
    touched = [x["name"] for x in (*step["weakened"], *(x for x in step["lost"] if x["kind"] == "test"))]
    touched += [f for f in files if facts.is_test(f) and not f.endswith(".py") and (now / f).is_file()]
    if touched:
        return T("ein bestehender Test wurde geändert: {0}", ", ".join(touched))
    if command := finding.get("command"):
        box = job.at("check", old, fixed).box("check")
        try:
            code, out = box.run(command, "new", 600)
        finally:
            box.close()
        if code:
            return T("der Beweisbefehl zeigt den Fehler noch: {0}", facts.redact(out.strip()[-300:]) or f"Exit {code}")
    elif "names" in finding:
        kind, *names = finding["names"]
        left = {(x["kind"], x["name"]) for group in facts.compare(old, fixed).values() for x in group if x["file"] == finding["file"]}
        if still := [n for n in names if (kind, n) in left]:
            return T("immer noch da: {0}", ", ".join(still))
    else:
        job.unchecked(T("Behoben?"), T("Für diesen Fund gibt es keinen Beweisbefehl, bitte selbst ansehen"))
    if not any(facts.is_test(f) for f in files):
        job.unchecked(T("Neuer Test"), T("Der Patch enthält keinen"))
    return ""
