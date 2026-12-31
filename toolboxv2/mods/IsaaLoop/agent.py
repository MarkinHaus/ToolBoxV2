"""One round of one agent: its state into the sandbox, let it work, fetch the result (specs §6)."""
import asyncio
import json
import os
import shutil
import time
import uuid
from concurrent.futures import Future, wait
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from functools import partial, wraps
from pathlib import Path

from toolboxv2.tb_core.lang import T
from toolboxv2.tb_logger import get_logger

from .evalrun import docker
from .package import Package
from .source import MAX_BYTES, PEERS, TooLarge

BUILT_IN = ["sandbox_shell", "sandbox_edit", "sandbox_view", "sandbox_code", "sandbox_browser"]
HINT_AT = 0.8
EVAL_CHARS = 20_000                                     # of eval.py in the prompt
SHOWN = 2000                                            # characters of a call that the log keeps
ABOUT = ("path", "command", "code", "query", "text", "pattern", "method", "area", "idea")     # the first of these says what a call is about
PICTURES = 30                                           # per round
HELPERS = 4                                             # at the same time, they share one container
GIVE_UP_S = 3600                                        # that long the provider may fail before the run pauses
DEAD = {401, 402, 403, 404}                             # waiting does not help
IMAGES = (b"\x89PNG", b"\xff\xd8\xff", b"GIF8", b"RIFF")

ROLE = """You improve one project in a loop. Each round you get your best state so far in your sandbox, make ONE \
well-founded change and submit it. A fixed evaluation that you cannot change then decides: better is kept, \
everything else is thrown away. You work alone, nobody answers questions."""

ROLE_LEAD = ROLE.replace("You work alone, nobody answers questions.", "Helpers can do parts of it for you. No human answers questions.")
ROLE_HELPER = """You do one part of the work of another agent that improves a project in a sandbox. Do exactly your part. \
Nobody answers questions; your last answer is all that the other agent gets to see."""


class ModelDead(RuntimeError):
    """The provider refuses or stays away. Says nothing about the work of the agent."""


class SandboxDead(RuntimeError):
    pass


@dataclass
class Work:
    archive: Path | None                                # None: too large, notes say so
    idea: str
    tokens: int
    notes: str = ""
    failed: BaseException | None = None                 # the agent broke off; what it did so far still counts


class Clock:
    """Working time: waiting for the provider does not count."""

    def __init__(self):
        self.restart()

    def restart(self) -> None:
        self.start = self.ran = time.monotonic()        # ran: since then it runs again
        self.waited, self.since = 0.0, None
        self.answers = 0                                # how often a model answered

    @property
    def used(self) -> float:
        now = time.monotonic()
        return now - self.start - self.waited - (now - self.since if self.since else 0)

    def pause(self, since: float) -> None:
        self.since = self.since or max(since, self.ran)

    def go(self) -> None:
        if self.since:
            self.ran = time.monotonic()
            self.waited, self.since = self.waited + self.ran - self.since, None


def choose_models(both: str = "", fast: str = "", complex_: str = "", now: str = "") -> str:
    """What the user gave -> "model", or "fast,complex" when they differ. A FlowAgent works with both and decides itself
    which one does what. now: those of a run that is there already, otherwise $FASTMODEL and $COMPLEXMODEL count."""
    from toolboxv2.mods.isaa.base.bench.llm import join_models, split_models
    known = split_models(both or now) if both or now else (os.getenv("FASTMODEL", ""), os.getenv("COMPLEXMODEL", ""))
    fast, complex_ = fast or known[0], complex_ or known[1]
    return join_models(fast or complex_, complex_)


def check_models(models: str) -> None:
    """ValueError: isaa does not know who offers one of them."""
    from toolboxv2.mods.isaa.base.bench.llm import check_model, split_models
    if not models:
        raise ValueError(T("Kein Modell angegeben. Nimm model=anbieter/name oder setze $FASTMODEL und $COMPLEXMODEL"))
    for model in dict.fromkeys(split_models(models)):
        check_model(model)


def with_models(builder, models: str):
    from toolboxv2.mods.isaa.base.bench.llm import split_models
    # No other model instead: the user has chosen these two
    return builder.with_models(*split_models(models)).with_rate_limiter(enable_model_fallback=False)


def be_patient(agent, models: str, clock: Clock, broken: list, note=lambda tool, **what: None) -> None:
    """Wait for a provider that is busy, without using up the round; tell a dead one from a bad request."""
    ask = agent.a_run_llm_completion

    async def patient(*args, **kw):
        first, pause = time.monotonic(), 1.0
        while True:
            begin = time.monotonic()
            try:
                out = await ask(*args, **kw)
                clock.go()
                clock.answers += 1
                seconds = time.monotonic() - begin
                if kw.get("tools") and ((text := _thoughts(out)) or seconds >= 1):
                    note("think", output=short(text), seconds=round(seconds, 1))
                return out
            except asyncio.CancelledError:
                raise
            except Exception as e:
                code = getattr(e, "status_code", None)
                if not kw.get("tools") or code == 400:
                    clock.go()
                    raise
                if code in DEAD or time.monotonic() - first > GIVE_UP_S:
                    fast, complex_ = models.split(",")[0], models.split(",")[-1]
                    model = kw.get("model") or (complex_ if kw.get("model_preference") == "complex" else fast)
                    broken.append(ModelDead(T("Modell {0} antwortet nicht: {1}", model, f"{code or ''} {e}")))
                    raise
                clock.pause(begin)
                note("wait", output=f"{code or type(e).__name__}: {e}"[:300])
                await asyncio.sleep(pause)
                pause = min(pause * 2, 60)
    agent.a_run_llm_completion = patient
    limiter = agent.router._rate_limiter            # it waits by itself when the limit of the provider is reached
    if limiter is None:
        return
    acquire = limiter.acquire

    async def counted(*args, **kw):
        clock.pause(time.monotonic())
        try:
            return await acquire(*args, **kw)
        finally:
            clock.go()
    limiter.acquire = counted


async def open_session(agent, sid: str, model: str, clock: Clock, broken: list, note):
    """A session of an agent that works alone. What the provider breaks lands in `broken`, what the model thinks in note."""
    be_patient(agent, model, clock, broken, note)
    engine = agent._get_execution_engine()
    engine.taskmap_preinject = False                    # one more model call per run, for chats
    engine.loop_detection = False                       # asking "is my test run over?" again and again is fine
    session = await agent.session_manager.get_or_create(sid)
    if session.vfs_indexer:                             # embeds files for a search that this agent does not have
        session.vfs_indexer.stop()
        session.vfs_indexer = None
    agent.init_session_tools(session)
    return session


def forget(name: str) -> None:
    """What isaa keeps per agent on disk."""
    from toolboxv2 import get_app
    shutil.rmtree(Path(get_app().data_dir) / "Agents" / name, ignore_errors=True)


async def web_search(query: str) -> str:
    """Search the web. Returns a short summary with sources."""
    from toolboxv2.mods.isaa.extras.web_helper.web_search import web_search as search
    return await search(query)


def instructions(package: Package, state: dict, rows: list[dict], number: int, peer: dict | None = None) -> str:
    """state: that of this agent; rows: its own rounds; peer: the best state of all, if it gets it in this round"""
    better = "higher" if package.score.direction == "max" else "lower"
    out = [(package.folder / "agenttask.md").read_text(encoding="utf-8").strip(), "", "# This round", "",
           f"- Round {number}. The project is in the working directory of your sandbox tools.",
           *([f"- You are agent {state['agent']} of {package.mode.agents}. Each one works on its own state."]
             if package.mode.agents > 1 else []),
           f"- You may change: {', '.join(package.source.edit)}. Everything else is put back.",
           *([f"- Off limits inside of it: {', '.join(package.source.forbid)}"] if package.source.forbid else []),
           f"- Your state has score {state['score']:g}, {better} is better. A change is kept from "
           f"{package.score.min_delta:g} difference on.",
           f"- You have {package.time.round_min:g} minutes. Call submit(idea) when you are done; when the time is up, "
           "the state of your files counts as it is.",
           "- Files that the .gitignore of the project covers do not count: they are not part of the result.",
           "- The evaluation runs afterwards in a fresh container without network. What is off limits is put back there "
           "after every program that it starts."]
    if package.mode.team != "off":
        out += [f"- You have helpers: team(tasks) gives each task to one of them, up to {HELPERS} at a time, and returns "
                "their answers. A helper knows the project task and what you write to it, nothing else. Use them for parts "
                "that do not depend on each other. " + (
                    "They work in your folder: tell each one which files are its own." if package.mode.team == "shared" else
                    "Each one works in a copy of your folder as it is at that moment. You learn where the copies are and "
                    "copy into your folder what is good; the rest is lost.")]
    if package.setup:
        out += ["- It is prepared with these commands; run them in your sandbox if you need the same tools:",
                *(f"    {s}" for s in package.setup)]
    text = (package.folder / "eval.py").read_text(encoding="utf-8", errors="replace").strip()
    out += ["", "# The evaluation: eval.py", "", "```python", text[:EVAL_CHARS] + ("\n…" if len(text) > EVAL_CHARS else ""), "```"]
    if peer:
        out += ["", "# The state of another agent", "",
                f"- {PEERS}/best/ holds the files you may change as they are in the best state of all agents. "
                f"Its score is {peer['score']:g}, its last idea: {peer['idea'] or '-'}",
                "- Decide yourself: take all of it, take parts, or stay with yours. Taking it over unchanged is no "
                f"improvement. {PEERS}/ is only there in this round and never part of your result."]
    mine = [r for r in rows if r["round"] > 0][-20:]
    if mine:
        out += ["", "# Earlier rounds (yours, newest last)", ""]
        out += [f"- {r['round']}: {r['decision']}, score {r['score']}, idea: {r['idea'] or '-'}"
                + (f", notes: {r['notes'][-300:]}" if r["notes"] else "") for r in mine]
        out += ["", "Do not repeat what was discarded. If nothing helped lately, try something quite different."]
    return "\n".join(out)


def part(package: Package, task: str) -> str:
    """What a helper is told."""
    source, shared = package.source, package.mode.team == "shared"
    return "\n".join([
        "The project and its goal, as background:", "",
        (package.folder / "agenttask.md").read_text(encoding="utf-8").strip(), "", "# Your part", "",
        f"Your task: {task}", "",
        "- The project is in the working directory of your sandbox tools. "
        + ("The others of your team work in the same folder at the same time: change only files that belong to your task."
           if shared else "It is a copy for you alone."),
        f"- Only this may be changed: {', '.join(source.edit)}"
        + (f"; off limits inside of it: {', '.join(source.forbid)}" if source.forbid else "") + ".",
        "- There is one browser for the whole team.",
        "- Your last answer goes to the agent that gave you the task, it sees nothing else of your work: say what you "
        "did or found, in which files, and what is open."])


def short(value) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    return text if len(text) <= SHOWN else f"{text[:SHOWN // 2]}\n…\n{text[-SHOWN // 2:]}"


def watched(name: str, fn, note, who: str | None = None):
    """The same function (sync or async) that tells note(tool, **what) when a call begins and when it ends.
    who: the helper that calls"""
    import inspect
    more = {"who": who} if who else {}

    @contextmanager
    def step(kw):
        done, id_ = {"output": "", "failed": True}, uuid.uuid4().hex[:8]        # one tool may run several times at once
        about = next((str(kw[k]).strip() for k in ABOUT if kw.get(k)), "")
        note(name, id=id_, input=short(kw), **({"about": about[:200]} if about else {}),
             **({"why": str(kw["reason"])[:300]} if kw.get("reason") else {}), **more)
        try:
            yield done
        except Exception as e:
            done["output"] = f"{type(e).__name__}: {e}"
            raise
        finally:
            out = done["output"]
            bad = done.get("failed") or (out.startswith(("Error", "Not passed", "❌")) if isinstance(out, str) else
                                         isinstance(out, dict) and (out.get("success") is False or bool(out.get("returncode"))))
            note(name, id=id_, output=short(out), **({"failed": True} if bad else {}), **more)
    if inspect.iscoroutinefunction(fn):
        @wraps(fn)
        async def call(*args, **kw):
            with step({**dict(enumerate(args)), **kw}) as done:
                out = await fn(*args, **kw)
                done.update(output=out, failed=False)
                return out
    else:
        @wraps(fn)
        def call(*args, **kw):
            with step({**dict(enumerate(args)), **kw}) as done:
                out = fn(*args, **kw)
                done.update(output=out, failed=False)
                return out
    return call


def _thoughts(answer) -> str:
    """What a model says next to its tool calls."""
    out = [str(getattr(answer, "content", None) or "")]
    for c in getattr(answer, "tool_calls", None) or []:
        if c.function.name == "think":
            with suppress(ValueError, AttributeError):  # no JSON, or no object
                out.append(str(json.loads(c.function.arguments).get("thought") or ""))
    return "\n".join(x.strip() for x in out if x.strip())


class Journal:
    """What the agent does in one round, for the person who watches: <folder>/log/round-<n>.jsonl and pictures.
    "begin" and "end" enclose its work."""

    def __init__(self, folder: Path, number: int):
        self.folder, self.number, self.pictures = folder / "log", number, 0
        self.folder.mkdir(parents=True, exist_ok=True)
        self.file = self.folder / f"round-{number}.jsonl"
        for old in (self.file, *self.folder.glob(f"round-{number}-*")):     # the round was cut off before
            old.unlink(missing_ok=True)

    def note(self, tool: str, **what) -> None:
        with self.file.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"t": round(time.time(), 1), "tool": tool, **what}, ensure_ascii=False) + "\n")

    def picture(self, file: Path, who: str | None = None) -> None:
        if self.pictures < PICTURES:
            self.pictures += 1
            name = f"round-{self.number}-{self.pictures}.img"
            shutil.copy(file, self.folder / name)
            self.note("look", picture=name, **({"who": who} if who else {}))


class Agent:
    """The container stays for the whole run, the conversation is new in every round."""

    def __init__(self, folder: Path, package: Package, run_id: str, model: str, number: int = 1):
        self.folder, self.package, self.model = Path(folder), package, model
        self.name = f"loop_{run_id}_{number}"
        self.box, self.closed, self.busy, self.boxes = None, False, set(), []

    # -- container ----------------------------------------------------------------
    def _registry(self):
        from toolboxv2.mods.isaa.base.patch.sandbox_backend import SandboxRegistry
        return SandboxRegistry.for_agent(self.name, options=self._builder()._sandbox_options(),
                                         private_global=str(self.folder / "global"))

    def freeze(self, on: bool) -> None:
        """Nothing of the agent may run while something is measured."""
        if self.box is None:
            return
        r = docker("pause" if on else "unpause", self._registry().lifecycle.container)
        if r.returncode:
            get_logger().warning(f"IsaaLoop: sandbox not {'paused' if on else 'resumed'}: {r.stderr.strip()[-300:]}")

    def clean(self) -> None:
        """Remove the container and what isaa keeps per agent. Works after a crash too."""
        self.box, self.closed = None, True
        self._registry().shutdown()
        if self.busy:                                   # a call that lost its container may have started a new one
            wait(list(self.busy), timeout=30)
            self._registry().shutdown()
        forget(self.name)

    # -- one round ----------------------------------------------------------------
    def _builder(self, role: str = ROLE):
        from toolboxv2.mods.isaa.base.Agent.builder import AgentConfig, FlowAgentBuilder
        limits = self.package.limits
        return (with_models(FlowAgentBuilder(AgentConfig(name=self.name)), self.model)
                .with_system_message(role).with_checkpointing(False)
                .with_only_custom_tools(keep=BUILT_IN).with_dynamic_tools(False).with_sub_agents(False).with_docker(False).with_lsp(False)
                .with_private_global(self.folder / "global")
                .with_sandbox(import_dirs=[], export_dirs=[], memory=limits.memory, cpus=limits.cpus,
                              alone=True))

    async def work(self, archive: Path, state: dict, rows: list[dict], number: int, peer: dict | None = None) -> Work:
        slots = asyncio.Semaphore(HELPERS)              # the model may call team several times at once
        done, said, journal = asyncio.Event(), [], Journal(self.folder, number)

        def submit(idea: str) -> str:
            """Finish this round. idea: one or two sentences on what you changed and why it should help."""
            said.append(str(idea))
            done.set()
            return "Round finished."

        async def team(tasks: list[str]) -> str:
            """Give parts of your work to helpers. They work at the same time; you get the answer of each one when all are \
done. tasks: one text per helper, complete in itself: goal, files, what to report."""
            if not isinstance(tasks, list) or not 0 < len(tasks) <= HELPERS:
                return f"Error: tasks is a list of 1 to {HELPERS} texts"
            new = [asyncio.create_task(helper(str(n), str(t))) for n, t in enumerate(tasks, len(helpers) + 1)]
            helpers.extend(new)
            return "\n\n".join(await asyncio.gather(*new))

        async def helper(who: str, task: str) -> str:
            own = f"{sid}-{who}"                        # with a copy: the name of its folder
            try:
                async with slots:
                    agent, _ = await join(own, ROLE_HELPER, lambda session: self._beside(session, box, who), [], who)
                    out = str(await agent.a_run(part(self.package, task), session_id=own, max_iterations=1_000_000) or "")
            except Exception as e:
                get_logger().error(f"IsaaLoop: helper {who} broke off", exc_info=e)
                out = f"failed: {type(e).__name__}: {e}"[:2000]
            finally:
                working.discard(own)
            return f"# Helper {who}" + (f", folder /work/{own}" if self.package.mode.team == "isolated" else "") + f"\n{out}"

        async def join(sid: str, role: str, place, tools: list, who: str | None = None):
            """An agent of this round -> the agent, its place in the sandbox"""
            async def look(path: str, question: str = "Describe what you see") -> str:
                """Look at a picture of your sandbox (png, jpg, gif, webp), e.g. a screenshot, and ask about it."""
                file = self.folder / f"look-{uuid.uuid4().hex[:8]}.png"
                try:
                    await asyncio.to_thread(self._fetch, box, path, file, 20 * 1024 ** 2)
                    if not file.read_bytes()[:4].startswith(IMAGES):
                        return f"Error: {path} is not a picture"
                    journal.picture(file, who)
                    if os.environ.get("IMAGEMODEL"):
                        return await agent.look_at(str(file), question)
                    # isaa would take a model of its own config that nobody has chosen for this run
                    return await agent.a_run_llm_completion(
                        messages=[{"role": "user", "content": f"[media:{file}]\n\n{question}"}],
                        model=agent.amd.fast_llm_model, stream=False, with_context=False)
                except TooLarge as e:
                    return f"Error: {e}"
                finally:
                    file.unlink(missing_ok=True)

            builder = self._builder(role)
            for tool in (web_search, look, *tools):
                builder.add_tool(watched(tool.__name__, tool, journal.note, who), category=["core"])
            agent = await builder.build()
            agents[sid] = agent
            session = await open_session(agent, sid, self.model, clock, broken,
                                         partial(journal.note, who=who) if who else journal.note)
            for name in BUILT_IN:                       # they wait for the container: not in the event loop
                entry = agent.tool_manager._session_registry[sid][name]
                entry.function = watched(name, self._threaded(entry.function), journal.note, who)
            box = await self._sandbox(place, session)
            working.add(sid)
            return agent, box

        clock, broken, helpers, agents, working = Clock(), [], [], {}, set()
        sid = f"r{number}_{uuid.uuid4().hex[:6]}"       # its own folder /work/<sid>
        running = None
        lead = self.package.mode.team != "off"
        try:
            agent, box = await join(sid, ROLE_LEAD if lead else ROLE, lambda session: self._open(session, archive),
                                    [submit, team] if lead else [submit])
            clock.restart()
            journal.note("begin")
            limit, told = self.package.time.round_min * 60, False
            running = asyncio.create_task(agent.a_run(instructions(self.package, state, rows, number, peer),
                                                      session_id=sid, max_iterations=1_000_000))
            while not running.done() and not done.is_set() and clock.used < limit:
                if not told and clock.used >= limit * HINT_AT:
                    over = f"{HINT_AT:.0%}".replace("%", " %") + " of the round are over. Finish what you have, make sure " \
                                                                 "that it works, and "
                    for one in working - {sid}:
                        agents[one].steer(one, over + "answer.")
                    told = agent.steer(sid, over + "call submit(idea).")
                await asyncio.wait({running}, timeout=0.2)
            late = not running.done() and not done.is_set()
            failed = running.exception() if running.done() and not done.is_set() else None
            answer = "" if failed or not running.done() or done.is_set() else str(running.result() or "")
            await self._end(running, *helpers)
            journal.note("end")
            if broken and not done.is_set():
                raise broken[0]
            if late and not clock.answers:
                raise ModelDead(T("Modell {0} hat in der ganzen Runde nicht geantwortet", self.model))
            if failed:
                get_logger().error(f"IsaaLoop: round {number} broke off", exc_info=failed)
            target = self.folder / "result.tar"
            notes = T("Rundenzeit war zu Ende") if late else ""
            try:
                await self._sandbox(self._collect, box, target)
            except TooLarge as e:
                target, notes = None, str(e)
            idea = said[-1] if said else answer
            return Work(target, idea[:2000], sum(a.total_tokens_in + a.total_tokens_out for a in agents.values()), notes, failed)
        finally:
            if running:
                await self._end(running, *helpers)
            for one in agents.values():
                await one.close(no_save=True)

    async def _thread(self, fn, *args, **kw):
        """In a thread that clean() waits for: a cancelled round leaves it behind."""
        def run():
            try:
                return fn(*args, **kw)
            finally:
                self.busy.discard(done)
                done.set_result(None)
        done = Future()
        self.busy.add(done)
        return await asyncio.to_thread(run)

    def _threaded(self, fn):
        def guarded(**kw):
            if self.closed:
                return "Error: the round is over"
            out = fn(**kw)                              # isaa makes a coroutine of every tool: run it here, to its end
            return asyncio.run(out) if asyncio.iscoroutine(out) else out

        async def call(**kw):
            return await self._thread(guarded, **kw)
        return call

    @staticmethod
    async def _end(*tasks) -> None:
        for task in tasks:
            task.cancel()
        await asyncio.wait(tasks, timeout=20)

    async def _sandbox(self, fn, *args):
        """A sandbox that is gone says nothing about the agent."""
        try:
            return await self._thread(fn, *args)
        except (SandboxDead, TooLarge):
            raise
        except Exception as e:
            get_logger().error("IsaaLoop: sandbox", exc_info=e)
            raise SandboxDead(T("Die Sandbox antwortet nicht: {0}", f"{type(e).__name__}: {e}")) from e

    # -- files ------------------------------------------------------------------------
    def _open(self, session, archive: Path):
        """The sandbox of this session with the state in it."""
        from toolboxv2.mods.isaa.base.patch.sandbox_tools import _backend
        if self.box is not None:
            self.freeze(False)
        box = _backend(session)
        if isinstance(box, dict):
            raise SandboxDead(box.get("stderr") or str(box))
        if self.closed:
            raise SandboxDead(T("Der Lauf ist schon zu Ende"))
        if self.box is not None:                        # only the state of this round is there
            box.exec("rm -rf " + " ".join(f"'{x}'" for b in self.boxes for x in (b.workdir, b.jobs)))
        self.box, self.boxes = box, [box]
        box.jobs = f"{box.workdir}.jobs"                # nothing of ours lies in the project
        for r in (box.exec(f"mkdir -p '{box.jobs}'"), box.upload(str(archive), f"{box.jobs}/in.tar"),
                  box.exec(f"rmdir out; tar -xf '{box.jobs}/in.tar' && rm -f '{box.jobs}/in.tar'", timeout=600)):
            if not r["success"] or r["returncode"]:
                raise SandboxDead(T("Der Stand kommt nicht in die Sandbox: {0}", r["stderr"]))
        return box

    def _beside(self, session, box, who: str):
        """The sandbox of a helper: the folder of the agent, or a copy of it."""
        from toolboxv2.mods.isaa.base.patch.sandbox_tools import _backend
        if self.package.mode.team == "shared":
            session._sandbox_backend = new = box.beside(who)
        else:
            new = _backend(session)
            if isinstance(new, dict):
                raise SandboxDead(new.get("stderr") or str(new))
        self.boxes.append(new)
        if new.workdir != box.workdir:
            new.jobs = f"{new.workdir}.jobs"
            r = box.exec(f"mkdir -p '{new.jobs}'; rmdir '{new.workdir}/out'; tar -cf - . | tar -xf - -C '{new.workdir}'", timeout=600)
            if not r["success"] or r["returncode"]:
                raise SandboxDead(T("Der Stand kommt nicht in die Sandbox: {0}", r["stderr"]))
        return new

    def _collect(self, box, target: Path) -> None:
        import shlex
        for one in self.boxes:                          # their shell jobs must not write any more
            for label in one.SESSION_LABELS:
                one.exec_session(label=label, reset=True)
        names = " ".join(shlex.quote(f"./{n}" if n.startswith("-") else n) for n in self.package.source.edit)
        out = f"{box.jobs}/out.tar"
        # Exit 1 of tar: a file changed meanwhile, some process of the agent still writes
        r = box.exec(f"rm -f '{out}'; set --; for f in {names}; do if [ -e \"$f\" ] || [ -L \"$f\" ]; then set -- \"$@\" \"$f\"; "
                     f"fi; done; if [ $# = 0 ]; then tar -cf '{out}' -T /dev/null; else "
                     f"tar -cf '{out}' --hard-dereference --exclude=./{PEERS} \"$@\" || [ $? = 1 ]; fi", timeout=600)
        if not r["success"] or r["returncode"]:
            raise SandboxDead(T("Das Ergebnis kommt nicht aus der Sandbox: {0}", r["stderr"]))
        self._fetch(box, out, target, MAX_BYTES + 20 * 1024 ** 2)

    @staticmethod
    def _fetch(box, path: str, target: Path, most: int) -> None:
        """Stream a file out of the sandbox; whoever fills it must not fill the memory of the host."""
        size = 0
        with target.open("wb") as f:
            for chunk in box.client.file.download_file(path=box._abs(path)):
                size += len(chunk)
                if size > most:
                    raise TooLarge(T("Das Ergebnis ist größer als {0} MB", most // 1024 ** 2))
                f.write(chunk)
