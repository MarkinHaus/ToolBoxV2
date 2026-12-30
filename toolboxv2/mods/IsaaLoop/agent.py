"""One round of one agent: its state into the sandbox, let it work, fetch the result (specs §6)."""
import asyncio
import json
import shutil
import time
import uuid
from concurrent.futures import Future, wait
from dataclasses import dataclass
from pathlib import Path

from toolboxv2.tb_core.lang import T
from toolboxv2.tb_logger import get_logger

from .evalrun import docker
from .package import Package
from .source import MAX_BYTES, PEERS, TooLarge

BUILT_IN = ["sandbox_shell", "sandbox_edit", "sandbox_view", "sandbox_code", "sandbox_browser"]
HINT_AT = 0.8
SHOWN = 2000                                            # characters of a call that the log keeps
PICTURES = 30                                           # per round
GIVE_UP_S = 3600                                        # that long the provider may fail before the run pauses
DEAD = {401, 402, 403, 404}                             # waiting does not help
IMAGES = (b"\x89PNG", b"\xff\xd8\xff", b"GIF8", b"RIFF")

ROLE = """You improve one project in a loop. Each round you get your best state so far in your sandbox, make ONE \
well-founded change and submit it. A fixed evaluation that you cannot change then decides: better is kept, \
everything else is thrown away. You work alone, nobody answers questions."""


class ModelDead(RuntimeError):
    """The provider refuses or stays away. Says nothing about the work of the agent."""


class SandboxDead(RuntimeError):
    pass


@dataclass
class Work:
    archive: Path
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


def be_patient(agent, model: str, clock: Clock, broken: list) -> None:
    """Wait for a provider that is busy, without using up the round; tell a dead one from a bad request."""
    ask = agent.a_run_llm_completion

    async def patient(*args, **kw):
        if kw.get("tools"):                         # the work itself; small helpers keep the fast model
            kw["model"] = model
        first, pause = time.monotonic(), 1.0
        while True:
            begin = time.monotonic()
            try:
                out = await ask(*args, **kw)
                clock.go()
                return out
            except asyncio.CancelledError:
                raise
            except Exception as e:
                code = getattr(e, "status_code", None)
                if not kw.get("tools") or code == 400:
                    clock.go()
                    raise
                if code in DEAD or time.monotonic() - first > GIVE_UP_S:
                    broken.append(ModelDead(T("Modell {0} antwortet nicht: {1}", model, f"{code or ''} {e}")))
                    raise
                clock.pause(begin)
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


async def open_session(agent, sid: str, model: str, clock: Clock, broken: list):
    """A session of an agent that works alone. What the provider breaks lands in `broken`."""
    be_patient(agent, model, clock, broken)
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
           "- The evaluation runs afterwards in a fresh container without network."]
    if package.setup:
        out += ["- It is prepared with these commands; run them in your sandbox if you need the same tools:",
                *(f"    {s}" for s in package.setup)]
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


class Journal:
    """What the agent does in one round, for the person who watches: <folder>/log/round-<n>.jsonl and pictures."""

    def __init__(self, folder: Path, number: int):
        self.folder, self.number, self.pictures = folder / "log", number, 0
        self.folder.mkdir(parents=True, exist_ok=True)
        self.file = self.folder / f"round-{number}.jsonl"
        for old in (self.file, *self.folder.glob(f"round-{number}-*")):     # the round was cut off before
            old.unlink(missing_ok=True)

    def note(self, tool: str, **what) -> None:
        with self.file.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"t": round(time.time(), 1), "tool": tool, **what}, ensure_ascii=False) + "\n")

    @staticmethod
    def short(value) -> str:
        text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
        return text if len(text) <= SHOWN else f"{text[:SHOWN // 2]}\n…\n{text[-SHOWN // 2:]}"

    def watch(self, name: str, fn):
        """The same function (sync or async), with its calls in the log."""
        import functools
        import inspect

        def begin(args, kw):
            self.note(name, input=self.short({**dict(enumerate(args)), **kw}))

        def end(out):
            self.note(name, output=self.short(out))
            return out
        if inspect.iscoroutinefunction(fn):
            @functools.wraps(fn)
            async def watched(*args, **kw):
                begin(args, kw)
                return end(await fn(*args, **kw))
        else:
            @functools.wraps(fn)
            def watched(*args, **kw):
                begin(args, kw)
                return end(fn(*args, **kw))
        return watched

    def picture(self, file: Path) -> None:
        if self.pictures < PICTURES:
            self.pictures += 1
            name = f"round-{self.number}-{self.pictures}.img"
            shutil.copy(file, self.folder / name)
            self.note("look", picture=name)


class Agent:
    """The container stays for the whole run, the conversation is new in every round."""

    def __init__(self, folder: Path, package: Package, run_id: str, model: str, number: int = 1):
        self.folder, self.package, self.model = Path(folder), package, model
        self.name = f"loop_{run_id}_{number}"
        self.box, self.closed, self.busy = None, False, set()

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
    def _builder(self):
        import os

        from toolboxv2.mods.isaa.base.Agent.builder import AgentConfig, FlowAgentBuilder
        limits = self.package.limits
        return (FlowAgentBuilder(AgentConfig(name=self.name))
                .with_models(os.getenv("FASTMODEL") or self.model, self.model)
                .with_system_message(ROLE).with_checkpointing(False)
                .with_only_custom_tools(keep=BUILT_IN).with_sub_agents(False).with_docker(False).with_lsp(False)
                .with_private_global(self.folder / "global")
                .with_sandbox(import_dirs=[], export_dirs=[], memory=limits.memory, cpus=limits.cpus,
                              alone=True))

    async def work(self, archive: Path, state: dict, rows: list[dict], number: int, peer: dict | None = None) -> Work:
        done, said, journal = asyncio.Event(), [], Journal(self.folder, number)

        def submit(idea: str) -> str:
            """Finish this round. idea: one or two sentences on what you changed and why it should help."""
            said.append(str(idea))
            done.set()
            return "Round finished."

        async def look(path: str, question: str = "Describe what you see") -> str:
            """Look at a picture of your sandbox (png, jpg, gif, webp), e.g. a screenshot, and ask about it."""
            file = self.folder / f"look-{uuid.uuid4().hex[:8]}.png"
            try:
                await asyncio.to_thread(self._fetch, box, path, file, 20 * 1024 ** 2)
                if not file.read_bytes()[:4].startswith(IMAGES):
                    return f"Error: {path} is not a picture"
                journal.picture(file)
                return await agent.look_at(str(file), question)
            except TooLarge as e:
                return f"Error: {e}"
            finally:
                file.unlink(missing_ok=True)

        builder = self._builder()
        for tool in (submit, web_search, look):
            builder.add_tool(journal.watch(tool.__name__, tool), category=["core"])
        agent = await builder.build()
        clock, broken = Clock(), []
        sid = f"r{number}_{uuid.uuid4().hex[:6]}"       # its own folder /work/<sid>
        running = None
        try:
            session = await open_session(agent, sid, self.model, clock, broken)
            for name in BUILT_IN:                       # they wait for the container: not in the event loop
                entry = agent.tool_manager._session_registry[sid][name]
                entry.function = journal.watch(name, self._threaded(entry.function))
            box = await self._sandbox(self._open, session, archive)
            clock.restart()
            limit, told = self.package.time.round_min * 60, False
            running = asyncio.create_task(agent.a_run(instructions(self.package, state, rows, number, peer),
                                                      session_id=sid, max_iterations=1_000_000))
            while not running.done() and not done.is_set() and clock.used < limit:
                if not told and clock.used >= limit * HINT_AT:
                    told = agent.steer(sid, f"{HINT_AT:.0%}".replace("%", " %") + " of the round are over. Finish what "
                                       "you have, make sure that it works, and call submit(idea).")
                await asyncio.wait({running}, timeout=0.2)
            late = not running.done() and not done.is_set()
            failed = running.exception() if running.done() and not done.is_set() else None
            answer = "" if failed or not running.done() or done.is_set() else str(running.result() or "")
            await self._end(running)
            if broken and not done.is_set():
                raise broken[0]
            if failed:
                get_logger().error(f"IsaaLoop: round {number} broke off", exc_info=failed)
            target = self.folder / "result.tar"
            await self._sandbox(self._collect, box, target)
            idea = said[-1] if said else answer
            return Work(target, idea[:2000], agent.total_tokens_in + agent.total_tokens_out,
                        T("Rundenzeit war zu Ende") if late else "", failed)
        finally:
            if running:
                await self._end(running)
            await agent.close(no_save=True)

    def _threaded(self, fn):
        def guarded(done, kw):
            try:
                if self.closed:
                    return "Error: the round is over"
                out = fn(**kw)                          # isaa makes a coroutine of every tool: run it here, to its end
                return asyncio.run(out) if asyncio.iscoroutine(out) else out
            finally:
                done.set_result(None)
                self.busy.discard(done)

        async def call(**kw):
            done = Future()                             # a cancelled round leaves its thread behind
            self.busy.add(done)
            return await asyncio.to_thread(guarded, done, kw)
        return call

    @staticmethod
    async def _end(task) -> None:
        task.cancel()
        await asyncio.wait({task}, timeout=20)

    @staticmethod
    async def _sandbox(fn, *args):
        """A sandbox that is gone says nothing about the agent."""
        try:
            return await asyncio.to_thread(fn, *args)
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
        if self.box is not None:                        # only the state of this round is there
            box.exec(f"rm -rf '{self.box.workdir}'")
        self.box = box
        for r in (box.upload(str(archive), ".in.tar"), box.exec("tar -xf .in.tar && rm -f .in.tar", timeout=600)):
            if not r["success"] or r["returncode"]:
                raise SandboxDead(T("Der Stand kommt nicht in die Sandbox: {0}", r["stderr"]))
        return box

    def _collect(self, box, target: Path) -> None:
        import shlex
        for label in box.SESSION_LABELS:                # its shell jobs must not write any more
            box.exec_session(label=label, reset=True)
        names = " ".join(shlex.quote(f"./{n}" if n.startswith("-") else n) for n in self.package.source.edit)
        r = box.exec(f"rm -f .out.tar; set --; for f in {names}; do if [ -e \"$f\" ] || [ -L \"$f\" ]; then set -- \"$@\" \"$f\"; "
                     "fi; done; if [ $# = 0 ]; then tar -cf .out.tar -T /dev/null; else "
                     f"tar -cf .out.tar --exclude=./.shell --exclude=./out --exclude=./.out.tar --exclude=./{PEERS} \"$@\"; fi", timeout=600)
        if not r["success"] or r["returncode"]:
            raise SandboxDead(T("Das Ergebnis kommt nicht aus der Sandbox: {0}", r["stderr"]))
        self._fetch(box, ".out.tar", target, MAX_BYTES + 20 * 1024 ** 2)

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
