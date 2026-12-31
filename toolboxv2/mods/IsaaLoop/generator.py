"""`new`: a talk with the user that ends in a tested and approved package (specs §4, §12).

The generator is an isaa agent that reads the project and writes the package. What decides is done by the program:
the self test, min_delta and the approval. Until then `draft.json` lies in the package and nothing starts it."""
import asyncio
import fnmatch
import hashlib
import json
import math
import os
import shutil
import tempfile
import uuid
from pathlib import Path, PurePosixPath

import yaml

from toolboxv2.mods.isaa.base.bench.core import write_atomic
from toolboxv2.tb_core.lang import T

from .agent import Clock, forget, open_session
from .evalrun import DockerError, Eval, alive, image
from .loop import LoopError, _measure, alone, mine, on_signals, root, sweep
from .package import DRAFT, Package, PackageError, command, git_root, load
from .source import SourceError, Workspace, git

BASE_RUNS = 5                                           # so often the start is measured to know the noise
LONGEST_MIN = 10                                        # an eval may take that long in the test even if eval_min is less
READ_CHARS, LIST_FILES, HITS = 20_000, 400, 100
WRITABLE = ("agenttask.md", "eval.py", "env.yaml")
SECRET = (".env", ".env.*", "*.pem", "*.key", "id_rsa*", "id_ed25519*", ".netrc", ".npmrc", ".pypirc", "credentials*",
          "secrets.*")

ROLE = """You prepare an improvement loop together with the user. Later another agent changes the project round by \
round, alone, and a fixed evaluation decides which change is kept. You write the package for it: the task and, above \
all, an evaluation that measures the right thing and cannot be cheated.

Way of working:
- Read the project first. Ask only what you cannot find there, a few questions at a time: goal, what is measured, what \
must not be touched, minutes per round, when to stop, one agent or several at a time, with helpers or without, all in the language of the user. Each final_answer goes to the \
user and ends your turn.
- Be generous with times, a round that is cut off is lost work. Long rounds are fine when the user agrees. At least one \
stop has to be talked about expressly.
- Then write agenttask.md, eval.py and env.yaml and call self_test until it passes. Every change afterwards needs it again.
- When it passed, end your turn with a short summary. The program shows the package and asks for approval; you cannot \
approve it.
- No machine learning training unless the user asks for it.

agenttask.md: goal, background, what to look at, ideas, what must stay as it is. Written for somebody who does not know \
this talk. No times: the program adds paths, minutes and score by itself.

env.yaml (unknown fields are errors):
  name: short-name                      # letters, digits, - and _
  source: {edit: [src/part], forbid: [src/part/tests]}    # relative to the project; the program adds the path
  image: python:3.13-slim               # image of the evaluation
  setup: [pip install pytest]           # optional, runs with network while the image is built
  limits: {cpus: 2, memory: 4g}         # optional
  time: {round_min: 60, eval_min: 15}
  score: {direction: max, min_delta: 0.03, repeat: 5}     # min_delta: the self test raises it to the noise it measures
  mode: {agents: 1, share: half, team: off}   # several agents work at the same time, each needs `limits` and costs tokens;
                                        # share: half, all or none of the others get the best state;
                                        # team: each agent may give parts to helpers, for big tasks: shared = all in
                                        # one folder, isolated = each in a copy, the agent takes what is good
  stop: {rounds: 20, plateau: 5}        # at least one of rounds, plateau, score, tokens, hours

eval.py runs as root in a fresh container without network:
  from loop_eval import NEW, BASE, HOLDOUT, REPEAT, run, result
  out = run(["python", "-m", "pytest", "-q"], cwd=NEW)      # code of the project only with run(), never by import;
                                                            # out.seconds: how long that program took
  result(out.returncode == 0, score=1.0, metrics={}, notes=(out.stdout + out.stderr)[-500:])
NEW is the changed state, BASE the start of the run, HOLDOUT the folder holdout/ of the package, which only eval.py can \
read. Everything the project prints can be faked by the agent: check the behaviour, take the time with run(...).seconds or in eval.py, compare \
NEW with BASE where that takes out the noise of the machine. Tests of the project belong into source.forbid.

Without a project the first files lie in start/ of the package. From nothing (edit: ["."], no start/) eval.py has to \
pass the empty state, e.g. with score 0."""


class Project:
    """What the generator may see: the files of the project without ignored ones and secrets. Never written to."""

    def __init__(self, folder: str | None):
        self.root = self.part = None
        if folder is None:
            return
        path = Path(folder).expanduser().resolve()
        if not path.is_dir():
            raise LoopError(T("Projekt-Ordner {0} gibt es nicht", path))
        self.root = git_root(path) or path
        if path != self.root:
            self.part = path.relative_to(self.root).as_posix()

    def names(self) -> list[str]:
        if self.root is None:
            return []
        if git_root(self.root):
            out = git(self.root, "ls-files", "-z", "-co", "--exclude-standard").split("\0")
        else:
            out = [(Path(d) / f).relative_to(self.root).as_posix() for d, dirs, files in os.walk(self.root) for f in files]
        return sorted({n for n in out if n and self._open(n)})

    def _open(self, name: str) -> bool:
        path = self.root / name
        return not any(fnmatch.fnmatch(p.lower(), s) for p in PurePosixPath(name).parts for s in SECRET) \
            and ".git" not in PurePosixPath(name).parts and path.is_file() and path.resolve() == path

    def text(self, name: str) -> str | None:
        """None: not a text."""
        data = (self.root / name).read_bytes()
        return None if b"\0" in data[:8000] else data.decode("utf-8", errors="replace")


class Generator:
    def __init__(self, folder: Path, source: str | None, model: str, tell, note=lambda tool, **what: None):
        """tell(text): for the user. note(tool, **what): each step, for a program that shows them"""
        self.folder, self.model, self.tell, self.note = Path(folder).expanduser().resolve(), model, tell, note
        self.file = self.folder / DRAFT
        if self.file.exists():
            self.state = json.loads(self.file.read_text(encoding="utf-8"))
            if source and Project(source).root != Project(self.state["source"]).root:
                raise LoopError(T("Der Entwurf gehört zu {0}", self.state["source"] or T("keinem Projekt")))
        elif self.folder.exists() and (not self.folder.is_dir() or any(self.folder.iterdir())):
            raise LoopError(T("{0} ist nicht leer und kein Entwurf", self.folder))
        else:
            self.state = {"source": str(Path(source).expanduser().resolve()) if source else None, "talk": [],
                          "tested": None, "report": {}}
        self.project = Project(self.state["source"])
        self.name = f"loop_new_{uuid.uuid4().hex[:8]}"
        self.guard = lambda: None
        self.agent, self.resumed = None, bool(self.state["talk"])

    # -- draft ----------------------------------------------------------------------
    def save(self) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        write_atomic(self.file, json.dumps(self.state, ensure_ascii=False, indent=1))

    def fingerprint(self) -> str:
        h = hashlib.sha256()
        for f in sorted(p for p in self.folder.rglob("*") if p.is_file() and p != self.file):
            h.update(f"{f.relative_to(self.folder).as_posix()}\0{f.stat().st_size}\0".encode() + f.read_bytes())
        return h.hexdigest()

    @property
    def ready(self) -> bool:
        return self.state["tested"] is not None and self.state["tested"] == self.fingerprint()

    def approve(self) -> None:
        self.file.unlink()

    def summary(self) -> str:
        p, r = load(self.folder, draft=True), self.state["report"]
        def items(model):
            return ", ".join(f"{k}: {v:g}" if isinstance(v, float) else f"{k}: {v}"
                             for k, v in model.model_dump(exclude_none=True).items())
        rows = [(T("Paket"), self.folder), (T("Projekt"), p.root if p.source.path else T("keins")),
                (T("änderbar"), ", ".join(p.source.edit)), (T("tabu"), ", ".join(p.source.forbid) or "-"),
                (T("Zeit in Minuten"), items(p.time)), (T("Stopp"), items(p.stop)),
                (T("Modus"), items(p.mode)), (T("Score"), items(p.score)),
                (T("Eval-Image"), " + ".join([p.image, *p.setup])),
                (T("Selbsttest"), T("bestanden. Score {0}, Streuung {1}, längste Messung {2} s", f"{r['score']:g}",
                                    f"{r['spread']:.3g}", r["seconds"]))]
        return "\n".join(f"  {a + ':':<18}{b}" for a, b in rows)

    # -- talk -------------------------------------------------------------------------
    def _opening(self, text: str) -> str:
        names = self.project.names()
        out = [text, "", "---", "Added by the program:"]
        if self.project.root is None:
            out.append("There is no project. The run begins with the files of start/ or from nothing.")
        else:
            out.append(f"Project: {self.project.root}" + ("" if git_root(self.project.root) else " (no git)"))
            if self.project.part:
                out.append(f"The user named the part {self.project.part}; what may be changed should lie in there. All "
                           "paths are relative to the project, not to this part.")
                names = [n for n in names if n.startswith(self.project.part + "/")]
            out += [f"Files ({len(names)}):", *names[:LIST_FILES]]
            if len(names) > LIST_FILES:
                out.append("… more with files(pattern)")
        if self.resumed:
            talk = self.state["talk"][:-1]
            out += ["", "This talk goes on after a break. So far:", *(f"[{t['who']}] {t['text']}" for t in talk)]
            for name in WRITABLE:
                if (self.folder / name).is_file():
                    out += ["", f"{name} of the package as it is now:", (self.folder / name).read_text(encoding="utf-8")]
        return "\n".join(out)

    async def turn(self, text: str) -> str:
        """The user said something -> the answer of the generator."""
        self.state["talk"].append({"who": "user", "text": text})
        self.save()
        if self.agent is None:
            text = self._opening(text)
            await self._build()
            self.guard()                                # the spinner of isaa has put its own Ctrl+C there
        else:
            text = f"The user answers:\n{text}"          # isaa puts the time in front
        self.broken.clear()
        out = str(await self.agent.a_run(text, session_id="talk", max_iterations=300) or "")
        if self.broken:
            raise self.broken[0]
        self.state["talk"].append({"who": "you", "text": out})
        self.save()
        return out

    async def _build(self) -> None:
        from toolboxv2.mods.isaa.base.Agent.builder import AgentConfig, FlowAgentBuilder

        from .agent import watched, web_search, with_models
        self.tmp = Path(tempfile.mkdtemp(prefix="new-", dir=self._drafts()))
        mine(self.tmp, agent=self.name)
        builder = (with_models(FlowAgentBuilder(AgentConfig(name=self.name)), self.model)
                   .with_system_message(ROLE).with_checkpointing(False)
                   .with_only_custom_tools().with_dynamic_tools(False).with_sub_agents(False).with_docker(False).with_lsp(False)
                   .with_private_global(self.tmp / "global"))
        for tool in (self.files, self.read, self.search, self.write, self.self_test, web_search):
            builder.add_tool(watched(tool.__name__, tool, self.note), category=["core"])
        self.agent, self.broken = await builder.build(), []
        await open_session(self.agent, "talk", self.model, Clock(), self.broken, self.note)

    @staticmethod
    def _drafts() -> Path:
        folder = root().parent / "drafts"
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    async def close(self) -> None:
        if self.agent is not None:
            await self.agent.close(no_save=True)
            shutil.rmtree(self.tmp, ignore_errors=True)
            forget(self.name)

    # -- tools ------------------------------------------------------------------------------
    def files(self, pattern: str = "*") -> str:
        """List files of the project, e.g. pattern "src/*.py" (* also matches /)."""
        got = [n for n in self.project.names() if fnmatch.fnmatch(n, pattern)]
        more = [f"… {len(got) - LIST_FILES} more, narrow the pattern"] if len(got) > LIST_FILES else []
        return "\n".join([*got[:LIST_FILES], *more]) or "no files"

    def read(self, path: str, start: int = 1) -> str:
        """Read a text file of the project from line `start` on; "package/<file>" reads your own package."""
        if path.startswith("package/") and self._own(path[8:]):
            file = self.folder / path[8:]
            text = file.read_text(encoding="utf-8", errors="replace") if file.is_file() else None
        elif path not in self.project.names():
            return f"Error: {path} is not a file of the project, or it is closed (ignored by git, a secret, a link outside)"
        else:
            text = self.project.text(path)
        if text is None:
            return f"Error: {path} is not a text file"
        rest = "".join(text.splitlines(keepends=True)[max(0, int(start) - 1):])
        if len(rest) > READ_CHARS:
            cut = rest[:READ_CHARS]
            return f"{cut}\n… goes on at start={int(start) + cut.count(chr(10))}"
        return rest

    def search(self, text: str, pattern: str = "*") -> str:
        """Find a text (no regex) in the files of the project -> path:line: content"""
        out = []
        for name in self.project.names():
            if not fnmatch.fnmatch(name, pattern) or (self.project.root / name).stat().st_size > 2_000_000:
                continue
            for i, line in enumerate((self.project.text(name) or "").splitlines(), 1):
                if text in line:
                    out.append(f"{name}:{i}: {line.strip()[:200]}")
                    if len(out) >= HITS:
                        return "\n".join([*out, "… more, narrow the pattern"])
        return "\n".join(out) or "nothing found"

    @staticmethod
    def _own(name: str) -> bool:
        path = PurePosixPath(name)
        return ".." not in path.parts and (name in WRITABLE or (path.parts[:1] in (("start",), ("holdout",))
                                                                 and len(path.parts) > 1))

    def write(self, path: str, content: str) -> str:
        """Write a whole file of the package: agenttask.md, eval.py, env.yaml, or below start/ or holdout/."""
        if not self._own(path):
            return "Error: only agenttask.md, eval.py, env.yaml and files below start/ and holdout/ can be written"
        if path == "env.yaml":
            try:
                env = yaml.safe_load(content)
                env["source"].pop("path", None)
            except (yaml.YAMLError, KeyError, TypeError, AttributeError) as e:
                return f"Error: env.yaml is no YAML with a section source: {type(e).__name__}: {e}"
            if self.project.root:
                env["source"] = {"path": str(self.project.root)} | env["source"]
            content = yaml.safe_dump(env, allow_unicode=True, sort_keys=False)
        file = self.folder / path
        if file.resolve() != file:
            return f"Error: {path} leads out of the package through a link of the user. It is only read"
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(content, encoding="utf-8")
        try:
            load(self.folder, draft=True)
        except PackageError as e:
            return f"{path} written. Still wrong or missing in the package:\n{e}"
        return f"{path} written. The package is complete, call self_test."

    async def self_test(self, broken: dict[str, str], worse: dict[str, str] = None, better: dict[str, str] = None) -> str:
        """Test the package for real. Each variant is {path in the project: whole content of the file}, only below
        source.edit: `broken` is wrong and must not pass; `worse` works but must score lower than the start, `better`
        higher. Give at least one of worse and better; from nothing only better makes sense. May take long."""
        try:
            package = load(self.folder, draft=True)
            variants = {k: v for k, v in (("broken", broken), ("worse", worse), ("better", better)) if v}
            if "broken" not in variants or len(variants) < 2:
                return "Error: give broken and at least one of worse and better"
            problems, report = await self._try(package, variants)
        except (PackageError, SourceError, DockerError) as e:
            return f"Not passed:\n{e}"
        lines = "\n".join(f"- {p}" for p in problems)
        if problems:
            return f"Not passed:\n{lines}\nMeasured: {json.dumps(report)}"
        self.state |= {"tested": self.fingerprint(), "report": report}
        self.save()
        return f"Passed. min_delta is now {report['min_delta']:g}. Measured: {json.dumps(report)}"

    async def _try(self, package: Package, variants: dict) -> tuple[list[str], dict]:
        tested = self.fingerprint()
        self.tell(T("Selbsttest: Eval-Image wird bereitgestellt …"))
        await asyncio.to_thread(image, package)
        eval_min, package.time.eval_min = package.time.eval_min, max(package.time.eval_min, LONGEST_MIN)
        run_id = f"new-{uuid.uuid4().hex[:8]}"
        with tempfile.TemporaryDirectory(dir=self._drafts(), prefix="test-", ignore_cleanup_errors=True) as tmp:
            mine(Path(tmp), f"tb-loop-{run_id}-eval")
            space = Workspace(Path(tmp), package)
            base = (await asyncio.to_thread(space.create, True))["base"]
            commits = {k: await asyncio.to_thread(space.variant, base, v, k) for k, v in variants.items()}
            test = Eval(Path(tmp), package, space, run_id, base)
            scores, seconds, got, problems = [], [], {}, []

            async def measure(commit, name):
                began = asyncio.get_running_loop().time()
                v = await _measure(test, commit)
                seconds.append(asyncio.get_running_loop().time() - began)
                self.tell(f"  {name}: " + (f"{v.score:g}" if v.passed else T("nicht bestanden")) + f" ({seconds[-1]:.1f} s)")
                return v
            try:
                for i in range(BASE_RUNS):
                    v = await measure(base, T("Ausgangsstand {0}/{1}", i + 1, BASE_RUNS))
                    if not v.passed:
                        return [f"the start does not pass the eval: {v.notes}"], {}
                    scores.append(v.score)
                for name, commit in commits.items():
                    got[name] = await measure(commit, name)
            finally:
                await asyncio.to_thread(test.remove)
        spread, mean = max(scores) - min(scores), sum(scores) / len(scores)
        package.score.min_delta = max(package.score.min_delta, _up(spread))
        report = {"score": mean, "spread": spread, "min_delta": package.score.min_delta, "seconds": round(max(seconds), 1),
                  **{k: v.score if v.passed else None for k, v in got.items()}}
        if got["broken"].passed:
            problems.append("broken passes the eval, it has to fail")
        for name, sign in (("worse", "lower"), ("better", "higher")):
            v = got.get(name)
            if v and not v.passed:
                problems.append(f"{name} does not pass, it has to work and score {sign}: {v.notes}")
            elif v and not (package.better(mean, v.score) if name == "worse" else package.better(v.score, mean)):
                word = sign if package.score.direction == "max" else {"lower": "higher", "higher": "lower"}[sign]
                problems.append(f"{name} got {v.score:g}, the start {mean:g}: it has to be {word} by at least "
                                f"min_delta {package.score.min_delta:g} (noise of the start: {spread:.3g})")
        need = max(seconds) * 3 / 60
        if eval_min < need:
            problems.append(f"time.eval_min is {eval_min:g}, the eval took up to {max(seconds):.1f} s here. At least three "
                            f"times that: eval_min {_up(need):g}")
        if self.fingerprint() != tested:
            problems.append("the package changed during the test. Call self_test again, and nothing else at the same time")
        if not problems:
            file = self.folder / "env.yaml"
            env = yaml.safe_load(file.read_text(encoding="utf-8"))
            env["score"]["min_delta"] = package.score.min_delta
            write_atomic(file, yaml.safe_dump(env, allow_unicode=True, sort_keys=False))
        return problems, report


def _up(x: float) -> float:
    """Two digits, rounded up."""
    if x <= 0:
        return 0.0
    unit = 10.0 ** (math.floor(math.log10(x)) - 1)
    return float(f"{math.ceil(x / unit) * unit:.6g}")


def talk(folder: Path, source: str | None, model: str, say, ask, **more) -> bool:
    """The whole dialog. True: approved. ask(question, approval) -> line, None = the input has ended. more: note of
    the Generator"""
    folder = Path(folder).expanduser().resolve()
    with alone(Generator._drafts() / f"{hashlib.sha256(str(folder).encode()).hexdigest()[:24]}.lock", folder):
        return _talk(folder, source, model, say, ask, **more)


def _talk(folder: Path, source: str | None, model: str, say, ask, **more) -> bool:
    from .agent import check_models
    g = Generator(folder, source, model, say, **more)
    try:
        check_models(model)
    except ValueError as e:
        raise LoopError(str(e)) from None
    alive()
    sweep()
    if g.resumed:
        say(T("Entwurf {0}, es geht weiter.", g.folder))
        say(next((t["text"] for t in reversed(g.state["talk"]) if t["who"] == "you"), ""))
    else:
        say(T("Was soll besser werden?"))
    working, pressed = [], []

    def ctrl_c(*_):
        pressed.append(1)
        if working:
            working[0].get_loop().call_soon_threadsafe(working[0].cancel)      # wakes the loop, a bare cancel does not
        else:
            raise KeyboardInterrupt

    async def turn(line):
        working.append(asyncio.current_task())
        try:
            answer = await g.turn(line)
            if pressed:                                 # isaa turns a cancelled run into an answer
                raise asyncio.CancelledError
            return answer
        finally:
            working.clear()

    def guard():
        on_signals(ctrl_c)
    g.guard = guard
    # Asking happens between the turns, not inside of the event loop: Ctrl+C has to end it
    with asyncio.Runner() as runner:
        try:
            while True:
                g.guard()
                if g.ready:
                    say("\n" + g.summary())
                    line = ask(T("Freigeben? j = ja, sonst schreib, was anders sein soll: "), True)
                else:
                    line = ask("> ", False)
                if line is None:
                    if g.state["talk"]:
                        say("\n" + T("Entwurf gespeichert. Weiter mit: {0}", command("new", g.folder, model)))
                    return False
                if not line:
                    continue
                if g.ready and line.lower() in ("j", "ja", "y", "yes"):
                    g.approve()
                    return True
                say(runner.run(turn(line)))
        except asyncio.CancelledError:
            raise KeyboardInterrupt from None
        finally:
            runner.run(g.close())
