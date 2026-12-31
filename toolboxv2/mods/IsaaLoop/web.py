"""The web UI: talk to the generator, start runs, watch them, take the result over. Only for this computer.

It only shows and starts: the work is done by the commands of cli.py in processes of their own. So a run goes on
when the UI ends, and the terminal and the UI always see the same runs."""
import asyncio
import html
import inspect
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

from toolboxv2.tb_core.lang import T, language
from toolboxv2.tb_web import FastTB
from toolboxv2.tb_web.access import is_localhost

from . import loop
from .agent import choose_models
from .evalrun import DockerError, alive
from .package import DRAFT, PackageError, git_root, load
from .source import SourceError, Workspace, changes

MODULE = "toolboxv2.mods.IsaaLoop"
PAGE = Path(__file__).parent / "webapp"
DIFF_CHARS = 400_000
API = "/isaaloop/api"                                   # its own name: mounted apps share one server
# What this process has started. Mounting the app again loads this file again, and they still run
_talks, _starts = globals().get("_talks", {}), globals().get("_starts", {})


def render() -> str:
    """The page in the chosen language; style and helpers are those of the isaa bench."""
    from toolboxv2.mods.isaa.base.bench.dashboard import WEB
    texts = {}
    if language() == "en":
        for folder in (WEB, PAGE):
            texts |= json.loads((folder / "en.json").read_text(encoding="utf-8"))
    parts = {"CSS": (WEB / "ui.css").read_text(encoding="utf-8"), "LANG": language(),
             "TEXTS": json.dumps(texts, ensure_ascii=False).replace("<", "\\u003c")}

    def fill(text):
        return re.sub(r"\{\{(.+?)\}\}", lambda m: parts[m[1]] if m[1] in parts else html.escape(texts.get(m[1], m[1])), text)
    parts["COMMON"] = fill((WEB / "common.js").read_text(encoding="utf-8"))
    return fill((PAGE / "index.html").read_text(encoding="utf-8"))


def packages() -> Path:
    """Where the UI puts new packages."""
    return loop.root().parent / "packages"


def _spawn(*args, **kw) -> subprocess.Popen:
    """A command in a group of its own: Ctrl+C in the UI does not reach it."""
    group = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
    return subprocess.Popen([sys.executable, "-m", MODULE, *map(str, args)],
                            env={**os.environ, "PYTHONIOENCODING": "utf-8"}, **group, **kw)


def _command(*args) -> str:
    """Run a command to its end -> what it says. ValueError with that text when it fails."""
    p = _spawn(*args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    text = p.communicate(timeout=300)[0].decode(errors="replace").strip()
    if p.returncode:
        raise ValueError(text)
    return text


class Start:
    """`start` or `resume` until the run itself takes over."""

    def __init__(self, label: str, *args):
        folder = loop.root().parent / "starts"
        folder.mkdir(parents=True, exist_ok=True)
        self.id, self.label = uuid.uuid4().hex[:12], label
        self.file = folder / f"{self.id}.txt"
        with self.file.open("wb") as f:
            self.process = _spawn(*args, stdin=subprocess.DEVNULL, stdout=f, stderr=f)

    def view(self) -> dict:
        text, code = self.file.read_text(encoding="utf-8", errors="replace"), self.process.poll()
        run = next((r.id for r in reversed(loop.every()) if r.id in text), "")
        return {"id": self.id, "label": self.label, "run": run, "failed": code is not None and not run,
                "text": "" if run else text.strip()[-4000:]}


class Talk:
    """`new --json` as a process; its lines are the talk."""

    def __init__(self, folder: Path, source: str, models: list[str]):
        self.id, self.folder, self.events, self.steps, self.ask = uuid.uuid4().hex[:12], folder, [], [], None
        self.process = _spawn("new", folder, "--json", *(["--source", source] if source else []),
                              *models,
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        threading.Thread(target=self._listen, daemon=True).start()

    def _listen(self) -> None:
        for raw in self.process.stdout:
            line = raw.decode(errors="replace").rstrip("\r\n")
            try:
                got = json.loads(line)
                assert isinstance(got, dict)
            except (ValueError, AssertionError):        # the last words of a command that fails
                got = {"say": line}
            if "step" in got:
                self._step(**got["step"])
            elif "ask" in got:
                self._step("end")
                self.ask = got
            elif got.get("say", "x").strip():
                self.events.append({"who": "end" if "approved" in got else "program", "text": got.get("say", "")})
        self.process.wait()

    def _step(self, tool: str, **what) -> None:
        """Like a line in the log of a round, see agent.py"""
        self.steps.append({"t": round(time.time(), 1), "tool": tool, **what})

    def answer(self, text: str) -> None:
        if self.ask is None or self.process.poll() is not None:
            raise ValueError(T("Der Generator arbeitet noch"))
        self.events.append({"who": "user", "text": text})
        self.ask = None
        self._step("begin")
        self.process.stdin.write((json.dumps(text) + "\n").encode())
        self.process.stdin.flush()

    def view(self, after: int = 0, steps: int = 0) -> dict:
        over = self.process.poll() is not None
        return {"id": self.id, "folder": str(self.folder), "events": self.events[after:], "count": len(self.events),
                "steps": self.steps[steps:],
                "state": "over" if over else "working" if self.ask is None else "approve" if self.ask["approval"] else "asks",
                "approved": bool(over and self.process.returncode == 0)}

    def stop(self) -> None:
        """The draft stays. Like Ctrl+C in the terminal: a container of the self test goes too."""
        if self.process.poll() is None:
            self.process.send_signal(getattr(signal, "CTRL_BREAK_EVENT", signal.SIGINT))
            try:
                self.process.wait(40)
            except subprocess.TimeoutExpired:
                self.process.kill()


def _known_packages() -> list[dict]:
    out = []
    for folder in sorted(packages().glob("*/")):
        draft, problem = (folder / DRAFT).exists(), ""
        try:
            load(folder, draft=True)
        except PackageError as e:
            problem = str(e)
        out.append({"name": folder.name, "path": str(folder), "draft": draft, "problem": "" if draft else problem})
    return out


def _guarded(fn):
    """Only for this computer, also when a server that others reach has mounted the app: it starts programs.
    Wrong input -> 400, unknown thing -> 404. Everything else stays a loud 500."""
    asked = inspect.signature(fn).parameters
    takes = "request" in asked

    async def wrapper(request, **kw):
        if not is_localhost(request.environ):
            return 403, {"error": T("Nur von diesem Rechner aus")}
        try:
            return await fn(**kw, **({"request": request} if takes else {}))
        except KeyError as e:
            return 404, {"error": T("{0} gibt es nicht", e.args[0])}
        except (ValueError, OSError, loop.LoopError, SourceError, DockerError) as e:
            return 400, {"error": str(e)}
    # tb_web reads the parameters of a handler here
    wrapper.__signature__ = inspect.Signature([*(p for n, p in asked.items() if n != "request"),
                                               inspect.Parameter("request", inspect.Parameter.KEYWORD_ONLY)])
    wrapper.__name__ = fn.__name__
    return wrapper


def _course(summary: dict, rows: list[dict], exchange: list[dict]) -> list[list[float]]:
    """Per agent the score of its own state after each round. A state that lost its lead when it was measured again
    is seen as such only where it was handed out, and at the end."""
    out = [[summary["base"]["score"]] for _ in summary["agents"]]
    for number in range(1, summary["round"] + 1):
        for e in exchange:
            if e["round"] == number:
                out[e["from"] - 1][-1] = e["score"]
        got = {r["agent"]: r["score"] for r in rows if r["round"] == number and r["decision"] in ("keep", "adopted")}
        for i, scores in enumerate(out, 1):
            scores.append(got.get(i, scores[-1]))
    for scores, a in zip(out, summary["agents"]):
        scores[-1] = a["score"]
    return out


def _run(id_: str) -> loop.Run:
    if not re.fullmatch(r"[\w-]+", id_) or not (loop.root() / id_ / "run.json").is_file():
        raise KeyError(id_)
    return loop.Run(id_)


def _body(request) -> dict:
    if not isinstance(request.json_data, dict):
        raise ValueError(T("JSON-Objekt erwartet"))
    return request.json_data


def _text(d: dict, key: str) -> str:
    return str(d.get(key) or "").strip()


def _models(d: dict) -> list[str]:
    """model alone is for everything, complex the second one"""
    fast, complex_ = _text(d, "model"), _text(d, "complex")
    if complex_:
        return [*(["--model", fast] if fast else []), "--complex", complex_]
    return ["--model", fast] if fast else []


def _limits(d: dict) -> list[str]:
    """rounds and minutes as options of the command"""
    out = []
    for key, kind, name in (("rounds", int, T("Runden")), ("minutes", float, T("Minuten je Runde"))):
        if text := _text(d, key):
            try:
                assert 0 < kind(text) < float("inf")
            except (ValueError, AssertionError):
                raise ValueError(T("{0}: {1} ist keine positive Zahl", name, text)) from None
            out += [f"--{key}", text]
    return out


def build_app():
    app = FastTB(title="isaa loop")
    app.inject_style = False
    app.hot_reload = False
    talks, starts = _talks, _starts

    @app.get("/")
    @_guarded
    async def index():
        return 200, {"Content-Type": "text/html; charset=utf-8", "Cache-Control": "no-store"}, render().encode()

    @app.get(API + "/config")
    @_guarded
    async def config():
        def look():
            why = ""
            try:
                alive()
            except DockerError as e:
                why = str(e)
            fast, _, complex_ = choose_models().partition(",")
            return {"model": fast, "complex": complex_, "docker": why, "packages": _known_packages(),
                    "folder": str(packages())}
        return await asyncio.to_thread(look)

    # -- runs ---------------------------------------------------------------------
    @app.get(API + "/runs")
    @_guarded
    async def all_runs():
        def look():
            views = [s.view() for s in starts.values()]
            return {"runs": [r.summary() for r in reversed(loop.every())], "starts": [v for v in views if not v["run"]],
                    "started": {v["id"]: v["run"] for v in views if v["run"]},
                    "talks": [{k: v for k, v in t.view().items() if k != "events"} for t in talks.values()]}
        return await asyncio.to_thread(look)

    @app.post(API + "/runs")
    @_guarded
    async def start(request):
        d = _body(request)
        if not _text(d, "package"):
            raise ValueError(T("Kein Paket gewählt"))
        limits = _limits(d)
        folder, with_changes = Path(_text(d, "package")).expanduser(), d.get("changes")

        def go():
            package = load(folder)
            if with_changes is None and package.source.path is not None and git_root(package.root) \
                    and (count := len(changes(package.root))):
                return 409, {"undecided": count, "error": T("{0} Änderungen in {1} sind nicht committet.", count, package.root)}
            flag = [] if with_changes is None else ["--with-changes" if with_changes else "--only-committed"]
            s = Start(package.name, "start", folder, *_models(d), *flag, *limits)
            starts[s.id] = s
            return {"id": s.id}
        return await asyncio.to_thread(go)

    @app.post(API + "/starts/{start_id}/forget")
    @_guarded
    async def forget(start_id: str):
        if starts[start_id].process.poll() is None:
            raise ValueError(T("{0} läuft schon", starts[start_id].label))
        del starts[start_id]
        return {}

    @app.get(API + "/runs/{run_id}")
    @_guarded
    async def one(run_id: str):
        def look():
            run = _run(run_id)
            p = run.package
            kind = "none" if p.source.path is None else "git" if run.info["head"] is not None else "folder"
            summary, exchange = run.summary(), run.finished("exchange.jsonl")
            return summary | {"rows": run.rows, "exchange": exchange, "kind": kind,
                              "course": _course(summary, run.rows, exchange),
                              "direction": p.score.direction, "share": p.mode.share, "count": p.mode.agents,
                              "task": (p.folder / "agenttask.md").read_text(encoding="utf-8")}
        return await asyncio.to_thread(look)

    @app.post(API + "/runs/{run_id}/{action}")
    @_guarded
    async def act(run_id: str, action: str, request):
        run = _run(run_id)
        if action == "resume":
            for _ in range(600):                        # "paused" is there before its process has cleaned up
                if not run.working or run.status == loop.runs.RUNS:
                    break
                await asyncio.sleep(0.1)
            s = Start(run.id, "resume", run.id, *_limits(_body(request)), *_models(_body(request)))
            for _ in range(150):
                await asyncio.sleep(0.1)
                if s.process.poll() is not None or run.working:
                    break
            if s.process.poll():                        # a run that paused again says why by itself
                raise ValueError(s.file.read_text(encoding="utf-8", errors="replace").strip()[-2000:])
            starts[s.id] = s                            # keeps the process: somebody has to wait for its end
            return {"text": ""}
        if action not in ("pause", "stop", "apply"):
            raise KeyError(action)
        to = _text(_body(request), "to") if action == "apply" else ""
        if to and not Path(to).expanduser().is_absolute():
            raise ValueError(T("{0}: gib den ganzen Pfad an", to))
        return {"text": await asyncio.to_thread(_command, action, run.id, *(["--yes"] if action == "apply" else []),
                                                *(["--to", to] if to else []))}

    @app.get(API + "/runs/{run_id}/diff")
    @_guarded
    async def diff(run_id: str, commit: str = "", to: str = "start", number: int = 0, agent: int = 0):
        """The state of a line of the table against the start of the run or against what the agent had before that round."""
        def look():
            run = _run(run_id)
            if commit not in {r["commit"] for r in run.rows}:
                raise KeyError(commit)
            space = Workspace(run.folder, run.package)
            base = run.info["base"]
            before = base if to == "start" or commit == base else f"{commit}^"
            made = next(r for r in run.rows if r["commit"] == commit)
            if to != "start" and int(number) and (made["round"], made["agent"]) != (int(number), int(agent)):
                # Nothing new came out of that round: the agent changed nothing or handed in the state of another one
                had = [base] + [r["commit"] for r in run.rows if r["agent"] == int(agent) and r["round"] < int(number)
                                and r["decision"] in ("keep", "adopted")]
                before = commit if commit in had else had[-1]
            text = space.diff(before, commit)
            return {"diff": text[:DIFF_CHARS], "cut": len(text) > DIFF_CHARS}
        return await asyncio.to_thread(look)

    @app.get(API + "/runs/{run_id}/log")
    @_guarded
    async def log(run_id: str, agent: int = 1, number: int = 1, after: int = 0):
        """What the agent did in a round, from line `after` on."""
        file = _run(run_id).folder / f"agent-{int(agent)}" / "log" / f"round-{int(number)}.jsonl"
        lines = file.read_text(encoding="utf-8").splitlines(keepends=True) if file.is_file() else []
        whole = [x for x in lines if x.endswith("\n")]  # the last one may still be written
        return {"events": [json.loads(x) for x in whole[int(after):]], "count": len(whole)}

    @app.get(API + "/runs/{run_id}/picture/{agent}/{name}")
    @_guarded
    async def picture(run_id: str, agent: int, name: str):
        file = _run(run_id).folder / f"agent-{int(agent)}" / "log" / name
        if not re.fullmatch(r"round-\d+-\d+\.img", name) or not file.is_file():
            raise KeyError(name)
        data = file.read_bytes()
        kind = {b"\x89PNG": "png", b"\xff\xd8\xff": "jpeg", b"GIF8": "gif", b"RIFF": "webp"}
        ctype = next((f"image/{v}" for k, v in kind.items() if data.startswith(k)), "application/octet-stream")
        return 200, {"Content-Type": ctype, "X-Content-Type-Options": "nosniff"}, data

    # -- generator ----------------------------------------------------------------
    @app.post(API + "/talks")
    @_guarded
    async def talk(request):
        d = _body(request)
        name = _text(d, "package")
        if not name:
            raise ValueError(T("Das Paket braucht einen Namen"))
        folder = Path(name).expanduser()
        if not folder.is_absolute():
            if not re.fullmatch(r"[\w-]{1,60}", name):
                raise ValueError(T("{0!r}: nur Buchstaben, Ziffern, - und _, oder ein ganzer Pfad", name))
            folder = packages() / name
        if any(t.folder == folder and t.process.poll() is None for t in talks.values()):
            raise ValueError(T("An {0} wird schon gearbeitet", folder))
        folder.parent.mkdir(parents=True, exist_ok=True)
        t = Talk(folder, _text(d, "source"), _models(d))
        talks[t.id] = t
        return {"id": t.id}

    @app.get(API + "/talks/{talk_id}")
    @_guarded
    async def hear(talk_id: str, after: int = 0, steps: int = 0):
        return talks[talk_id].view(int(after), int(steps))

    @app.post(API + "/talks/{talk_id}")
    @_guarded
    async def answer(talk_id: str, request):
        if not (text := _text(_body(request), "text")):
            raise ValueError(T("Kein Text"))
        talks[talk_id].answer(text)
        return {}

    @app.post(API + "/talks/{talk_id}/stop")
    @_guarded
    async def stop(talk_id: str):
        await asyncio.to_thread(talks[talk_id].stop)
        return {}

    return app


app = build_app()                                       # features/isaa/feature.yaml mounts it


def serve(port: int, say=print) -> None:
    from toolboxv2.mods.isaa.base.bench.runs import ctrl_c
    say("  " + T("isaa loop: {0}  (Strg+C beendet die UI; Läufe laufen weiter)", f"http://127.0.0.1:{port}"))
    try:
        with ctrl_c():                                  # before the port opens
            # tb_web lets localhost in without login and checks host and origin itself
            app.serve(host="127.0.0.1", port=port, blocking=False, allow_specialist=False).run()
    except KeyboardInterrupt:
        say("  " + T("Beendet."))
    finally:
        for t in _talks.values():
            t.stop()
        app.close()
