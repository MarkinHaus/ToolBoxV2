"""Surroundings of the loop tests: the real command, isaa, agent, git and files in a temp folder.

Replaced are only the borders of the process: the LLM provider (HTTP server of the bench tests) and `docker`."""
import json
import os
import shutil
import signal
import stat
import subprocess
import sys
import time
import unittest
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
PKG = HERE.parents[2]
sys.path.insert(0, str(PKG / "tests/test_isaa/test_base/test_bench"))
from bench_betrieb import REPO, Umgebung                                   # noqa: E402

LOOP = "toolboxv2.mods.IsaaLoop"
KEY = "geheim-123"
EVAL = '''
from loop_eval import NEW, run, result
out = run(["cat", "src/value.txt"], cwd=NEW).stdout
try:
    value = float(out)
except ValueError:
    result(False, 0, notes=f"keine Zahl: {out!r}")
if value == 7:
    raise RuntimeError("absturz im eval")
if value == 8:
    import time
    time.sleep(60)
limit = float((NEW / "src/fixed/limit.txt").read_text())
result(value <= limit, value, {"value": value})
'''


def call(tool, **args):
    return "CALL", tool, args


def sh(command):
    return call("sandbox_shell", reason="test", command=command)


def value(v):
    return sh(f"echo {v} > src/value.txt")


def submit(idea="idee"):
    return call("submit", idea=idea)


class Model:
    """Plays the agent: rounds = [[step, ...], ...]. A step is a tool call, a text or an HTTP status, or a
    function(body) that returns one of these; it is asked again after a status, and after None (meanwhile the
    agent sleeps in its sandbox). A request without an answer of the agent in it starts the next round."""

    def __init__(self, *rounds):
        self.rounds, self.at, self.first, self.bodies = [list(r) for r in rounds], -1, [], []
        self.failed = False

    def __call__(self, prompt, body):
        if not body.get("tools"):                       # a side call of isaa, not the work
            return "ok"
        self.bodies.append(body)
        if not self.failed and not any(m["role"] == "assistant" for m in body["messages"]):
            self.at += 1
            self.first.append(body)
        self.failed = False
        steps = self.rounds[self.at] if self.at < len(self.rounds) else []
        if not steps:
            return call("final_answer", answer="fertig", success=True)
        step = steps[0](body) if callable(steps[0]) else steps[0]
        self.failed = isinstance(step, int)
        if step is None:
            return sh("sleep 0.3")
        if not (self.failed and callable(steps[0])):
            steps.pop(0)
        return step

    def prompt(self, n):
        """Everything the agent was told at the start of round n (from 1)."""
        return "\n".join(str(m.get("content")) for m in self.first[n - 1]["messages"])


def git(folder, *args):
    r = subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *map(str, args)], cwd=folder,
                       capture_output=True, text=True)
    if r.returncode:
        raise AssertionError(f"git {args}: {r.stderr}")
    return r.stdout.strip()


class Env:
    def __init__(self, case):
        self.u = Umgebung().use(case)
        self.root, self.llm = self.u.root, self.u.llm
        for m in ("speed", "fast", "complex"):
            self.llm.models[m] = lambda p, b: "ok"
        self.docker = self.root / "docker"
        bin_, inside = self.root / "bin", self.docker / "inside"
        for d in (bin_, inside):
            d.mkdir(parents=True)
        self.program(bin_ / "docker", f"import runpy, sys\nsys.argv[0] = {str(HERE / 'fake_docker.py')!r}\n"
                                      "runpy.run_path(sys.argv[0], run_name='__main__')\n")
        # changes the user inside of a container; here everything stays one user
        self.program(inside / "setpriv", "import os, sys\na = sys.argv[1:]\nwhile a[0].startswith('-'): a.pop(0)\n"
                                         "os.execvp(a[0], a)\n")
        self.vars = {"PATH": f"{bin_}{os.pathsep}{os.environ['PATH']}", "FAKE_DOCKER": str(self.docker),
                     "OPENAI_API_KEY": KEY, "TB_SANDBOX_IMAGE": "aio:test", "AGENT_NARRATOR_ENABLED": "false",
                     "GIT_CONFIG_GLOBAL": os.devnull}
        self.procs = []
        case.addCleanup(self.cleanup)

    @staticmethod
    def program(path, body):
        path.write_text(f"#!{sys.executable}\n{body}")
        path.chmod(path.stat().st_mode | stat.S_IXUSR)

    def cleanup(self):
        for p in self.procs:
            if p.poll() is None:
                p.kill()
                p.wait()
        for name in self.containers():
            subprocess.run([str(self.root / "bin/docker"), "rm", "-f", name], env={**os.environ, **self.vars},
                           capture_output=True)

    # -- project and package ------------------------------------------------------
    def files(self, folder, start=1):
        for name, text in (("src/value.txt", f"{start}\n"), ("src/fixed/limit.txt", "100\n"), ("README.md", "alt\n")):
            (folder / name).parent.mkdir(parents=True, exist_ok=True)
            (folder / name).write_text(text)
        return folder

    def project(self, with_git=True, start=1):
        folder = self.files(self.root / "projekt", start)
        if with_git:
            git(folder, "init", "-q", "-b", "main")
            git(folder, "add", "-A")
            git(folder, "commit", "-qm", "anfang")
        return folder

    def package(self, project=None, evaluation=EVAL, task="Mach value.txt groesser. MARKE-AUFGABE", **changes):
        folder = self.root / "paket"
        folder.mkdir(exist_ok=True)
        config = {"name": "tempo", "source": {"edit": ["src"], "forbid": ["src/fixed"]}, "image": "python:3.13-slim",
                  "limits": {"cpus": 1, "memory": "1g"}, "time": {"round_min": 2, "eval_min": 1},
                  "score": {"direction": "max", "min_delta": 0.1}, "stop": {"rounds": 1}}
        if project is not None:
            config["source"]["path"] = str(project)
        config.update(changes)
        (folder / "env.yaml").write_text(yaml.safe_dump({k: v for k, v in config.items() if v is not None}))
        (folder / "eval.py").write_text(evaluation)
        (folder / "agenttask.md").write_text(task)
        return folder

    def model(self, *rounds):
        m = self.llm.models["loop"] = Model(*rounds)
        return m

    # -- the command --------------------------------------------------------------
    def env(self, **more):
        return {**os.environ, **self.u.env(), **self.vars, **more}

    def loop(self, *args, code=0, input="", env=None, timeout=90):
        r = subprocess.run([sys.executable, "-m", LOOP, *map(str, args)], cwd=self.root, env=self.env(**(env or {})),
                           input=input, capture_output=True, text=True, encoding="utf-8", timeout=timeout)
        out = r.stdout + r.stderr
        if code is not None and r.returncode != code:
            raise AssertionError(f"{args}: exit {r.returncode}, expected {code}\n{out[-4000:]}")
        if "Traceback (most recent call last)" in out and code is not None:
            raise AssertionError(out[-4000:])
        return out

    def start(self, package, *args, **kw):
        return self.loop("start", package, "--model", "openai/loop", *args, **kw)

    def spawn(self, *args):
        log = (self.root / "spawn.log").open("w")
        p = subprocess.Popen([sys.executable, "-m", LOOP, *map(str, args)], cwd=self.root, env=self.env(),
                             stdin=subprocess.DEVNULL, stdout=log, stderr=log)
        self.procs.append(p)
        return p

    def spawn_start(self, package):
        return self.spawn("start", package, "--model", "openai/loop")

    def status(self, *args):
        out = self.loop("status", *args, "--json")
        return json.loads(out[out.index("{"):])

    def results(self):
        lines = (Path(self.status()["folder"]) / "results.jsonl").read_text(encoding="utf-8").splitlines()
        return [json.loads(x) for x in lines]

    def decisions(self):
        return [(r["round"], r["decision"]) for r in self.results()]

    def repo(self, *args):
        """git in the repository of the run"""
        return git(Path(self.status()["folder"]) / "repo", *args)

    def at_best(self, file="src/value.txt"):
        return self.repo("show", f"{self.status()['best']['commit']}:{file}")

    # -- docker -------------------------------------------------------------------
    def containers(self):
        return [p.stem for p in (self.docker / "containers").glob("*.json")]

    def runs(self):
        """arguments of every `docker run`: (agent, eval)"""
        lines = (self.docker / "calls.jsonl").read_text().splitlines()
        calls = [json.loads(x)["args"] for x in lines]
        calls = [c for c in calls if c[0] == "run"]
        return [c for c in calls if "-d" in c], [c for c in calls if "-d" not in c]


def until(what, seconds=60):
    end = time.time() + seconds
    while time.time() < end:
        got = what()
        if got:
            return got
        time.sleep(0.1)
    raise AssertionError(f"not reached within {seconds} s")


@unittest.skipIf(os.name == "nt", "the fake programs are scripts with #!")
class LoopTest(unittest.TestCase):
    def setUp(self):
        self.e = Env(self)
