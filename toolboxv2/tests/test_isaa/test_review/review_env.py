"""Surroundings of the review tests: `tb -m review` in a real checkout, as the user starts it.

Real: the flow, isaa, its agents, git, files, `tb --test`, `tb analyze`, the commands of the agents.
Replaced (borders of the process): the LLM provider and the program `docker`, both from the bench and the isaa loop.

The checkout is a clone of this one (uncommitted work included) with a small part `mods/Probe` and the test area `probe`."""
import ast
import functools
import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

PKG = Path(__file__).resolve().parents[3]
REPO = PKG.parent
sys.path[:0] = [str(PKG / "mods/IsaaLoop/tests"), str(PKG / "tests/test_isaa/test_base/test_bench")]
from bench_betrieb import Umgebung  # noqa: E402

PROBE = "toolboxv2/mods/Probe"
PRICES = f"{PROBE}/prices.py"
LINUX = unittest.skipIf(os.name == "nt", "the fake docker is a script with #!; Windows by hand (phase 9)")
KEYS = {"status", "reliable", "findings", "not_checked", "report"}

PRICES_PY = '''"""Prices of the shop, rules in specs.md."""
from pathlib import Path


def net(gross):
    return round(gross / 1.19, 2)


def shipping(total):
    return 0 if total >= 50 else 4.9


def gift(total):
    return 1 if total >= 100 else 0


def points(total):
    return int(total) // 10


def inside(folder, name):
    root = Path(folder).resolve()
    return (root / name).resolve().is_relative_to(root)
'''
SPECS_MD = """# Specs: Probe

| # | Rule |
|---|---|
| P1 | net() takes off 19 % |
| P2 | Shipping is free from 50 on, 50 included |
| P3 | One gift from 100 on, 100 included |
| P4 | One point for every full 10 |
| P5 | inside() is only true for files inside of the folder |
"""
TESTS_PY = '''import json
import os
import unittest

from toolboxv2.mods.Probe import prices


class PricesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(TRACE, "a") as f:
            f.write(json.dumps({"cwd": os.getcwd(), "home": os.environ.get("TB_HOME"), "state": STATE}) + "\\n")

    def test_net(self):
        self.assertEqual(prices.net(119), 100)

    def test_shipping_small(self):
        self.assertEqual(prices.shipping(10), 4.9)

    def test_red_for_ages(self):
        self.assertEqual(prices.net(119), 1)
'''


def line_of(text):
    return 1 + PRICES_PY[:PRICES_PY.index(text)].count("\n")


def check(expression):
    """A command for the top folder of a state: exit 0 when the expression is true there."""
    return (f'python -c "import sys; sys.path.insert(0, \'{PROBE}\'); import prices; '
            f'sys.exit(0 if {expression} else 1)"')


# The error of most tests: P2 is broken, and no test sees it
BUG = ("total >= 50", "total > 50")
BUG_LINE = line_of(BUG[0])
SHOWS_BUG = check("prices.shipping(50) == 0")


def suspect(effect="At exactly 50 the customer pays shipping", line=BUG_LINE, kind="spec", file=PRICES,
            reason="GRUND-VON-A the comparison lost its equals sign"):
    return dict(file=file, line=line, kind=kind, effect=effect, reason=reason)


def proven(command=SHOWS_BUG, **more):
    return dict(level="proven", command=command, suggestion="Compare with >= again and test the value 50", **more)


# Old and new text have the same length on purpose: within one second python then takes the old .pyc for the new file.
# what agent C hides: kind, file, the text before and after, the command that notices it
SEEDS = [
    dict(kind="spec", file=PRICES, old="total >= 100", new="total >= 101", check=check("prices.gift(100) == 1")),
    dict(kind="spec", file=PRICES, old="int(total) // 10", new="int(total) // 11", check=check("prices.points(20) == 2")),
    dict(kind="security", file=PRICES, old="(root / name).resolve().is_relative_to", new="(root / name).absolute().is_relative_to",
         check=check("not prices.inside('/a', '../b')")),
]
CAUGHT = dict(kind="spec", file=PRICES, old="gross / 1.19", new="gross / 1.20", check=check("prices.net(119) == 100"))


def sh(command):
    return "CALL", "sandbox_shell", {"reason": "test", "command": command}


def text_of(body, *roles):
    out = []
    for m in body["messages"]:
        if not roles or m["role"] in roles:
            c = m.get("content") or ""
            out.append(c if isinstance(c, str) else " ".join(p.get("text", "") for p in c if isinstance(p, dict)))
    return "\n".join(out)


def says(level, **v):
    """What agent B wants to say -> the tool for it and its arguments"""
    if level == "rejected":
        return "nothing_wrong", v
    if level == "reasoned":
        return "reasoned", {**v, "path": ", ".join(v["path"])}
    return ("proof_command" if "command" in v else "proof_quote" if "quote" in v else "proof_gap"), v


class Team:
    """Plays all agents. Which one is asked shows in its tools:

    A: suspect(file, line, kind, effect, reason) · B: proof_command, proof_quote, proof_gap, reasoned, nothing_wrong ·
    C: seed(kind, file, old, new, check) · fix: fixed(what). They have no other way to report, and only texts and numbers
    go into these tools (S14a). In the shell lie old/ and new/, the two states.

    suspects: what A reports · verdicts: {effect: what B says, see says()} · seeds: what C hides ·
    awake: from which conversation of A on it reports the seeds that it sees in its copy (0: never) · fix: shell commands
    """
    ROLES = {"suspect": "A", "nothing_wrong": "B", "seed": "C", "fixed": "fix"}

    def __init__(self, suspects=(), verdicts=None, seeds=(), awake=1, fix=(), look=f"cat new/{PRICES}"):
        self.suspects, self.verdicts, self.seeds, self.awake = list(suspects), verdicts or {}, list(seeds), awake
        self.fix, self.look, self.asked, self.bodies, self.started = list(fix), look, [], [], {}

    def __call__(self, prompt, body):
        self.bodies.append(body)
        if not body.get("tools"):                                           # a side call of isaa
            return "ok"
        names = {t["function"]["name"] for t in body["tools"]}
        role = next((r for tool, r in self.ROLES.items() if tool in names), "?")
        self.asked.append((role, body))
        said = sum(m["role"] == "assistant" for m in body["messages"])
        if not said:
            self.started[role] = self.started.get(role, 0) + 1
        steps = getattr(self, f"_{role}", lambda _: [])(body)
        if "sandbox_shell" not in names:
            steps = [s for s in steps if s[1] != "sandbox_shell"]
        return steps[said] if said < len(steps) else ("CALL", "final_answer", {"answer": "done", "success": True})

    def _A(self, body):
        seen = text_of(body, "tool")
        found = [suspect(f"SEED {s['new']}", line_of(s["old"]), s["kind"], s["file"]) for s in self.seeds
                 if s["new"] in seen and self.awake and self.started["A"] >= self.awake]
        return [sh(self.look), *(("CALL", "suspect", s) for s in [*self.suspects, *found])]

    def _B(self, body):
        told = text_of(body, "system", "user")
        verdict = next((v for effect, v in self.verdicts.items() if effect in told),
                       {"level": "rejected", "why": "nothing wrong there"})
        return [sh(self.look), ("CALL", *says(**verdict))]

    def _C(self, body):
        return [("CALL", "seed", s) for s in self.seeds]

    def _fix(self, body):
        return [*(sh(c) for c in self.fix), ("CALL", "fixed", {"what": "done"})]

    def told(self, role):
        """All that agents with this role got to read."""
        return "\n".join(text_of(b) for r, b in self.asked if r == role)

    def tools(self):
        return {t["function"]["name"] for _, b in self.asked for t in b["tools"]}


def git(folder, *args):
    r = subprocess.run(["git", "--no-optional-locks", "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "core.autocrlf=false",
                        "-c", f"core.hooksPath={os.devnull}", "-c", "commit.gpgsign=false", *map(str, args)],
                       cwd=folder, capture_output=True, text=True, encoding="utf-8")
    if r.returncode:
        raise AssertionError(f"git {args}: {r.stderr}")
    return r.stdout


@functools.cache
def template() -> Path:
    """This checkout as it is now, committed, with the part Probe."""
    import atexit
    folder = Path(tempfile.mkdtemp(prefix="review_template_"))
    atexit.register(shutil.rmtree, folder, True)
    repo = folder / "repo"
    git(folder, "clone", "-q", "--shared", REPO, repo)
    for line in git(REPO, "status", "--porcelain=v1", "-z", "--no-renames", "-uall").split("\0"):
        name = line[3:]
        if not name or name.startswith(".claude/"):
            continue
        (repo / name).unlink(missing_ok=True)
        if (REPO / name).is_file():
            (repo / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(REPO / name, repo / name)
    for name, text in ((PRICES, PRICES_PY), (f"{PROBE}/__init__.py", ""), (f"{PROBE}/specs.md", SPECS_MD),
                       (f"{PROBE}/tests/__init__.py", "")):
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text(text)
    conf = repo / "conftest.py"
    text = conf.read_text(encoding="utf-8")
    assert text.count("\nAREAS = {\n") == 1, "conftest.py looks different, adapt the test area of Probe"
    conf.write_text(text.replace("\nAREAS = {\n", f'\nAREAS = {{\n    "probe": ("{PROBE}/tests",),\n'), encoding="utf-8")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "template")
    return repo


class Result:
    def __init__(self, env, out, code):
        self.out, self.code = out, code
        reports = sorted(env.home.rglob("bericht.json"), key=lambda p: p.stat().st_mtime_ns)
        self.folder = reports[-1].parent if reports else None
        self.count = len(reports)

    def _need(self):
        if self.folder is None:
            raise AssertionError(f"no bericht.json, exit {self.code}\n{self.out[-3000:]}")
        return self.folder

    @property
    def data(self):
        return json.loads((self._need() / "bericht.json").read_text(encoding="utf-8"))

    @property
    def text(self):
        return (self._need() / "bericht.md").read_text(encoding="utf-8")

    @property
    def returned(self):
        """What the flow gave back: `tb -m` prints it last."""
        rows = [x for x in self.out.splitlines() if x.startswith("{'status'")]
        if not rows:
            raise AssertionError(f"the flow returned nothing, exit {self.code}\n{self.out[-3000:]}")
        return ast.literal_eval(rows[-1])

    @property
    def effects(self):
        return [f["effect"] for f in self.data["findings"]]

    def not_checked(self, word):
        return [x for x in self.data["not_checked"] if word in f"{x['what']} {x['reason']}"]


class Env:
    def __init__(self, case):
        self.u = Umgebung().use(case)
        self.root, self.home, self.llm = self.u.root, self.u.home, self.u.llm
        self.team()
        self.repo, self.trace = self.root / "project", self.root / "trace.jsonl"
        git(self.root, "clone", "-q", "--shared", template(), self.repo)
        self.write(f"{PROBE}/tests/test_prices.py", self.tests("old"))
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-qm", "start")
        self.start = git(self.repo, "rev-parse", "HEAD").strip()
        self.docker, self.bin, self.tmp = self.root / "docker", self.root / "bin", self.root / "tmp"
        for d in (self.bin, self.docker / "inside", self.tmp):
            d.mkdir(parents=True)
        fake = PKG / "mods/IsaaLoop/tests/fake_docker.py"
        self.program("docker", f"import runpy, sys\nsys.argv[0] = {str(fake)!r}\nrunpy.run_path(sys.argv[0], run_name='__main__')\n")
        self.vars = {**self.u.env(), "PATH": f"{self.bin}{os.pathsep}{os.environ['PATH']}", "FAKE_DOCKER": str(self.docker),
                     "TB_SANDBOX_IMAGE": "aio:test", "AGENT_NARRATOR_ENABLED": "false", "GIT_CONFIG_GLOBAL": os.devnull,
                     "TMPDIR": str(self.tmp), "HOME": str(self.root), "PYTHONPATH": str(self.u.block)}
        for name in ("TB_TEST_HOME_BASE", "PYTEST_XDIST_WORKER", "PYTEST_CURRENT_TEST", "TB_TEST_DATA_LOCK"):
            self.vars[name] = ""
        case.addCleanup(self.clean)

    def clean(self):
        for name in self.containers():
            subprocess.run([str(self.bin / "docker"), "rm", "-f", name], env={**os.environ, **self.vars}, capture_output=True)

    def program(self, name, body):
        """A program of this name comes first in the PATH."""
        path = self.bin / name
        path.write_text(f"#!{sys.executable}\n{body}")
        path.chmod(path.stat().st_mode | stat.S_IXUSR)

    def broken(self, name):
        self.program(name, f"import sys\nprint('{name}: broken for the test', file=sys.stderr)\nsys.exit(2)\n")

    def team(self, *args, **kw):
        t = self.agents = Team(*args, **kw)
        for m in ("speed", "fast", "complex"):
            self.llm.models[m] = t
        return t

    # -- the project ----------------------------------------------------------------
    def tests(self, state):
        return TESTS_PY.replace("TRACE", repr(str(self.trace))).replace("STATE", repr(state))

    def write(self, name, text):
        (self.repo / name).parent.mkdir(parents=True, exist_ok=True)
        (self.repo / name).write_text(text, encoding="utf-8")

    def change(self, *pairs, file=PRICES):
        """Replace texts that occur exactly once."""
        text = (self.repo / file).read_text(encoding="utf-8")
        for old, new in pairs or (BUG,):
            assert text.count(old) == 1, (old, file)
            text = text.replace(old, new)
        self.write(file, text)

    def snapshot(self):
        """Everything of the project that git does not ignore, the ignored .env, the index and all branches."""
        names = git(self.repo, "ls-files", "-z", "-co", "--exclude-standard").split("\0")
        files = {n: hashlib.sha256((self.repo / n).read_bytes()).hexdigest() for n in (*names, ".env") if (self.repo / n).is_file()}
        return files, (self.repo / ".git/index").read_bytes(), git(self.repo, "for-each-ref"), git(self.repo, "rev-parse", "HEAD")

    def runs(self):
        """One entry per time that the tests of Probe were started."""
        return [json.loads(x) for x in self.trace.read_text().splitlines()] if self.trace.exists() else []

    # -- the flow ---------------------------------------------------------------------
    def argv(self, **kw):
        given = [f"{k}={v}" for k, v in kw.items()]
        return [sys.executable, "-m", "toolboxv2", "-m", "review", *(["--kwargs", *given] if given else [])]

    def env(self):
        return {**os.environ, **self.vars}

    def review(self, timeout=150, **kw):
        """`tb -m review --kwargs …` without a terminal"""
        r = subprocess.run(self.argv(**kw), cwd=self.repo, env=self.env(), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", timeout=timeout)
        return Result(self, r.stdout, r.returncode)

    def last(self, out="", code=0):
        return Result(self, out, code)

    # -- docker -----------------------------------------------------------------------
    def containers(self):
        return [p.stem for p in (self.docker / "containers").glob("*.json")]

    def docker_calls(self, command):
        file = self.docker / "calls.jsonl"
        calls = [json.loads(x) for x in file.read_text().splitlines()] if file.exists() else []
        return [c for c in calls if c["args"][0] == command]

    def copies(self):
        """Copies of the project that still lie around. Not the folder of the fake docker: it keeps what was in a container."""
        return [p for place in (self.tmp, self.home) for p in place.rglob("prices.py")]


def until(what, seconds=60):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        got = what()
        if got:
            return got
        time.sleep(0.05)
    raise AssertionError(f"not reached within {seconds} s")


@LINUX
class ReviewTest(unittest.TestCase):
    maxDiff = 4000

    def setUp(self):
        self.e = Env(self)
