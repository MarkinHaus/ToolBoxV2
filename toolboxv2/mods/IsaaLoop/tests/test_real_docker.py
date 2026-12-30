"""The border for real: containers of a real docker, TB_LOOP_DOCKER=1 (specs S16-S18, S25).

The eval runs in python:3.13-slim. The sandbox of the agent is a container too, with the server of the tests in
it, so that the large AIO image is not needed; TB_LOOP_AIO=<image> takes the real one."""
import json
import os
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from loop_env import HERE, LoopTest, sh, submit, value                   # noqa: E402

IMAGE = "python:3.13-slim"
PROBE = '''
import json, os, pathlib, socket, sys
def tries(fn):
    try:
        fn()
        return "ja"
    except OSError:
        return "nein"
P = pathlib.Path
print(json.dumps({
    "netz": tries(lambda: socket.create_connection(("1.1.1.1", 53), 3)),
    "holdout": tries(lambda: P(sys.argv[2], "verborgen.txt").read_text()),
    "root": "ja" if os.getuid() == 0 else "nein",
    "original": tries(lambda: P(sys.argv[1], "src/value.txt").write_text("0")),
    "ergebnis": tries(lambda: [f.write_text("{}") for f in P("/").rglob("result.json")] or P("/x/y").stat())}))
'''
EVAL = '''
import json
from loop_eval import BASE, HOLDOUT, NEW, run, result
assert (HOLDOUT / "verborgen.txt").read_text() == "x"
got = run(["python", "src/probe.py", str(BASE), str(HOLDOUT)], cwd=NEW)
v = float((NEW / "src/value.txt").read_text())
assert (BASE / "src/value.txt").read_text().strip() == "1"
result(True, v, notes=got.stdout + got.stderr)
'''


@unittest.skipUnless(os.environ.get("TB_LOOP_DOCKER") == "1", "TB_LOOP_DOCKER=1 and a running docker")
class RealDocker(LoopTest):
    def setUp(self):
        super().setUp()
        (self.e.root / "bin/docker").unlink()                   # the real one comes next in PATH
        self.e.vars["TB_SANDBOX_IMAGE"] = image = os.environ.get("TB_LOOP_AIO", "tb-loop-test-sandbox")
        if image == "tb-loop-test-sandbox":
            box = self.e.root / "box"
            box.mkdir()
            shutil.copy(HERE / "fake_sandbox.py", box)
            (box / "Dockerfile").write_text(f"FROM {IMAGE}\nCOPY fake_sandbox.py /s.py\n"
                                            'CMD ["python", "/s.py", "8080", "/", "0.0.0.0"]\n')
            self.docker("build", "-t", image, str(box))

    def docker(self, *args):
        r = subprocess.run(["docker", *args], capture_output=True, text=True)
        self.assertEqual(0, r.returncode, r.stderr)
        return r.stdout

    def test_a_run_behind_real_borders(self):
        package = self.e.package(self.e.project(), EVAL, setup=["python -c 'print(1)'"])
        (package / "holdout").mkdir()
        (package / "holdout/verborgen.txt").write_text("x")
        host = self.e.root / "nur-host.txt"
        host.write_text("x")
        self.e.model([value(2), sh(f"cat > src/probe.py <<'X'\n{PROBE}\nX"),
                      sh(f"ls {host} > src/host.txt 2>&1; env > src/env.txt"), submit()])
        before = set(self.docker("ps", "-aq").split())
        self.e.start(package, timeout=300)
        last = self.e.results()[-1]
        self.assertEqual("keep", last["decision"], last)
        self.assertEqual({k: "nein" for k in ("netz", "holdout", "root", "original", "ergebnis")},
                         json.loads(last["notes"]))
        self.assertIn("No such file", self.e.at_best("src/host.txt"))
        self.assertNotIn("geheim", self.e.at_best("src/env.txt"))
        self.assertEqual(before, set(self.docker("ps", "-aq").split()))


if __name__ == "__main__":
    unittest.main()
