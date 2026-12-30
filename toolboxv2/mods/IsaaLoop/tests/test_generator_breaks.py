"""`new` that is interrupted or loses its model: nothing is left behind, the draft stays."""
import signal
import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from loop_env import EVAL, LOOP, LoopTest, until                          # noqa: E402
from test_generator import files, say, self_test                         # noqa: E402


class Breaks(LoopTest):
    def setUp(self):
        super().setUp()
        self.package = self.e.root / "neu"
        self.args = ["new", self.package, "--source", self.e.project(), "--model", "openai/loop"]

    def goes_on(self):
        steps = [*files(), self_test(), say("Fertig.")]
        self.e.model().rounds = [steps, steps]
        self.e.loop(*self.args, input="weiter\nj\n")
        self.assertFalse((self.package / "draft.json").exists())

    def test_ctrl_c_in_the_self_test(self):
        hangs = EVAL.replace("limit = ", "import time\ntime.sleep(60)\nlimit = ", 1)
        self.e.model([*files(hangs), self_test()])
        p = subprocess.Popen([sys.executable, "-m", LOOP, *map(str, self.args)], cwd=self.e.root, env=self.e.env(),
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self.e.procs.append(p)
        p.stdin.write("ziel\n")
        p.stdin.flush()
        until(self.e.containers)
        p.send_signal(signal.SIGINT)
        out, _ = p.communicate(timeout=30)
        self.assertEqual((130, []), (p.returncode, self.e.containers()), out)
        self.assertNotIn("Traceback", out)
        self.goes_on()

    def test_ctrl_c_while_it_waits_for_the_user(self):
        self.e.model([say("FRAGE")])
        p = subprocess.Popen([sys.executable, "-m", LOOP, *map(str, self.args)], cwd=self.e.root, env=self.e.env(),
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self.e.procs.append(p)
        p.stdin.write("ziel\n")
        p.stdin.flush()
        for line in p.stdout:
            if "FRAGE" in line:
                break
        p.send_signal(signal.SIGINT)
        out, _ = p.communicate(timeout=30)
        self.assertEqual(130, p.returncode, out)
        self.goes_on()

    def test_a_dead_model(self):
        self.e.model([401, 401, 401])
        out = self.e.loop(*self.args, input="ziel\n", code=1)
        self.assertIn("openai/loop", out)
        self.assertNotIn("Unerwartet", out)
        self.goes_on()


if __name__ == "__main__":
    unittest.main()
