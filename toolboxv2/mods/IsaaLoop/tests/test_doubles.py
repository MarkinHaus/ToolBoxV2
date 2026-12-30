"""The doubles themselves, against the code of isaa that is already there: DockerLifecycle, the SDK, the backend."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from loop_env import KEY, LoopTest, call, sh, Model                         # noqa: E402

BOX = '''
import json, sys
from pathlib import Path
from toolboxv2.mods.isaa.base.patch.sandbox_backend import SandboxOptions, SandboxRegistry
reg = SandboxRegistry.for_agent("probe", options=SandboxOptions(memory="1g", cpus=1), private_global=sys.argv[1])
be = reg.backend_for_session("s1")
assert not isinstance(be, dict), be
src = Path(sys.argv[1]).parent / "hin"
(src / "a").mkdir(parents=True)
(src / "a/b.txt").write_text("inhalt")
out = {"up": be.upload_dir(str(src), "proj"), "cat": be.exec("cat proj/a/b.txt; pwd"), "env": be.exec("env"),
       "shell": be.exec_session("echo eins\\nexit 3"), "write": be.write("w.txt", "x y"), "read": be.read("w.txt"),
       "edit": be.edit("str_replace", "w.txt", old_str="x", new_str="z"), "after": be.exec("cat w.txt"),
       "code": be.code("print(6*7)"), "down": be.download("proj/a/b.txt", str(src / "zurueck.txt")),
       "back": (src / "zurueck.txt").read_text()}
print("JSON" + json.dumps(out))
'''


class Doubles(LoopTest):
    def test_sandbox_of_isaa_works_with_the_doubles(self):
        r = subprocess.run([sys.executable, "-c", BOX, str(self.e.root / "g")], env=self.e.env(), capture_output=True,
                           text=True, timeout=60)
        self.assertEqual(0, r.returncode, r.stderr[-3000:])
        out = json.loads(r.stdout.split("JSON")[1].splitlines()[0])
        for k, v in out.items():
            if k not in ("back", "shell"):
                self.assertTrue(v["success"], (k, v))
        self.assertEqual("inhalt/work/s1", out["cat"]["stdout"].strip())
        self.assertEqual(3, out["shell"]["returncode"])
        self.assertIn("eins", out["shell"]["stdout"])
        self.assertEqual(("x y", "z y", "42", "inhalt"), (out["read"]["stdout"], out["after"]["stdout"],
                                                          out["code"]["stdout"].strip(), out["back"]))
        self.assertNotIn(KEY, out["env"]["stdout"])
        (name,) = self.e.containers()
        agents, _ = self.e.runs()
        self.assertIn("--memory=1g", agents[0])
        self.assertEqual(0, self.docker("rm", "-f", name).returncode)
        self.assertEqual([], self.e.containers())

    def docker(self, *args, **kw):
        return subprocess.run(["docker", *args], env=self.e.env(), capture_output=True, text=True, **kw)

    def test_docker_run_maps_paths_and_hides_the_environment(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d, "p.py").write_text("import os, sys\nprint(open(sys.argv[1]).read(), os.environ['IN'],"
                                       " 'OPENAI_API_KEY' in os.environ)\nsys.exit(4)")
            Path(d, "x").write_text("da")
            r = self.docker("run", "--rm", "--network", "none", "--cpus=1", "-v", f"{d}:/loop:ro", "-e", "IN=/loop/x",
                            "img", "python", "/loop/p.py", "/loop/x")
        self.assertEqual((4, f"da {d}/x False"), (r.returncode, r.stdout.strip()), r.stderr)
        self.assertEqual([], self.e.containers())

    def test_docker_build_and_broken(self):
        self.assertNotEqual(0, self.docker("image", "inspect", "t:1").returncode)
        self.assertEqual(0, self.docker("build", "-t", "t:1", "-", input="FROM x\nRUN true").returncode)
        self.assertEqual(0, self.docker("image", "inspect", "t:1").returncode)
        self.assertNotEqual(0, self.docker("build", "-t", "t:2", "-", input="FROM x\nRUN false").returncode)
        (self.e.docker / "broken").touch()
        self.assertEqual(125, self.docker("run", "--rm", "x", "true").returncode)

    def test_model_plays_rounds(self):
        ask = lambda *roles: m("", {"messages": [{"role": r, "content": "c"} for r in roles]})      # noqa: E731
        answers = iter([429, 429, "spaet"])
        m = Model([sh("a"), "text"], [lambda b: next(answers)], [503, "danach"])
        self.assertEqual(sh("a"), ask("user"))
        self.assertEqual("text", ask("user", "assistant"))
        self.assertEqual("final_answer", ask("user", "assistant")[1])
        self.assertEqual([429, 429, "spaet"], [ask("user") for _ in range(3)])
        self.assertEqual([503, "danach"], [ask("user") for _ in range(2)])
        self.assertEqual(3, len(m.first))
        self.assertEqual(call("final_answer", answer="fertig", success=True), ask("user", "assistant"))


if __name__ == "__main__":
    unittest.main()
