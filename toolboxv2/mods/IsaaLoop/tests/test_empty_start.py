"""From nothing: a repository right after `git init`, and no project at all."""
import sys
import unittest
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).parent))
from loop_env import LoopTest, git, sh, submit                            # noqa: E402

EVAL = '''
from loop_eval import NEW, result
f = NEW / "value.txt"
result(True, float(f.read_text()) if f.exists() else 0.0)
'''


class EmptyStart(LoopTest):
    def package(self, path):
        folder = self.e.package(None, EVAL)
        env = yaml.safe_load((folder / "env.yaml").read_text())
        env["source"] = {"edit": ["."]} | ({"path": str(path)} if path else {})
        (folder / "env.yaml").write_text(yaml.safe_dump(env))
        return folder

    def run_it(self, path, *args):
        self.e.model([sh("echo 3 > value.txt"), submit()])
        self.e.start(self.package(path), *args)
        self.assertEqual([(0, "base"), (1, "keep")], self.e.decisions())

    def fresh(self):
        project = self.e.root / "neu"
        project.mkdir()
        git(project, "init", "-q")
        return project

    def test_a_repository_without_a_commit(self):
        project = self.fresh()
        self.run_it(project)
        self.assertIn("loop/tempo", self.e.loop("apply"))
        self.assertEqual("3", git(project, "show", "loop/tempo:value.txt"))
        self.assertEqual("1", git(project, "rev-list", "--count", "loop/tempo"))
        self.assertEqual([".git"], [p.name for p in project.iterdir()])

    def test_its_files_need_a_decision_too(self):
        project = self.fresh()
        (project / "da.txt").write_text("x\n")
        self.assertIn("changes=with-changes", self.e.loop(
            "start", self.package(project), "--model", "openai/loop", code=1))
        self.run_it(project, "--with-changes")
        self.e.loop("apply")
        self.assertEqual("da.txt\nvalue.txt", git(project, "ls-tree", "--name-only", "loop/tempo"))

    def test_no_project_and_no_start_folder(self):
        self.run_it(None)
        self.e.loop("apply", "--to", self.e.root / "ergebnis")
        self.assertEqual("3\n", (self.e.root / "ergebnis/value.txt").read_text())


if __name__ == "__main__":
    unittest.main()
