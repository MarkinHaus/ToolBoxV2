"""Where the work comes from and where it goes: git, folder, nothing (specs S1-S7, S17)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from loop_env import LoopTest, git, sh, submit, value                     # noqa: E402


class Source(LoopTest):
    def run_with(self, *steps, project=None, **kw):
        project = project or self.e.project()
        self.e.model([*steps, submit()])
        self.e.start(self.e.package(project, **kw))
        return project

    def test_your_repository_stays_as_it_is_until_apply(self):
        project = self.e.project()
        before = (git(project, "rev-parse", "HEAD"), git(project, "for-each-ref"), git(project, "worktree", "list"))
        self.run_with(value(5), project=project)
        after = (git(project, "rev-parse", "HEAD"), git(project, "for-each-ref"), git(project, "worktree", "list"))
        self.assertEqual((before, "", "1"), (after, git(project, "status", "--porcelain"),
                                             (project / "src/value.txt").read_text().strip()))

        self.e.loop("apply")
        self.assertEqual("5", git(project, "show", "loop/tempo:src/value.txt"))
        self.assertEqual("src/value.txt", git(project, "diff", "--name-only", "HEAD", "loop/tempo"))
        self.assertEqual(before[0], git(project, "merge-base", "HEAD", "loop/tempo"))
        self.assertEqual((before[0], "main", ""), (git(project, "rev-parse", "HEAD"), git(project, "branch", "--show-current"),
                                                   git(project, "status", "--porcelain")))
        tip = git(project, "rev-parse", "loop/tempo")
        self.assertIn("loop/tempo", self.e.loop("apply", code=1))          # exists: nothing is overwritten
        self.assertEqual(tip, git(project, "rev-parse", "loop/tempo"))

    def test_only_the_named_paths_come_back(self):
        self.run_with(value(5), sh("echo neu > README.md; echo neu > weiteres.txt; echo 9 > src/fixed/limit.txt; "
                                   "echo x > src/fixed/neu.txt; echo da > src/neu.txt"))
        base = self.e.results()[0]["commit"]
        best = self.e.status()["best"]["commit"]
        self.assertEqual("src/neu.txt\nsrc/value.txt", self.e.repo("diff", "--name-only", base, best))

    def test_the_eval_reads_forbidden_files_from_the_original(self):
        self.run_with(sh("echo 100000 > src/fixed/limit.txt; echo 5000 > src/value.txt"))
        self.assertEqual("discard", self.e.results()[-1]["decision"])

    def test_deleting_and_renaming_works(self):
        project = self.e.project()
        (project / "src/alt.txt").write_text("x")
        git(project, "add", "-A")
        git(project, "commit", "-qm", "alt")
        self.run_with(value(5), sh("rm src/alt.txt; mkdir -p src/tief; echo y > src/tief/neu.txt"), project=project)
        self.assertEqual(["src/fixed/limit.txt", "src/tief/neu.txt", "src/value.txt"],
                         self.e.repo("ls-tree", "-r", "--name-only", self.e.status()["best"]["commit"], "src/").split())

    def test_the_agent_sees_the_rest_but_neither_git_nor_holdout(self):
        package = self.e.package(self.e.project())
        (package / "holdout").mkdir()
        (package / "holdout/verborgen.txt").write_text("x")
        self.e.model([value(5), sh("find . | sort > src/liste.txt"), submit()])
        self.e.start(package)
        seen = self.e.at_best("src/liste.txt")
        self.assertIn("./README.md", seen)
        self.assertNotIn(".git", seen)
        self.assertNotIn("verborgen", seen)

    def test_links_do_not_bring_files_of_the_host(self):
        secret = self.e.root / "geheim.txt"
        secret.write_text("GEHEIM")
        self.run_with(value(5), sh(f"ln -s {secret} src/link.txt; ln -s {self.e.root} src/ordner; "
                                   f"rm -r src/fixed; ln -s {self.e.root} src/fixed"))
        self.assertEqual("5", self.e.at_best())
        self.assertEqual(["src/fixed/limit.txt", "src/value.txt"],
                         self.e.repo("ls-tree", "-r", "--name-only", self.e.status()["best"]["commit"], "src/").split())
        self.assertEqual("GEHEIM", secret.read_text())

    def test_a_result_that_is_too_large_is_refused_with_the_reason(self):
        self.run_with(value(5), sh("head -c 260000000 /dev/zero > src/gross.bin"))
        last = self.e.results()[-1]
        self.assertEqual("discard", last["decision"])
        self.assertIn("MB", last["notes"])

    def test_uncommitted_changes_need_a_decision(self):
        project = self.e.project()
        (project / "src/value.txt").write_text("3\n")
        (project / "src/neu.txt").write_text("neu\n")
        self.e.model()
        package = self.e.package(project)
        out = self.e.start(package, code=1)
        self.assertIn("changes=with-changes", out)
        self.assertIn("changes=only-committed", out)
        self.e.start(package, "--only-committed")
        self.assertEqual((1, "1"), (self.e.status()["best"]["score"], self.e.at_best()))
        self.e.start(package, "--with-changes")
        self.assertEqual((3, "3", "neu"), (self.e.status()["best"]["score"], self.e.at_best(), self.e.at_best("src/neu.txt")))
        self.assertEqual("M src/value.txt\n?? src/neu.txt", git(project, "status", "--porcelain"))

    def test_a_folder_without_git_is_copied_back_only_after_yes(self):
        project = self.run_with(value(5), sh("echo neu > src/neu.txt"), project=self.e.project(with_git=False))
        self.assertFalse((project / ".git").exists())
        out = self.e.loop("apply", input="n\n", code=None)
        self.assertIn("+5", out)
        self.assertEqual("1", (project / "src/value.txt").read_text().strip())
        self.assertFalse((project / "src/neu.txt").exists())
        self.e.loop("apply", input="j\n")
        self.assertEqual(("5", "neu"), tuple((project / f"src/{n}.txt").read_text().strip() for n in ("value", "neu")))

    def test_a_folder_that_changed_meanwhile_is_not_overwritten(self):
        project = self.run_with(value(5), project=self.e.project(with_git=False))
        (project / "src/value.txt").write_text("von Hand\n")
        self.assertIn("src/value.txt", self.e.loop("apply", "--yes", code=1))
        self.assertEqual("von Hand\n", (project / "src/value.txt").read_text())

    def test_without_a_project_the_package_brings_the_start(self):
        package = self.e.package(None)
        self.e.files(package / "start")
        self.e.model([value(5), submit()])
        self.e.start(package)
        self.assertEqual("5", self.e.at_best())
        self.assertIn("--to", self.e.loop("apply", "--yes", code=1))
        self.e.loop("apply", "--yes", "--to", self.e.root / "ziel")
        self.assertEqual("5", (self.e.root / "ziel/src/value.txt").read_text().strip())
        self.assertEqual("1", (package / "start/src/value.txt").read_text().strip())


if __name__ == "__main__":
    unittest.main()
