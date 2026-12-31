"""Flow auto_git_commit: gelöschte Dateien, abgelehnte Commits. Handprüfung: Datei löschen, Flow starten, `git show` und den Text für das
Modell ansehen. Echt sind der Flow und Git, ersetzt ist nur isaa (Grenze zum LLM)."""
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import toolboxv2
from toolboxv2.flows.isaa import auto_git_commit
from toolboxv2.tests.a_util import async_test


class FakeIsaa:
    def __init__(self):
        self.seen = ""

    async def get_agent(self, _name):
        return SimpleNamespace(amd=SimpleNamespace(system_message=""))

    async def mini_task_completion(self, mini_task, **_):
        self.seen = mini_task
        return "msg"


class TestDeletedFiles(unittest.TestCase):
    def setUp(self):
        self.repo = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.repo, ignore_errors=True)
        self.git("init", "-q")
        for key, value in (("user.name", "t"), ("user.email", "t@example.com"), ("core.hooksPath", "no-hooks"),
                           ("commit.gpgsign", "false"), ("core.excludesFile", "none")):
            self.git("config", key, value)
        for name in ("weg.txt", "bleibt.txt"):
            (self.repo / name).write_text(f"{name}\n")
        self.git("add", ".")
        self.git("commit", "-qm", "start")
        self.isaa = FakeIsaa()

    def git(self, *args):
        return subprocess.run(["git", *args], cwd=self.repo, capture_output=True, text=True, check=True).stdout

    @async_test
    async def run_flow(self, push=False):
        app = SimpleNamespace(get_mod=lambda _name: self.isaa, debug_rains=lambda e: self.fail(repr(e)))
        with patch.object(toolboxv2, "tb_root_dir", self.repo / "toolboxv2"):    # der Flow nimmt den Ordner darüber
            return await auto_git_commit.run(app, None, push=push)

    def committed(self):
        return self.git("show", "--name-status", "--format=%s").split()

    def test_deleted_on_disk_is_shown_and_committed(self):
        (self.repo / "weg.txt").unlink()
        (self.repo / "bleibt.txt").write_text("neu\n")
        self.run_flow()
        self.assertIn("Deleted file: weg.txt", self.isaa.seen)
        self.assertEqual(self.committed(), ["msg", "M", "bleibt.txt", "D", "weg.txt"])
        self.assertEqual(self.git("status", "--short"), "")

    def test_only_a_deletion_makes_a_commit(self):
        (self.repo / "weg.txt").unlink()
        self.assertTrue(self.run_flow()["success"])
        self.assertEqual(self.committed(), ["msg", "D", "weg.txt"])

    def test_deleted_with_git_rm_is_shown(self):
        self.git("rm", "-q", "weg.txt")
        (self.repo / "bleibt.txt").write_text("neu\n")
        self.run_flow()
        self.assertIn("Deleted file: weg.txt", self.isaa.seen)
        self.assertEqual(self.committed(), ["msg", "M", "bleibt.txt", "D", "weg.txt"])

    def test_taken_out_of_git_stays_out(self):
        """git rm --cached: die Datei liegt noch da und darf nicht wieder hineinkommen."""
        self.git("rm", "-q", "--cached", "weg.txt")
        self.run_flow()
        self.assertIn("Deleted file: weg.txt", self.isaa.seen)
        self.assertEqual(self.committed(), ["msg", "D", "weg.txt"])
        self.assertTrue((self.repo / "weg.txt").exists())

    def test_unversioned_files_stay_out(self):
        """Gewollt (Owner, 30.12.2026)."""
        (self.repo / "neu.txt").write_text("neu\n")
        (self.repo / "weg.txt").unlink()
        self.run_flow()
        self.assertNotIn("neu.txt", self.isaa.seen)
        self.assertEqual(self.git("status", "--short"), "?? neu.txt\n")

    def install_hook(self, text):
        hook = self.repo / "no-hooks" / "pre-commit"
        hook.parent.mkdir()
        hook.write_text(text)
        hook.chmod(0o755)

    def test_refused_commit_is_an_error_and_not_pushed(self):
        remote = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, remote, ignore_errors=True)
        self.git("init", "-q", "--bare", str(remote))
        self.git("remote", "add", "origin", str(remote))
        self.git("push", "-qu", "origin", "HEAD")
        (self.repo / "vorher.txt").write_text("x\n")
        self.git("add", ".")
        self.git("commit", "-qm", "noch nicht oben")
        self.install_hook("#!/bin/sh\necho das darf nicht rein >&2\nexit 1\n")
        (self.repo / "bleibt.txt").write_text("neu\n")
        done = self.run_flow(push=True)
        self.assertFalse(done["success"])
        self.assertIn("das darf nicht rein", done["error"])
        self.assertEqual(self.committed()[:3], ["noch", "nicht", "oben"])
        self.assertNotEqual(self.git("rev-parse", "HEAD"), self.git("rev-parse", "@{u}"), "trotzdem hochgeladen")
        self.assertEqual((self.repo / "bleibt.txt").read_text(), "neu\n")

    @unittest.skipIf(sys.platform == "win32", "Git fuer Windows bringt bash als sh mit")
    def test_hooks_of_the_project_never_refuse(self):
        """Die Pruefungen fehlen hier alle: Das steht in der Nachricht, der Commit geht durch. Auch mit dash als sh."""
        source = Path(toolboxv2.__file__).parents[1] / ".github" / "hooks"
        shutil.copytree(source, self.repo / ".github" / "hooks")
        self.git("config", "--unset", "core.hooksPath")
        subprocess.run(["bash", ".github/hooks/setup_hooks.sh"], cwd=self.repo, check=True, capture_output=True)
        (self.repo / "bleibt.txt").write_text("neu\n")
        with patch.dict("os.environ", {"PATH": "/usr/bin:/bin"}):
            self.assertTrue(self.run_flow()["success"])
        self.assertIn("Ruff❌", self.git("log", "-1", "--format=%B"))


if __name__ == "__main__":
    unittest.main()
