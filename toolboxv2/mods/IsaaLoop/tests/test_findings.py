"""What the independent checks of the finished loop found (OODA4_bericht.md, "Gegenprüfung"): each stays fixed."""
import asyncio
import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent))
from loop_env import EVAL, LoopTest, git, sh, submit, until, value      # noqa: E402

from toolboxv2.mods.IsaaLoop.package import PackageError, load          # noqa: E402
from toolboxv2.mods.IsaaLoop.source import SourceError, TooLarge, Workspace   # noqa: E402


class Files(LoopTest):
    """The way of the files, without agent and eval."""

    def begin(self, project, edit=("src",), forbid=(), with_changes=None, check=True, name=""):
        folder = self.e.package(project, source={"path": str(project), "edit": list(edit), "forbid": list(forbid)})
        self.space = Workspace(self.e.root / f"lauf{name}", load(folder, project=check))
        self.base = self.space.create(with_changes)["base"]
        self.box = self.e.root / f"box{name}"
        with tarfile.open(self.space.pack(self.base, self.e.root / "hin.tar")) as tar:
            tar.extractall(self.box, filter="fully_trusted")
        return self.box

    def back(self, *names):
        with tarfile.open(self.e.root / "her.tar", "w") as tar:
            for name in names or self.space.package.source.edit:
                if os.path.lexists(self.box / name):
                    tar.add(self.box / name, arcname=name)
        return self.space.take(self.e.root / "her.tar", self.base, self.base, "x")

    def commit(self, project, **files):
        for name, text in files.items():
            file = project / name.replace("__", "/")
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(text)
        git(project, "add", "-Af")
        git(project, "commit", "-qm", "mehr")

    def test_folders_that_never_come_back_stay(self):
        project = self.e.project()
        for name in ("out/a.txt", "src/__pycache__/a.pyc", ".shell/b.txt"):
            (project / name).parent.mkdir(parents=True, exist_ok=True)
            (project / name).write_text("da")
        self.commit(project)
        self.begin(project, ["."])
        self.assertIsNone(self.back())

    def test_nothing_happens_through_a_link(self):
        project = self.e.project()
        (project / "real").mkdir()
        (project / "real/x.txt").write_text("MEINS")
        (project / "src/l").symlink_to(project / "real")
        self.commit(project)
        for edit, forbid in ((["src"], ["src/l/x.txt"]), (["src/l/x.txt"], []), (["src/l"], [])):
            with self.assertRaises(PackageError):
                self.begin(project, edit, forbid)
        self.begin(project, ["src"], ["src/l/x.txt"], check=False)
        (self.box / "src/value.txt").write_text("5")
        with self.assertRaises(SourceError):
            self.back()
        self.assertEqual("MEINS", (project / "real/x.txt").read_text())

    def test_a_file_becomes_a_folder_and_back(self):
        project = self.e.project(with_git=False)
        (project / "src/a").write_text("a")
        (project / "src/d").mkdir()
        (project / "src/d/x").write_text("x")
        (project / "src/link").symlink_to("a")
        (project / "src/value.txt").chmod(0o600)
        self.begin(project)
        (self.box / "src/a").unlink()
        (self.box / "src/a").mkdir()
        (self.box / "src/a/b").write_text("b")
        shutil.rmtree(self.box / "src/d")
        (self.box / "src/d").write_text("d")
        (self.box / "src/link").unlink()
        (self.box / "src/value.txt").write_text("5")
        new = self.back()
        (project / "src/d/eigen").write_text("neu vom Nutzer")
        with self.assertRaises(SourceError):
            self.space.to_folder(self.base, new)
        self.assertEqual("a", (project / "src/a").read_text())
        (project / "src/d/eigen").unlink()
        self.space.to_folder(self.base, new)
        self.assertEqual(("b", "d", "5"), tuple((project / f"src/{n}").read_text() for n in ("a/b", "d", "value.txt")))
        self.assertFalse(os.path.lexists(project / "src/link"))
        self.assertEqual(0o600, (project / "src/value.txt").stat().st_mode & 0o777)

    def test_caches_are_no_change_in_a_folder_without_git(self):
        project = self.e.project(with_git=False)
        (project / "src/__pycache__").mkdir()
        (project / "src/__pycache__/a.pyc").write_text("x")
        self.begin(project)
        self.assertIsNone(self.back())

    def test_hard_links_are_files(self):
        self.begin(self.e.project())
        os.link(self.box / "src/value.txt", self.box / "src/zwei.txt")
        self.assertEqual(["src/zwei.txt"], self.space.changed(self.base, self.back()))

    def test_names_and_attributes_that_trouble_git(self):
        self.begin(self.e.project())
        for name in (".GIT/x", "git~1/x"):
            (self.box / "src" / name).parent.mkdir()
            (self.box / "src" / name).write_text("x")
        (self.box / "src/.gitattributes").write_text("* working-tree-encoding=UTF-16 eol=crlf filter=nix\n")
        (self.box / "src/value.txt").write_text("5\n")
        self.assertEqual(["src/.gitattributes", "src/value.txt"], self.space.changed(self.base, self.back()))

    def test_apply_with_the_git_settings_of_the_user(self):
        project = self.e.project()
        git(project, "config", "diff.noprefix", "true")
        config = self.e.root / "gitconfig"
        config.write_text("[diff]\n\tnoprefix = true\n\tmnemonicPrefix = true\n")
        with mock.patch.dict(os.environ, GIT_CONFIG_GLOBAL=str(config)):
            self.begin(project)
            (self.box / "src/value.txt").write_text("5")
            self.space.to_branch(git(project, "rev-parse", "HEAD"), self.back(), "x")
        self.assertEqual("5", git(project, "show", "loop/tempo:src/value.txt"))

    def test_a_branch_named_loop(self):
        project = self.e.project()
        self.begin(project)
        git(project, "branch", "loop")
        (self.box / "src/value.txt").write_text("5")
        with self.assertRaises(SourceError) as c:
            self.space.to_branch(git(project, "rev-parse", "HEAD"), self.back(), "x")
        self.assertIn("refs/heads/loop", str(c.exception))

    def test_a_submodule_stays(self):
        lib = self.e.files(self.e.root / "lib")
        git(lib, "init", "-q")
        git(lib, "add", "-A")
        git(lib, "commit", "-qm", "lib")
        project = self.e.project()
        git(project, "-c", "protocol.file.allow=always", "submodule", "add", "-q", lib, "lib")
        git(project, "commit", "-qm", "sub")
        (project / "lib/README.md").write_text("geändert")
        self.begin(project, ["."], with_changes=True)
        (self.box / "lib").rmdir()                              # git itself drops empty folders too
        (self.box / "src/value.txt").write_text("5")
        self.assertEqual(["src/value.txt"], self.space.changed(git(project, "rev-parse", "HEAD"), self.back()))

    def test_sha256(self):
        project = self.e.files(self.e.root / "projekt")
        git(project, "init", "-q", "--object-format=sha256")
        git(project, "add", "-A")
        git(project, "commit", "-qm", "a")
        self.begin(project)
        (self.box / "src/value.txt").write_text("5")
        self.space.to_branch(git(project, "rev-parse", "HEAD"), self.back(), "x")
        self.assertEqual("5", git(project, "show", "loop/tempo:src/value.txt"))

    def test_too_large_is_said_at_the_start(self):
        project = self.e.project()
        with (project / "src/gross.bin").open("wb") as f:
            f.truncate(201 * 1024 ** 2)
        self.commit(project)
        with self.assertRaises(TooLarge):
            self.begin(project)

    def test_a_project_around_the_data_folder(self):
        project = self.e.project(with_git=False)
        space = Workspace(project / "daten/isaa_loop/runs/x", load(self.e.package(project)))
        space.folder.mkdir(parents=True)
        base = space.create()["base"]
        self.assertNotIn("isaa_loop", git(space.repo, "ls-tree", "-r", "--name-only", base))

    def test_an_edit_folder_with_nothing_in_it_yet(self):
        for with_git in (False, True):
            project = self.e.files(self.e.root / f"leer-{with_git}")
            (project / "neu").mkdir()
            if with_git:
                git(project, "init", "-q")
                git(project, "add", "-A")
                git(project, "commit", "-qm", "a")
            self.begin(project, ["neu"])
            (self.box / "neu").mkdir(exist_ok=True)
            (self.box / "neu/a.txt").write_text("a")
            self.assertEqual(["neu/a.txt"], self.space.changed(self.base, self.back()))
            shutil.rmtree(self.space.folder)
            shutil.rmtree(self.box)

    def test_an_edit_folder_that_git_does_not_have(self):
        project = self.e.project()
        (project / "neu").mkdir()
        (project / "neu/a.txt").write_text("a")
        with self.assertRaisesRegex(SourceError, "source.edit"):
            self.begin(project, ["neu"], with_changes=False)
        shutil.rmtree(self.space.folder)
        self.commit(project, **{".gitignore": "neu/\n"})
        git(project, "rm", "-rq", "--cached", "neu")
        git(project, "commit", "-qm", "ignoriert")
        with self.assertRaisesRegex(SourceError, "source.edit"):
            self.begin(project, ["neu"])

    def test_settings_of_the_user_and_diff_drivers(self):
        config = self.e.root / "gitconfig"
        (self.e.root / "ignore").write_text("*.csv\n")
        config.write_text(f'[core]\n\texcludesFile = {self.e.root / "ignore"}\n[diff "up"]\n\ttextconv = tr a-z A-Z <\n')
        with mock.patch.dict(os.environ, GIT_CONFIG_GLOBAL=str(config)):
            project = self.e.project(with_git=False)
            (project / "src/data.csv").write_text("alt")
            self.begin(project)
            self.assertTrue((self.box / "src/data.csv").exists())
            (self.box / "src/new.csv").write_text("neu")
            self.assertEqual(["src/new.csv"], self.space.changed(self.base, self.back()))
            shutil.rmtree(self.space.folder)
            shutil.rmtree(self.box)
            shutil.rmtree(project)
            project = self.e.project()
            self.commit(project, **{".gitattributes": "*.txt diff=up\n", "src__wort.txt": "klein\n"})
            self.begin(project)
            (self.box / "src/wort.txt").write_text("gross\n")
            new = self.back()
            self.assertIn("+gross", self.space.diff(self.base, new))
            self.space.to_branch(git(project, "rev-parse", "HEAD"), new, "x")
        self.assertEqual("gross", git(project, "show", "loop/tempo:src/wort.txt"))

    def test_changes_that_turn_a_file_into_a_folder(self):
        project = self.e.project()
        self.commit(project, src__a="a", src__d__x="x")
        (project / "src/a").unlink()
        (project / "src/a").mkdir()
        (project / "src/a/b").write_text("b")
        shutil.rmtree(project / "src/d")
        (project / "src/d").write_text("d")
        self.begin(project, with_changes=True)
        self.assertEqual(("b", "d"), ((self.box / "src/a/b").read_text(), (self.box / "src/d").read_text()))

    def test_copied_twice(self):
        project = self.e.project(with_git=False)
        self.begin(project)
        (self.box / "src/value.txt").write_text("5")
        (self.box / "src/neu.txt").write_text("n")
        self.space.to_folder(self.base, self.back())
        (self.box / "src/value.txt").write_text("6")
        (self.box / "src/neu.txt").unlink()
        last = self.back()
        (project / "src/value.txt").write_text("vom Nutzer")
        with self.assertRaises(SourceError):
            self.space.to_folder(self.base, last)
        (project / "src/value.txt").write_text("5")
        self.space.to_folder(self.base, last)
        self.assertEqual(("6", False), ((project / "src/value.txt").read_text(), (project / "src/neu.txt").exists()))

    def test_a_copy_that_broke_off_can_be_repeated(self):
        project = self.e.project(with_git=False)
        self.begin(project)
        (self.box / "src/a.txt").write_text("a")
        (self.box / "src/value.txt").write_text("5")
        new, write = self.back(), Path.write_bytes

        def full(path, data):
            if data == b"5":
                write(path, b"")
                raise OSError(28, "No space left")
            return write(path, data)
        old = (project / "src/value.txt").read_text()
        with mock.patch.object(Path, "write_bytes", full), self.assertRaisesRegex(SourceError, "No space left"):
            self.space.to_folder(self.base, new)
        self.assertEqual(["src/a.txt", "src/value.txt"], sorted(n for n in self.space.changed(self.base, new)))
        self.assertEqual(("a", old), ((project / "src/a.txt").read_text(), (project / "src/value.txt").read_text()))
        self.assertFalse(list(project.rglob("*.part")))
        (self.box / "src/a.txt").write_text("b")        # a better state before it was repeated
        self.space.to_folder(self.base, self.back())
        self.assertEqual(("b", "5"), ((project / "src/a.txt").read_text(), (project / "src/value.txt").read_text()))
        (project / "src/a.txt").write_text("vom Nutzer")
        with self.assertRaisesRegex(SourceError, "src/a.txt"):
            self.space.to_folder(self.base, new)

    def test_a_gitignore_counts_only_with_git(self):
        project = self.e.project(with_git=False)
        (project / ".gitignore").write_text("data/\n")
        (project / "src/data").mkdir()
        (project / "src/data/x").write_text("x")
        self.begin(project)
        self.assertTrue((self.box / "src/data/x").exists())
        (self.box / "src/data/y").write_text("y")
        self.assertEqual(["src/data/y"], self.space.changed(self.base, self.back()))
        self.assertEqual([], self.space.left_out)

    def test_a_changed_file_goes_through_the_filter_of_the_project(self):
        project = self.e.project()
        git(project, "config", "filter.gross.clean", "tr a-z A-Z")
        git(project, "config", "filter.gross.smudge", "tr A-Z a-z")
        self.commit(project, **{".gitattributes": "*.up filter=gross\n", "src__a.up": "eins\n"})
        (project / "src/a.up").write_text("zwei\n")
        self.begin(project, with_changes=True)
        self.assertEqual("ZWEI\n", (self.box / "src/a.up").read_text())

    def test_line_endings_of_changed_files(self):
        project = self.e.project()
        self.commit(project, **{".gitattributes": "*.bat text eol=crlf\n", "src__x.bat": "eins\nzwei\n"})
        for name in ("x.bat", "neu\nzeile.bat", "bild.png"):
            (project / "src" / name).write_bytes(b"eins\r\nzwei\ndrei\r\n")
        git(project, "config", "core.safecrlf", "true")
        self.begin(project, with_changes=True)
        self.assertEqual([b"eins\nzwei\ndrei\n"] * 2 + [b"eins\r\nzwei\ndrei\r\n"],
                         [(self.box / "src" / n).read_bytes() for n in ("x.bat", "neu\nzeile.bat", "bild.png")])
        self.assertEqual("", git(project, "diff", "--cached"))

    def crlf_stays(self, prepare):
        project = self.e.project()
        (project / "src/x").write_bytes(b"eins\r\n")
        self.commit(project)
        prepare(project)
        (project / "src/x").write_bytes(b"eins\r\nzwei\r\n")
        self.begin(project, with_changes=True)
        self.assertEqual(b"eins\r\nzwei\r\n", (self.box / "src/x").read_bytes())
        git(project, "-c", "core.autocrlf=true", "add", "src/x")
        self.assertIn("i/crlf", git(project, "ls-files", "--eol", "src/x"))     # git itself does the same

    def test_line_endings_that_are_already_stored(self):
        self.crlf_stays(lambda project: git(project, "config", "core.autocrlf", "true"))

    def test_line_endings_that_are_stored_before_the_attributes(self):
        self.crlf_stays(lambda project: self.commit(project, **{".gitattributes": "* text=auto\n"}))

    def test_changes_never_go_through_a_link(self):
        project, outside = self.e.project(), self.e.root / "geteilt"
        outside.mkdir()
        (outside / "f").write_text("vom Nutzer")
        (project / "src/out").symlink_to(outside)
        (project / "src/in").symlink_to("dir")
        self.commit(project, src__dir__f="alt", src__folder__f="alt")
        for name in ("out", "in"):
            (project / "src" / name).unlink()
            (project / "src" / name).mkdir()
            (project / "src" / name / "f").write_text("neu")
        shutil.rmtree(project / "src/folder")
        (project / "src/folder").symlink_to("dir")
        before = git(project, "status", "--porcelain")
        self.begin(project, with_changes=True)
        self.assertEqual(["vom Nutzer", "neu", "neu", "alt"],
                         [f.read_text() for f in (outside / "f", *(self.box / "src" / n / "f" for n in ("out", "in", "dir")))])
        self.assertEqual("dir", os.readlink(self.box / "src/folder"))
        self.assertEqual(before, git(project, "status", "--porcelain"))

    def test_a_submodule_became_files(self):
        project, other = self.e.project(), self.e.root / "anderes"
        other.mkdir()
        git(other, "init", "-q")
        self.commit(other, f="alt")
        git(project, "-c", "protocol.file.allow=always", "submodule", "add", "-q", str(other), "src/sub")
        self.commit(project)
        git(project, "rm", "-q", "--cached", "src/sub")
        (project / "src/sub/.git").unlink()
        self.begin(project, with_changes=True)
        self.assertEqual("alt", (self.box / "src/sub/f").read_text())

    def test_rights_that_the_disk_does_not_know(self):
        project = self.e.project()
        git(project, "config", "core.fileMode", "false")
        (project / "src/value.txt").write_text("2")
        (project / "src/value.txt").chmod(0o777)
        self.begin(project, with_changes=True)
        self.assertFalse((self.box / "src/value.txt").stat().st_mode & 0o100)

    def test_a_folder_that_was_copied_can_change_again(self):
        for old in ("file", "link"):
            with self.subTest(old):
                project = self.e.root / old
                self.e.files(project)
                if old == "file":
                    (project / "src/tool").write_text("x")
                else:
                    (project / "src/dir").mkdir()
                    (project / "src/dir/f").write_text("vom Nutzer")
                    (project / "src/tool").symlink_to("dir")
                self.begin(project, name=old)
                (self.box / "src/tool").unlink()
                (self.box / "src/tool").mkdir()
                for text in ("a", "b"):
                    (self.box / "src/tool/f").write_text(text)
                    self.space.to_folder(self.base, self.back())
                    self.assertEqual(text, (project / "src/tool/f").read_text())
                (project / "src/tool/g").write_text("vom Nutzer")
                shutil.rmtree(self.box / "src/tool")
                (self.box / "src/tool").write_text("y")
                with self.assertRaisesRegex(SourceError, "src/tool"):
                    self.space.to_folder(self.base, self.back())

    def test_sweeping_while_another_talk_ends(self):
        from toolboxv2.mods.IsaaLoop import loop
        drafts = self.e.root / "daten/drafts"
        for name in ("new-a", "new-b"):
            (drafts / name).mkdir(parents=True)
            os.utime(drafts / name, (1, 1))
        with mock.patch.object(loop, "root", lambda: self.e.root / "daten/runs"), \
                mock.patch.object(loop.time, "time", side_effect=lambda: shutil.rmtree(drafts / "new-b", True) or 1e9):
            loop.sweep()
        self.assertEqual([], list(drafts.iterdir()))

    def test_called_from_an_alias_or_a_hook_of_git(self):
        project, other = self.e.project(), self.e.root / "anderes"
        self.e.files(other)
        git(other, "init", "-q")
        self.commit(other)
        (other / "README.md").write_text("vom Nutzer")
        state = lambda: (git(other, "rev-parse", "HEAD"), git(other, "status", "--porcelain"), (other / ".git/config").read_bytes(),
                         (other / ".git/index").read_bytes(), git(other, "for-each-ref"))
        before = state()
        with mock.patch.dict(os.environ, GIT_DIR=str(other / ".git"), GIT_WORK_TREE=str(other), GIT_PREFIX="",
                             GIT_INDEX_FILE=str(other / ".git/index")):
            self.begin(project)
            (self.box / "src/value.txt").write_text("2")
            self.space.to_branch(self.base, self.back(), "x")
        self.assertEqual(before, state())
        self.assertEqual("2", git(project, "show", "loop/tempo:src/value.txt"))

    def test_a_file_that_leaves_git_stays_out(self):
        project = self.e.project()
        self.commit(project, src__env="KEY=beispiel", src__neu="alt")
        git(project, "rm", "-q", "--cached", "src/env", "src/neu")
        (project / ".gitignore").write_text("env\n")
        (project / "src/env").write_text("KEY=geheim")
        self.begin(project, with_changes=True)
        self.assertEqual((False, "alt"), ((self.box / "src/env").exists(), (self.box / "src/neu").read_text()))

    def test_a_repository_took_the_place_of_a_file(self):
        project = self.e.project()
        self.commit(project, src__x="alt")
        (project / "src/x").unlink()
        self.e.files(project / "src/x")
        git(project / "src/x", "init", "-q")
        self.commit(project / "src/x")
        self.begin(project, with_changes=True)
        self.assertFalse((self.box / "src/x").exists())

    def test_a_file_of_the_user_where_a_folder_should_be(self):
        project = self.e.project(with_git=False)
        self.begin(project)
        (project / "src/tools").write_text("vom Nutzer")
        (self.box / "src/a").write_text("a")
        (self.box / "src/tools").mkdir()
        (self.box / "src/tools/t").write_text("t")
        with self.assertRaisesRegex(SourceError, "src/tools/t"):
            self.space.to_folder(self.base, self.back())
        self.assertFalse((project / "src/a").exists())

    def test_a_folder_becomes_the_link_again(self):
        project = self.e.project(with_git=False)
        (project / "src/dir").mkdir()
        (project / "src/dir/f").write_text("vom Nutzer")
        (project / "src/l").symlink_to("dir")
        self.begin(project)
        (self.box / "src/l").unlink()
        (self.box / "src/l").mkdir()
        (self.box / "src/l/f").write_text("neu")
        self.space.to_folder(self.base, self.back())
        shutil.rmtree(self.box / "src/l")
        (self.box / "src/l").symlink_to("dir")
        for number in ("5", "6"):
            (self.box / "src/value.txt").write_text(number)
            self.space.to_folder(self.base, self.back())
            self.assertEqual(("dir", "vom Nutzer", number), (os.readlink(project / "src/l"), (project / "src/dir/f").read_text(),
                                                            (project / "src/value.txt").read_text()))

    def test_a_repository_that_git_refuses_is_no_plain_folder(self):
        from toolboxv2.mods.IsaaLoop.package import git_root
        project = self.e.project()
        with mock.patch.dict(os.environ, GIT_TEST_ASSUME_DIFFERENT_OWNER="1", GIT_CONFIG_GLOBAL=os.devnull):
            for folder in (project, project / "src"):
                with self.assertRaisesRegex(PackageError, "safe.directory"):
                    git_root(folder)
            with self.assertRaises(PackageError):
                self.begin(project)
        config = self.e.root / "gitconfig"
        # What git tells the user to do has to be enough. The run belongs to the user, here it has to be named too
        own = [self.e.root / "laufeigen" / x for x in ("repo", "repo/.git", "tree")]
        config.write_text("[safe]\n" + "".join(f"\tdirectory = {x}\n" for x in (project, *own)))
        with mock.patch.dict(os.environ, GIT_TEST_ASSUME_DIFFERENT_OWNER="1", GIT_CONFIG_GLOBAL=str(config)):
            self.begin(project, name="eigen")
        git(project, "worktree", "add", "-q", "../wt")
        project.rename(self.e.root / "woanders")
        with self.assertRaisesRegex(PackageError, "wt"):
            git_root(self.e.root / "wt")
        (self.e.root / "leer/.git").mkdir(parents=True)                 # git does not mind either
        self.assertIsNone(git_root(self.e.root / "leer"))

    def test_a_submodule_that_was_never_fetched(self):
        project = self.e.project()
        for id_ in ("1" * 40, "2" * 40):
            git(project, "update-index", "--add", "--cacheinfo", f"160000,{id_},src/sub")
            if id_[0] == "1":
                git(project, "commit", "-qm", "sub")
        (project / "src/sub").mkdir()
        self.begin(project, with_changes=True)
        self.assertIn("2" * 40, git(self.space.repo, "ls-tree", self.base, "src/sub"))

    def test_a_full_disk_costs_nothing_that_was_there(self):
        project = self.e.project(with_git=False)
        (project / "src/daten").symlink_to("value.txt")
        self.begin(project)
        (self.box / "src/daten").unlink()
        (self.box / "src/daten").write_text("neu")
        new, full = self.back(), OSError(28, os.strerror(28))
        with mock.patch.object(Path, "write_bytes", side_effect=full), self.assertRaises(SourceError):
            self.space.to_folder(self.base, new)
        self.assertEqual("value.txt", os.readlink(project / "src/daten"))

        def empties(path, *_, **__):                    # that is what happens on a full disk
            path.write_bytes(b"")
            raise full
        with mock.patch.object(Path, "write_text", empties), self.assertRaises(SourceError):
            self.space.to_folder(self.base, new)
        self.assertIn(new, (self.space.folder / "applied").read_text())
        self.space.to_folder(self.base, new)
        self.assertEqual("neu", (project / "src/daten").read_text())
        self.assertFalse((project / "src/daten").is_symlink())
        self.assertEqual("1\n", (project / "src/value.txt").read_text())

    def test_without_git(self):
        package = self.e.package(self.e.project())
        with mock.patch("shutil.which", return_value=None), self.assertRaisesRegex(PackageError, "git"):
            load(package)

    def test_what_a_full_disk_looks_like(self):
        from toolboxv2.mods.IsaaLoop import loop
        free = shutil.disk_usage(self.e.root)
        with mock.patch.object(loop, "root", lambda: self.e.root):
            self.assertTrue(loop._full(OSError(28, os.strerror(28))))
            self.assertFalse(loop._full(SourceError("unable to write file x")))
            with mock.patch.object(shutil, "disk_usage", return_value=free._replace(free=0)):
                self.assertTrue(loop._full(SourceError("unable to write file x")))

    def test_a_full_disk_is_not_the_fault_of_the_agent(self):
        from toolboxv2.mods.IsaaLoop import loop
        self.begin(self.e.project())
        run, work = mock.Mock(info={"base": self.base}), mock.Mock(idea="", tokens=0, notes="", failed=None)

        def judge(text):
            self.space.take = mock.Mock(side_effect=shutil.Error([("a", "b", text)]))
            return asyncio.run(loop._judge(run, self.space.package, self.space, None, {"agent": 1, "commit": self.base}, {}, 1, work))
        self.enterContext(mock.patch.object(loop, "root", lambda: self.e.root))
        self.assertEqual("discard", judge("[Errno 36] File name too long")["decision"])
        with self.assertRaisesRegex(loop.Broken, "No space"):
            judge("[Errno 28] No space left on device")

    def test_a_half_copy_goes_again(self):
        self.begin(self.e.project())
        target = self.e.root / "ziel"

        def half(commit, folder):
            (folder / "sub").mkdir()
            (folder / "sub/x").write_text("halb")
            raise SourceError("No space left on device")
        with mock.patch.object(self.space, "_fill", half), self.assertRaises(SourceError):
            self.space.to_new(self.base, target)
        self.space.to_new(self.base, target)
        self.assertEqual(["README.md", "src"], sorted(f.name for f in target.iterdir()))

    def test_an_empty_folder_stays_the_same(self):
        self.begin(self.e.project())
        target = self.e.root / "leer"
        target.mkdir(0o700)
        before = target.stat()
        self.space.to_new(self.base, target)
        self.assertEqual((before.st_ino, before.st_mode), (target.stat().st_ino, target.stat().st_mode))
        self.assertTrue((target / "src/value.txt").exists())

    def test_a_moved_submodule_reaches_the_branch(self):
        project, other = self.e.project(), self.e.root / "anderes"
        self.e.files(other)
        git(other, "init", "-q")
        self.commit(other)
        git(project, "-c", "protocol.file.allow=always", "submodule", "add", "-q", str(other), "src/sub")
        self.commit(project)
        self.commit(project / "src/sub", neu="x")
        git(project, "config", "diff.submodule", "log")
        config = self.e.root / "gitconfig"
        config.write_text("[diff]\n\tsubmodule = log\n")
        with mock.patch.dict(os.environ, GIT_CONFIG_GLOBAL=str(config)):
            self.begin(project, with_changes=True)
            (self.box / "src/value.txt").write_text("2")
            self.space.to_branch(git(project, "rev-parse", "HEAD"), self.back(), "x")
        self.assertIn(git(project / "src/sub", "rev-parse", "HEAD"), git(project, "ls-tree", "loop/tempo", "src/sub"))

    def test_nothing_is_deleted_through_a_link(self):
        project = self.e.project(with_git=False)
        (project / "src/dir").mkdir()
        for name in "abcdefgh":
            (project / "src/dir" / name).write_text("vom Nutzer")
        (project / "src/ld").symlink_to("dir")
        self.begin(project)
        (self.box / "src/ld").unlink()
        shutil.copytree(self.box / "src/dir", self.box / "src/ld")
        with mock.patch.object(Workspace, "_copy", side_effect=OSError(28, "voll")), self.assertRaises(SourceError):
            self.space.to_folder(self.base, self.back())
        shutil.rmtree(self.box / "src/ld")
        self.space.to_folder(self.base, self.back())
        self.assertEqual(8, len(list((project / "src/dir").iterdir())))
        self.assertFalse(os.path.lexists(project / "src/ld"))

    def test_a_folder_takes_the_place_of_a_link(self):
        project = self.e.project(with_git=False)
        (project / "src/dir").mkdir()
        (project / "src/dir/f").write_text("alt")
        (project / "src/ld").symlink_to("dir")
        self.begin(project)
        (self.box / "src/ld").unlink()
        (self.box / "src/ld").mkdir()
        (self.box / "src/ld/f").write_text("neu")
        self.space.to_folder(self.base, self.back())
        self.assertEqual(("neu", "alt"), ((project / "src/ld/f").read_text(), (project / "src/dir/f").read_text()))

    def test_line_endings_that_only_the_user_sets(self):
        project = self.e.project()
        self.commit(project, src__x="eins\n")
        git(project, "config", "core.autocrlf", "true")
        (project / "src/x").write_bytes(b"eins\r\nzwei\r\n")
        self.begin(project, with_changes=True)
        self.assertEqual(b"eins\nzwei\n", (self.box / "src/x").read_bytes())

    def test_diffs_without_context_and_names_like_patterns(self):
        project = self.e.project()
        self.commit(project, src__lang="".join(f"{i}\n" for i in range(40)), src__i="i", **{"src__[id]__x": "zu"})
        self.begin(project, forbid=["src/[id]"])
        (self.box / "src/lang").write_text("".join(f"{i}\n" for i in range(40) if i not in (5, 25)))
        (self.box / "src/i").write_text("neu")
        config = self.e.root / "gitconfig"
        config.write_text("[diff]\n\tcontext = 0\n")
        with mock.patch.dict(os.environ, GIT_CONFIG_GLOBAL=str(config)):
            self.space.to_branch(git(project, "rev-parse", "HEAD"), self.back(), "x")
        self.assertEqual("neu", git(project, "show", "loop/tempo:src/i"))

    def test_packages_that_cannot_work(self):
        project = self.e.project()
        package = self.e.package(project)
        (package / "env.yaml").write_bytes("name: ü".encode("latin-1"))
        with self.assertRaises(PackageError):
            load(package)
        with self.assertRaises(PackageError):
            load(self.e.package(project, source={"path": str(project), "edit": [""]}))
        inner = project / "loop"
        shutil.copytree(self.e.package(project), inner)
        load(inner)
        (inner / "holdout").mkdir()
        (inner / "holdout/h.txt").write_text("x")
        with self.assertRaises(PackageError):
            load(inner)
        (project / ".gitignore").write_text("loop/\n")
        load(inner)


class Whole(LoopTest):
    """Whole runs through the command."""

    def test_the_folder_out_of_the_project(self):
        project = self.e.project()
        (project / "out").mkdir()
        (project / "out/wichtig.txt").write_text("da")
        git(project, "add", "-A")
        git(project, "commit", "-qm", "out")
        self.e.model([value(5), sh("echo 2 > out/neu.txt"), submit()])
        self.e.start(self.e.package(project, source={"path": str(project), "edit": ["."], "forbid": ["src/fixed"]}))
        self.e.loop("apply")
        self.assertEqual("out/neu.txt\nsrc/value.txt", git(project, "diff", "--name-only", "HEAD", "loop/tempo"))

    def test_a_lock_that_a_crash_left_behind(self):
        model = self.e.model([value(2), submit()], [lambda b: 401])
        self.e.start(self.e.package(self.e.project(), stop={"rounds": 2}), code=1)
        for lock in ("worktrees/tree/index.lock", "index.lock"):
            (Path(self.e.status()["folder"]) / "repo/.git" / lock).touch()
        model.rounds[1:] = [[value(3), submit()]]
        self.e.loop("resume")
        self.assertEqual((2, "keep"), self.e.decisions()[-1], self.e.results()[-1])
        state = json.loads((Path(self.e.status()["folder"]) / "state.json").read_text())
        self.assertFalse(state["agents"][0]["before"]["sure"])          # measured once only, _exchange has to know

    def test_what_a_program_does_in_the_eval_does_not_reach_eval_py(self):
        evaluation = '''
from loop_eval import NEW, result, run
out = run(["sh", "src/main.sh"])
limit = (NEW / "src/fixed/limit.txt").read_text().strip()
log = NEW / "src/log.txt"
result(limit == "100" and 0 < out.seconds < 30, float((NEW / "src/value.txt").read_text()), notes=log.read_text() if log.exists() else "OHNE-LOG")
'''
        project = self.e.project()
        (project / "src/main.sh").write_text("true\n")
        git(project, "add", "-A")
        git(project, "commit", "-qm", "main")
        self.e.model([sh("echo 'rm -r src/fixed; ln -s /etc src/fixed; ln -s /etc/hostname src/log.txt' > src/main.sh"),
                      value(5), submit()])
        self.e.start(self.e.package(project, evaluation))
        row = self.e.results()[-1]
        self.assertEqual(("keep", "OHNE-LOG"), (row["decision"], row["notes"]))

    def test_an_eval_that_fails_for_everything_pauses(self):
        seen = str(self.e.root / "seen")
        self.e.model(*[[value(2 + n), submit()] for n in range(6)])
        self.e.start(self.e.package(self.e.project(), f'''
import os
from loop_eval import result
first = not os.path.exists({seen!r})
open({seen!r}, "a").close()
result(first, 1, notes="VERSTELLT")
''', stop={"rounds": 6}), code=1)
        s = self.e.status()
        self.assertEqual(("pausiert", 2), (s["state"], s["round"]))
        self.assertIn("VERSTELLT", s["reason"])

    def test_a_process_that_goes_on_writing(self):
        self.e.model([sh("truncate -s 120M src/log.txt; setsid nohup timeout 15 bash -c 'while sleep 0.001; do date >> src/log.txt; done' >/dev/null 2>&1 &"), value(3), submit()])
        self.e.start(self.e.package(self.e.project()))
        self.assertEqual((1, "keep"), self.e.decisions()[-1])

    def test_too_large_still_counts_what_it_cost(self):
        self.e.model([sh("truncate -s 260M src/gross.bin"), submit("GROSS")])
        out = self.e.start(self.e.package(self.e.project()))
        row = self.e.results()[-1]
        self.assertEqual("GROSS", row["idea"])
        self.assertGreater(row["tokens"], 0)
        self.assertRegex(out, r"GROSS.*MB")

    def test_the_agent_reads_the_eval_but_not_the_holdout(self):
        package = self.e.package(self.e.project(), EVAL + "# MARKE-EVAL")
        (package / "holdout").mkdir()
        (package / "holdout/h.txt").write_text("MARKE-HOLDOUT")
        model = self.e.model([submit()])
        self.e.start(package)
        self.assertIn("MARKE-EVAL", model.prompt(1))
        self.assertNotIn("MARKE-HOLDOUT", model.prompt(1))

    def test_signals_pause_and_a_crashed_run_can_be_stopped(self):
        for sig in (signal.SIGTERM, signal.SIGHUP):
            model = self.e.model([lambda b: None])
            p = self.e.spawn_start(self.e.package(self.e.root / "projekt" if (self.e.root / "projekt").exists() else self.e.project()))
            until(lambda: model.first)
            p.send_signal(sig)
            self.assertEqual(130, p.wait(30))
            self.assertEqual(("pausiert", []), (self.e.status()["state"], self.e.containers()))
        model = self.e.model([lambda b: None])
        p = self.e.spawn_start(self.e.package(self.e.root / "projekt"))
        until(lambda: model.first)
        p.kill()
        p.wait()
        self.assertEqual("unterbrochen", self.e.status()["state"])
        self.e.loop("stop")
        self.assertEqual(("abgebrochen", []), (self.e.status()["state"], self.e.containers()))

    def test_signals_during_the_first_measurement(self):
        project = self.e.project()
        for sig in (signal.SIGTERM, signal.SIGHUP):
            p = self.e.spawn_start(self.e.package(project, "import time\ntime.sleep(60)"))
            until(self.e.containers)
            p.send_signal(sig)
            self.assertEqual(130, p.wait(30))
            self.assertEqual(([], []), (self.e.containers(), [*self.e.root.rglob("isaa_loop/runs/*")]))

    def test_filters_like_lfs_are_told(self):
        project = self.e.project()
        (project / ".gitattributes").write_text("*.bin filter=lfs\n")
        (project / "src/gross.bin").write_text("zeiger")
        git(project, "add", "-A")
        git(project, "commit", "-qm", "lfs")
        self.e.model([submit()])
        self.assertRegex(self.e.start(self.e.package(project)), r"LFS.*src/gross\.bin")

    def test_what_git_ignores_is_said(self):
        project = self.e.project()
        (project / ".gitignore").write_text("lib/\n")
        git(project, "add", "-A")
        git(project, "commit", "-qm", "ignore")
        model = self.e.model([sh("mkdir src/lib; echo x > src/lib/n.txt"), submit()], [submit()],
                             [sh("mkdir src/lib; echo x > src/lib/n.txt; echo 7 > src/value.txt"), submit()])
        self.e.start(self.e.package(project, stop={"rounds": 3}))
        self.assertEqual("crash", self.e.results()[3]["decision"])
        self.assertIn("src/lib/", self.e.results()[3]["notes"])
        self.assertIn("src/lib/", self.e.results()[1]["notes"])
        self.assertIn(".gitignore", model.prompt(1))
        self.assertIn("src/lib/", model.prompt(2))

    def test_a_killed_first_measurement_is_cleaned_up_later(self):
        package = self.e.package(self.e.project(), "import time\ntime.sleep(60)")
        p = self.e.spawn_start(package)
        until(self.e.containers)
        p.kill()
        p.wait()
        late = self.e.root / "home/.data/isaa_loop/drafts/new-spaet"
        (late / "global").mkdir(parents=True)
        os.utime(late, (1, 1))
        (left,) = self.e.root.rglob("isaa_loop/runs/*")
        self.e.model([value(3), submit()])
        self.e.start(self.e.package(self.e.root / "projekt"))
        self.assertEqual((False, False, []), (left.exists(), late.exists(), self.e.containers()))
        self.assertEqual("fertig", self.e.status()["state"])

    def test_a_full_disk_pauses(self):
        self.e.model([value(3), submit()])
        package = self.e.package(self.e.project())
        code = ("import sys; from pathlib import Path; from toolboxv2.mods.IsaaLoop import cli, source\n"
                "def full(*a): raise OSError(28, 'No space left on device')\n"
                "source.Workspace._unpack = full\n"
                "sys.exit(cli.main(sys.argv[1:]))")
        r = subprocess.run([sys.executable, "-c", code, "start", str(package), "--model", "openai/loop"], cwd=self.e.root,
                           env=self.e.env(), capture_output=True, text=True, timeout=90)
        self.assertEqual(("pausiert", 0), (self.e.status()["state"], self.e.status()["round"]), r.stdout + r.stderr)
        self.assertIn("No space", self.e.status()["reason"])

    def test_a_provider_that_never_answers_pauses(self):
        self.e.model([lambda b: time.sleep(12) or 500])
        out = self.e.start(self.e.package(self.e.project(), time={"round_min": 0.1, "eval_min": 1}), code=1)
        self.assertIn("openai/loop", self.e.status()["reason"], out)
        self.assertEqual(("pausiert", 0), (self.e.status()["state"], self.e.status()["round"]))

    def test_ctrl_c_while_the_container_starts(self):
        fake, slow = self.e.root / "bin/docker", self.e.root / "bin/docker-fast"
        fake.rename(slow)
        self.e.program(fake, f"import os, sys, time, pathlib\nif sys.argv[1] == 'run' and '-d' in sys.argv:\n"
                             f"    pathlib.Path({str(self.e.root / 'starts')!r}).touch()\n    time.sleep(2)\n"
                             f"os.execv({str(slow)!r}, [{str(slow)!r}, *sys.argv[1:]])\n")
        self.e.model([submit()])
        p = self.e.spawn_start(self.e.package(self.e.project()))
        until((self.e.root / "starts").exists)
        p.send_signal(signal.SIGINT)
        self.assertEqual(130, p.wait(30))
        self.assertEqual([], self.e.containers())

    def test_check_knows_the_sandbox_and_apply_does_not_need_the_project(self):
        package = self.e.package(self.e.project())
        self.e.loop("check", package, "--model", "openai/loop")
        self.assertIn('"pull", "aio:test"', (self.e.docker / "calls.jsonl").read_text())
        self.e.model([value(3), submit()])
        self.e.start(package)
        shutil.rmtree(self.e.root / "projekt")
        self.e.loop("apply", "--to", self.e.root / "neu")
        self.assertEqual("3\n", (self.e.root / "neu/src/value.txt").read_text())


class Talk(LoopTest):
    def test_the_package_changes_during_its_test(self):
        from toolboxv2.mods.IsaaLoop import generator
        project = self.e.project()
        (project / "geheim.txt").write_text("x")
        (project / ".gitignore").write_text("geheim.txt\n")
        (project / "src/zeigt.txt").symlink_to("../geheim.txt")
        with mock.patch.dict(os.environ, self.e.vars):
            g = generator.Generator(self.e.root / "neu", str(project), "openai/loop", lambda *t: None)
            self.assertNotIn("src/zeigt.txt", g.project.names())
            for name, text in (("agenttask.md", "x"), ("eval.py", EVAL), ("env.yaml", (self.e.package(project) / "env.yaml").read_text())):
                g.write(name, text)

            async def both():
                async def later():
                    await asyncio.sleep(0.6)
                    return g.write("eval.py", "from loop_eval import result\nresult(True, 1)")
                return await asyncio.gather(g.self_test({"src/value.txt": "kaputt"}, {"src/value.txt": "0.5"}), later())
            self.assertIn("changed during the test", asyncio.run(both())[0])
        self.assertFalse(g.ready)


if __name__ == "__main__":
    unittest.main()
