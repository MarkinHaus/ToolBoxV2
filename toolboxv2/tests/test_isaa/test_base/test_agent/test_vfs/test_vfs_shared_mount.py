"""/global: die Dateiliste liegt einmal je Prozess, jeder Agent sieht sie wie eine eigene."""
import copy
import gc
import os
import random
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from toolboxv2.mods.isaa.base.Agent.sub_agent import SubAgentVFS
from toolboxv2.mods.isaa.base.Agent.vfs_v2 import SharedMount, VirtualFileSystemV2
from toolboxv2.mods.isaa.base.patch.mount_poll_registry import MountWatcher


class Base(unittest.TestCase):
    MOUNT = "/daten"                                   # nicht /global: das haengt am echten Datenordner

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve() / "d"
        for i in range(6):
            self.disk(f"o{i % 2}/f{i}.md", f"Inhalt {i}")

    def disk(self, rel, text):
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
        return p

    def vfs(self, name="a", shared=True):
        v = VirtualFileSystemV2(session_id="s", agent_name=name)
        self.assertTrue(v.mount(str(self.root), self.MOUNT, shared=shared, poll=False)["success"])
        return v

    def poll(self, *vfss, **changes):
        w = MountWatcher(str(self.root))
        for v in vfss:
            w._subscribers.add(v)
        w._dispatch_changes({str(self.root / k): v for k, v in changes.pop("changes").items()})


class TestShared(Base):
    def test_agents_hold_no_entries_of_their_own(self):
        a, b = self.vfs("a"), self.vfs("b")
        a.build_context_string(), b.ls(self.MOUNT, recursive=True), list(a.files.items())
        for v in (a, b):
            self.assertEqual([p for p, _ in v.files.own_items() if p.startswith(self.MOUNT)], [])
            self.assertEqual(sum(p.startswith(self.MOUNT) for p in v.files), 6)
        self.assertEqual(len(SharedMount.for_folder(str(self.root))), 1)

    def test_own_state_stays_own(self):
        a, b, p = self.vfs("a"), self.vfs("b"), f"{self.MOUNT}/o0/f0.md"
        a.open(p)
        self.assertIn("Inhalt 0", a.build_context_string())
        self.assertNotIn("Inhalt 0", b.build_context_string())
        self.assertEqual((a.files[p].state, b.files[p].state, b.files[p].is_loaded), ("open", "closed", False))

    def test_held_object_keeps_its_state(self):
        a, p = self.vfs(), f"{self.MOUNT}/o0/f0.md"
        f = a.files[p]
        f.state = "open"
        f.view_start = 3
        self.assertEqual((a.files[p].state, a.files[p].view_start), ("open", 3))

    def test_changes_on_disk_reach_all(self):
        a, b, p = self.vfs("a"), self.vfs("b"), f"{self.MOUNT}/o0/f0.md"
        a.read(p)
        os.utime(self.disk("o0/f0.md", "viel laenger als vorher"), (2e9, 2e9))
        self.disk("neu/x.md", "x")
        (self.root / "o1/f1.md").unlink()
        self.poll(a, b, changes={"o0/f0.md": "modified", "neu/x.md": "created", "o1/f1.md": "deleted"})
        for v in (a, b):
            self.assertEqual(v.read(p)["content"], "viel laenger als vorher")
            self.assertTrue(v._is_directory(f"{self.MOUNT}/neu"))
            self.assertEqual(v.read(f"{self.MOUNT}/neu/x.md")["content"], "x")
            self.assertFalse(v._is_file(f"{self.MOUNT}/o1/f1.md"))
            self.assertIn("x.md", v.build_context_string())

    def test_unsaved_work_survives_a_change_from_outside(self):
        a, p = self.vfs(), f"{self.MOUNT}/o0/f0.md"
        a.files[p].content = "meins"
        os.utime(self.disk("o0/f0.md", "fremd"), (2e9, 2e9))
        self.poll(a, changes={"o0/f0.md": "modified"})
        self.assertEqual(a.files[p].content, "meins")

    def test_removed_only_here(self):
        a, b, p = self.vfs("a"), self.vfs("b"), f"{self.MOUNT}/o0/f0.md"
        n = len(a.files)
        del a.files[p]                                 # Datei liegt noch auf der Platte
        self.assertEqual((p in a.files, len(a.files), p in list(a.files)), (False, n - 1, False))
        self.assertNotIn("f0.md", [x["name"] for x in a.ls(f"{self.MOUNT}/o0")["contents"]])
        self.assertIn(p, b.files)
        os.utime(self.disk("o0/f0.md", "wieder da"), (2e9, 2e9))
        self.poll(a, b, changes={"o0/f0.md": "modified"})
        self.assertIn(p, a.files)

    def test_delete_is_gone_for_all(self):
        a, b, p = self.vfs("a"), self.vfs("b"), f"{self.MOUNT}/o0/f0.md"
        self.assertTrue(a.delete(p)["success"])
        self.assertFalse(p in a.files or p in b.files)

    def test_late_change_does_not_bring_a_deleted_file_back(self):
        a, p = self.vfs(), f"{self.MOUNT}/o0/f0.md"
        f = a.files[p]
        a.delete(p)
        f.state = "open"
        self.assertNotIn(p, a.files)

    def test_unmount_and_remount(self):
        a, b = self.vfs("a"), self.vfs("b")
        a.unmount(self.MOUNT)
        self.assertEqual([p for p in list(a.files) + list(a.directories) if p.startswith(self.MOUNT)], [])
        self.assertEqual(sum(p.startswith(self.MOUNT) for p in b.files), 6)
        self.assertTrue(a.mount(str(self.root), self.MOUNT, shared=True, poll=False)["success"])
        self.assertEqual(a.ls(self.MOUNT, recursive=True), b.ls(self.MOUNT, recursive=True))

    def test_refresh_finds_what_no_poll_saw(self):
        a, b = self.vfs("a"), self.vfs("b")
        a.read(f"{self.MOUNT}/o0/f0.md")
        self.disk("o0/spaet.md", "spaet")
        (self.root / "o0/f0.md").unlink()
        a.refresh_mount(self.MOUNT)
        for v in (a, b):
            self.assertIn(f"{self.MOUNT}/o0/spaet.md", v.files)
            self.assertNotIn(f"{self.MOUNT}/o0/f0.md", v.files)

    def test_tree_text_is_built_once_for_all(self):
        a, b = self.vfs("a"), self.vfs("b")
        text = a.build_context_string()
        built = []
        real = VirtualFileSystemV2._build_tree_string
        with mock.patch.object(VirtualFileSystemV2, "_build_tree_string",
                               lambda s, path="/", *x, **k: built.append(path) or real(s, path, *x, **k)):
            self.assertEqual(b.build_context_string(), text)
        self.assertFalse([p for p in built if p.startswith(self.MOUNT + "/")])
        b.write(f"{self.MOUNT}/o0/nur_b.md", "b")
        self.assertIn("nur_b.md", b.build_context_string())

    def test_list_is_freed_with_the_last_agent(self):
        a = self.vfs()
        self.assertEqual(len(SharedMount.for_folder(str(self.root))), 1)
        del a
        gc.collect()
        self.assertEqual(SharedMount.for_folder(str(self.root)), [])

    def test_copy_is_a_plain_one(self):
        a = self.vfs()
        self.assertEqual(sorted(copy.deepcopy(a.files)), sorted(a.files))

    def test_sub_agent_sees_and_keeps_its_own_state(self):
        a, p = self.vfs(), f"{self.MOUNT}/o0/f0.md"
        sub = SubAgentVFS(a, "sub")
        sub.files[p].state = "open"
        gc.collect()
        self.assertEqual((sub.files[p].state, a.files[p].state), ("open", "closed"))
        self.assertTrue(sub.refresh_mount(self.MOUNT)["success"])
        self.assertIn(p, sub.files)


class TestSameAsBefore(Base):
    """Zufaellige Befehlsfolgen: geteilt und ungeteilt muessen dasselbe zeigen."""

    def test_random_commands(self):
        for seed in range(25):
            with self.subTest(seed=seed):
                self.compare(seed)

    def compare(self, seed):
        seen = []
        for shared in (True, False):
            r = random.Random(seed)
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
                self.root = Path(tmp).resolve() / "d"
                for i in range(8):
                    self.disk(f"o{i % 3}/f{i}.md", f"Inhalt {i}")
                v = self.vfs("a", shared)
                log = []
                for _ in range(40):
                    folder, n = f"{self.MOUNT}/o{r.randrange(4)}", r.randrange(10)
                    p, q = f"{folder}/f{n}.md", f"{self.MOUNT}/o{r.randrange(4)}/g{r.randrange(5)}.md"
                    cmd = r.choice(("read", "write", "open", "delete", "mv", "mkdir", "rmdir", "ls", "append", "refresh"))
                    if cmd == "mv":
                        res = v.mv(p, q)
                    elif cmd in ("write", "append"):
                        res = getattr(v, cmd)(p, f"neu {n}\n")
                    elif cmd == "rmdir":
                        res = v.rmdir(folder, force=True) if r.random() < .2 else {}
                    elif cmd == "refresh":
                        res = {"success": v.refresh_mount(self.MOUNT)["success"]}
                    else:
                        res = getattr(v, cmd)(folder if cmd in ("mkdir", "ls") else p)
                    log.append((cmd, p, q, res.get("success"), res.get("content"), names(res)))
                    log.append((sorted(v.files), sorted(v.directories), len(v.files), len(v.directories)))
                    log.append(v.file_tree_string().replace(str(self.root), "ROOT"))
                    # offene Dateien ohne Reihenfolge: eine selbst angelegte rueckt nach refresh
                    # an ihre Stelle in der gemeinsamen Liste
                    log.append(sorted(v.build_context_string().replace(str(self.root), "ROOT").splitlines()))
                seen.append(log)
        for x, y in zip(*seen):
            self.assertEqual(x, y)


def names(res):
    return [(c["path"], c["type"], c.get("state")) for c in res.get("contents", ())]


if __name__ == "__main__":
    unittest.main()
