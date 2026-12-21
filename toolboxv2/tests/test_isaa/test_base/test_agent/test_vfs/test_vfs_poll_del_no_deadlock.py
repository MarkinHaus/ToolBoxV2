"""F42 (found while gating tb_logger, 4 hangs): deadlock between subscribe() and __del__.

subscribe() holds the registry lock (and the watcher lock) and waits in Thread.start() for
the new poll thread. Garbage collection can run inside that new thread before it signals
"started"; a collected VirtualFileSystemV2 then runs __del__ -> unsubscribe_all -> waits for
the lock the main thread holds -> both wait forever (stack: mount_poll_registry.py
subscribe/add_subscriber/_start + unsubscribe_all, vfs_v2.py __del__).
Now __del__ never waits for a lock; a collected vfs leaves the WeakSet by itself.
"""
from __future__ import annotations

import tempfile
import threading
import unittest

from toolboxv2.mods.isaa.base.Agent.vfs_v2 import VirtualFileSystemV2
from toolboxv2.mods.isaa.base.patch import mount_poll_registry as mpr


class _Vfs:                      # weakref-able, hashable stand-in; __del__ only uses identity
    pass


def _del_in_thread(obj, timeout=3.0) -> bool:
    """Run VirtualFileSystemV2.__del__(obj) in another thread; True if it returned in time."""
    t = threading.Thread(target=VirtualFileSystemV2.__del__, args=(obj,), daemon=True)
    t.start()
    t.join(timeout)
    return not t.is_alive()


class DelNeverWaitsTest(unittest.TestCase):

    def setUp(self):
        mpr.MountPollRegistry._instance = None
        mpr._registry = None
        self.reg = mpr.get_mount_poll_registry()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def tearDown(self):
        for w in list(self.reg._watchers.values()):
            w._stop()
        mpr.MountPollRegistry._instance = None
        mpr._registry = None

    def test_del_returns_while_registry_lock_is_held(self):
        with self.reg._lock:                       # like subscribe() waiting in Thread.start()
            self.assertTrue(_del_in_thread(_Vfs()), "__del__ waited for the registry lock")

    def test_del_returns_while_watcher_lock_is_held(self):
        vfs = _Vfs()
        self.reg.subscribe(self.tmp.name, vfs, poll_interval=60.0)
        (watcher,) = self.reg._watchers.values()
        with watcher._lock:                        # like add_subscriber() waiting in _start()
            self.assertTrue(_del_in_thread(vfs), "__del__ waited for the watcher lock")

    def test_del_still_unsubscribes_when_no_lock_is_held(self):
        vfs = _Vfs()
        self.reg.subscribe(self.tmp.name, vfs, poll_interval=60.0)
        self.assertEqual(1, self.reg.stats()["active_watchers"])
        self.assertTrue(_del_in_thread(vfs))
        self.assertEqual(0, self.reg.stats()["active_watchers"])

    def test_explicit_unsubscribe_all_still_waits(self):
        vfs = _Vfs()
        self.reg.subscribe(self.tmp.name, vfs, poll_interval=60.0)
        done = threading.Event()
        with self.reg._lock:
            t = threading.Thread(target=lambda: (self.reg.unsubscribe_all(vfs), done.set()),
                                 daemon=True)
            t.start()
            self.assertFalse(done.wait(0.3))       # default stays blocking: nothing is skipped
        self.assertTrue(done.wait(3.0))
        self.assertEqual(0, self.reg.stats()["active_watchers"])


if __name__ == "__main__":
    unittest.main()
