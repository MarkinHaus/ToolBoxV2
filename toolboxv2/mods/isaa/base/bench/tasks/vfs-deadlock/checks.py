import tempfile
import threading
import time

from bench_grade import check, equal, red, tests_green


class Vfs:                              # __del__ braucht nur die Identitaet
    pass


def registry():
    from toolboxv2.mods.isaa.base.patch.mount_poll_registry import get_mount_poll_registry
    return get_mount_poll_registry()


def subscribe():
    """(vfs, Watcher): ein VFS, das einen frischen Ordner beobachtet."""
    reg, vfs, before = registry(), Vfs(), set(registry()._watchers)
    reg.subscribe(tempfile.mkdtemp(), vfs, poll_interval=60.0)
    return vfs, next(w for p, w in reg._watchers.items() if p not in before)


def thread(fn, *args):
    t = threading.Thread(target=fn, args=args, daemon=True)
    t.start()
    return t


def delete(vfs, what):
    from toolboxv2.mods.isaa.base.Agent.vfs_v2 import VirtualFileSystemV2
    t = thread(VirtualFileSystemV2.__del__, vfs)
    t.join(5)
    if t.is_alive():
        red(f"__del__ returns while {what}", "still waiting after 5 s")


def watchers(n):
    """Aufraeumen darf auch in einem anderen Thread geschehen."""
    end = time.monotonic() + 5
    while (now := registry().stats()["active_watchers"]) != n and time.monotonic() < end:
        time.sleep(0.05)
    equal(f"{n} active watchers", f"{now} active watchers")


def still_cleans_up():
    before = registry().stats()["active_watchers"]
    vfs, _ = subscribe()
    watchers(before + 1)
    delete(vfs, "no lock is held")
    watchers(before)


@check("registry", timeout=60)
def registry_lock():
    vfs, _ = subscribe()
    with registry()._lock:
        delete(vfs, "the registry lock is held")
    still_cleans_up()


@check("watcher", timeout=60)
def watcher_lock():
    vfs, watcher = subscribe()
    with watcher._lock:
        delete(vfs, "the watcher lock is held")
    still_cleans_up()


@check("abmelden", timeout=60)
def unsubscribe():
    vfs, _ = subscribe()
    with registry()._lock:
        delete(Vfs(), "the registry lock is held")       # ohne die Korrektur zaehlt der Rest nicht
        a = thread(registry().unsubscribe_all, vfs)
        time.sleep(0.3)
    a.join(5)
    watchers(0)
    vfs, watcher = subscribe()
    with watcher._lock:
        b = thread(registry().unsubscribe_all, vfs)
        time.sleep(0.3)
    b.join(5)
    watchers(0)
    equal(False, bool(watcher._thread and watcher._thread.is_alive() and watcher.has_subscribers()))


@check("tests", timeout=600)
def tests():
    d = "toolboxv2/tests/test_isaa/test_base/test_agent/test_vfs/"
    for f in ("test_mount_stale_cache", "test_vfs_autosync", "test_vfs_mount", "test_vfs_pooling",
              "test_vfs_chunk_shared_diag"):
        tests_green(f"{d}{f}.py", timeout=60)
