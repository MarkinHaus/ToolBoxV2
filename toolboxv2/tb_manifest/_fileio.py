"""Cross-process file lock + atomic YAML write (specs.md §4). Internal.

Lock: OS advisory lock on <file>.lock (flock / msvcrt). The OS drops it when
the process dies, so a crash never leaves a stale lock behind.
Atomic: write <dir>/.<name>.<pid>.<rand>.tmp, fsync, os.replace().
"""
import os
import secrets
import time
from contextlib import contextmanager
from pathlib import Path

from .errors import ManifestError

LOCK_TIMEOUT_S = 30.0

if os.name == "nt":  # pragma: no cover - exercised on Windows CI
    import msvcrt

    def _try_lock(fh):
        fh.seek(0)
        msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)

    def _unlock(fh):
        fh.seek(0)
        msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
else:
    import fcntl

    def _try_lock(fh):
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    def _unlock(fh):
        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


@contextmanager
def file_lock(path: Path, timeout: float = LOCK_TIMEOUT_S):
    """Exclusive lock for `path` across processes (and threads)."""
    lock_path = Path(path).with_name(Path(path).name + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    # time.monotonic: not the instance clock (P1), immune to a frozen time.time
    deadline = time.monotonic() + timeout
    with open(lock_path, "a+b") as fh:
        while True:
            try:
                _try_lock(fh)
                break
            except OSError:
                if time.monotonic() > deadline:
                    raise ManifestError(f"Manifest lock not acquired within {timeout}s: {lock_path}")
                time.sleep(0.01)
        try:
            yield
        finally:
            _unlock(fh)


def atomic_write_text(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
