"""Files under logs_dir (specs.md §6, P3, P12): day files, send offsets, cleanup, sender lock."""
from __future__ import annotations

import datetime as _dt
import json
import os
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

STATE_FILE = ".send-state.json"
LOCK_FILE = ".sender.lock"
REJECTED_DIR = "rejected"
_NAME = re.compile(r"^(system|audit|error)-(\d{4}-\d{2}-\d{2})\.jsonl$")


def day_file(logs_dir: Path, cat: str, day: str) -> Path:
    return Path(logs_dir) / f"{cat}-{day}.jsonl"


def parse_name(name: str) -> Optional[Tuple[str, str]]:
    m = _NAME.match(name)
    return (m.group(1), m.group(2)) if m else None


def log_files(logs_dir: Path, cat: Optional[str] = None) -> List[Path]:
    """Day files of one or all categories, oldest day first."""
    logs_dir = Path(logs_dir)
    if not logs_dir.is_dir():
        return []
    out = []
    for p in logs_dir.iterdir():
        parsed = parse_name(p.name)
        if parsed and (cat is None or parsed[0] == cat) and p.is_file():
            out.append((parsed[1], p.name, p))
    return [p for _, _, p in sorted(out)]


def append(path: Path, data: bytes) -> None:
    """One O_APPEND write of whole lines (several processes may append)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, "O_BINARY", 0), 0o600)
    try:
        view = memoryview(data)
        while view:
            n = os.write(fd, view)
            view = view[n:]
    finally:
        os.close(fd)


# -- send state ------------------------------------------------------------------

def load_state(logs_dir: Path) -> Dict[str, int]:
    p = Path(logs_dir) / STATE_FILE
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError):
        return {}
    return {str(k): int(v) for k, v in data.items() if isinstance(v, int)} \
        if isinstance(data, dict) else {}


def save_state(logs_dir: Path, state: Dict[str, int]) -> None:
    """Atomic replace (only the lock holder writes)."""
    p = Path(logs_dir) / STATE_FILE
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{STATE_FILE}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(state, sort_keys=True), encoding="utf-8")
    os.replace(tmp, p)


def unsent(offset: int, size: int) -> int:
    """Bytes still to send. offset > size: the file was replaced by a shorter one, all of it is new (F45)."""
    return size if offset > size else size - offset


def read_batch(path: Path, offset: int, max_bytes: int) -> Tuple[List[bytes], int]:
    """Whole lines from offset, up to max_bytes (at least one line). -> (lines, new_offset)."""
    try:
        with open(path, "rb") as f:
            f.seek(offset)
            data = f.read(max_bytes)
            if not data:
                return [], offset
            cut = data.rfind(b"\n")
            if cut < 0:                       # one line longer than max_bytes
                rest = f.readline()
                if not rest.endswith(b"\n"):
                    return [], offset         # last line still being written
                data += rest
                cut = len(data) - 1
    except FileNotFoundError:
        return [], offset
    chunk = data[:cut + 1]
    lines = [l for l in chunk.split(b"\n") if l.strip()]
    return lines, offset + len(chunk)


# -- cleanup ---------------------------------------------------------------------

def cleanup(logs_dir: Path, *, max_age_days: int, max_size_mb: int, keep_audit: bool,
            sending: Iterable[str], today: Optional[str] = None) -> List[Path]:
    """Delete old / too many files; never unsent data, never today's file (§6).

    sending: categories that are actually sent (their unsent rest is kept).
    Returns the deleted files.
    """
    logs_dir = Path(logs_dir)
    sending = set(sending)
    today = today or _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%d")
    cutoff = (_dt.datetime.strptime(today, "%Y-%m-%d")
              - _dt.timedelta(days=max_age_days)).strftime("%Y-%m-%d")
    state = load_state(logs_dir)
    files = []
    for p in log_files(logs_dir):
        cat, day = parse_name(p.name)
        try:
            size = p.stat().st_size
        except FileNotFoundError:
            continue
        protected = (day == today
                     or (cat == "audit" and keep_audit)
                     or (cat in sending and unsent(state.get(p.name, 0), size) > 0))
        files.append([day, p, size, protected])

    deleted = []
    for item in files:
        day, p, size, protected = item
        if day < cutoff and not protected:
            _unlink(p, deleted)
            item[2] = 0
    limit = max_size_mb * 1024 * 1024
    total = sum(i[2] for i in files)
    for day, p, size, protected in files:            # oldest first
        if total <= limit:
            break
        if size and not protected:
            _unlink(p, deleted)
            total -= size
    rejected = logs_dir / REJECTED_DIR
    if rejected.is_dir():
        for p in rejected.iterdir():
            parsed = parse_name(p.name)
            if parsed and parsed[1] < cutoff:
                _unlink(p, deleted)
    if deleted:
        names = {p.name for p in deleted}
        current = load_state(logs_dir)
        if names & set(current):
            save_state(logs_dir, {k: v for k, v in current.items() if k not in names})
    return deleted


def _unlink(p: Path, deleted: list) -> None:
    try:
        p.unlink()
        deleted.append(p)
    except FileNotFoundError:
        return


# -- sender lock (E19, P12) ------------------------------------------------------------

# Windows locks are mandatory: a lock on byte 0 makes every read of the file fail
# (PermissionError). The lock sits far beyond EOF, so readers are never blocked (F43).
LOCK_BYTE = 2 ** 31 - 2

class SenderLock:
    """Non-blocking exclusive lock on logs_dir/.sender.lock, held while the fd is open."""

    def __init__(self, logs_dir: Path):
        self.path = Path(logs_dir) / LOCK_FILE
        self.fd: Optional[int] = None

    @property
    def held(self) -> bool:
        return self.fd is not None

    def try_acquire(self) -> bool:
        if self.fd is not None:
            return True
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            if os.name == "nt":
                import msvcrt
                os.lseek(fd, LOCK_BYTE, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(fd)
            return False
        self.fd = fd
        return True

    def release(self) -> None:
        if self.fd is None:
            return
        fd, self.fd = self.fd, None
        try:
            if os.name == "nt":
                import msvcrt
                os.lseek(fd, LOCK_BYTE, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        finally:
            os.close(fd)

    def forget_after_fork(self) -> None:
        """Child after fork: close the inherited fd without unlocking the parent's lock."""
        if self.fd is not None:
            fd, self.fd = self.fd, None
            os.close(fd)

