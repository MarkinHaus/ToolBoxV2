"""Filesystem helpers: a plain directory store with SQLite FTS5 (bm25) search, and an OS file lock."""
from __future__ import annotations

import json
import os
import re
import sqlite3
import time
from contextlib import closing, nullcontext
from pathlib import Path


class Fts:
    """SQLite FTS5 index ranked by bm25(). Standard library, no custom scoring.

    A file-backed index is opened per call, so many agents in one process do not add up to open files."""

    def __init__(self, path: str | Path = ":memory:"):
        self.path = str(path)
        self.db = self._connect() if self.path == ":memory:" else None
        with self._open() as db, db:
            db.execute("CREATE VIRTUAL TABLE IF NOT EXISTS d USING fts5(key UNINDEXED, body)")

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, check_same_thread=False)

    def _open(self):
        return nullcontext(self.db) if self.path == ":memory:" else closing(self._connect())

    def add(self, key: str, body: str) -> None:
        with self._open() as db, db:
            db.execute("DELETE FROM d WHERE key = ?", (key,))
            db.execute("INSERT INTO d VALUES (?, ?)", (key, body))

    def delete_prefix(self, prefix: str) -> None:
        with self._open() as db, db:
            db.execute("DELETE FROM d WHERE key LIKE ?", (prefix + "%",))

    def search(self, query: str, k: int = 5, prefix: str = "") -> list[tuple[str, str]]:
        terms = re.findall(r"\w+", query or "")  # FTS5 query escaping, not relevance logic
        if not terms:
            return []
        with self._open() as db:
            return db.execute(
                "SELECT key, snippet(d, 1, '', '', '...', 12) FROM d "
                "WHERE d MATCH ? AND key LIKE ? ORDER BY bm25(d) LIMIT ?",
                (" OR ".join(f'"{t}"' for t in terms), prefix + "%", k),
            ).fetchall()

    def close(self) -> None:
        if self.db is not None:
            self.db.close()


class DirStore:
    """Default Store: files under root, text indexed in Fts. ISAA uses its VFS instead (isaa.py)."""

    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.index = Fts(self.root / "index.db")

    def _path(self, path: str) -> Path:
        p = (self.root / path).resolve()
        if self.root not in p.parents and p != self.root:
            raise ValueError(f"path outside store: {path}")
        return p

    def put(self, path: str, data: str | bytes) -> str:
        p = self._path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_bytes(data.encode() if isinstance(data, str) else data)
        tmp.replace(p)
        if isinstance(data, str):
            self.index.add(path, data)
        return path

    def get(self, path: str) -> bytes:
        return self._path(path).read_bytes()

    def search(self, query: str, k: int = 5, prefix: str = "") -> list[tuple[str, str]]:
        return self.index.search(query, k, prefix)

    def delete_prefix(self, prefix: str) -> None:
        """Delete every stored entry whose path starts with ``prefix`` (on disk
        and from the Fts index). ``prefix`` is a store path like ``"<sid>/"``."""
        base = self._path(prefix.rstrip("/")) if prefix.strip("/") else self.root
        import shutil
        if base.is_dir():
            shutil.rmtree(base, ignore_errors=True)
        elif base.exists():
            try:
                base.unlink()
            except OSError:
                pass
        self.index.delete_prefix(prefix)

    def close(self) -> None:
        self.index.close()


class SessionLocked(RuntimeError):
    pass


def lock_file(path: Path):
    """Exclusive OS lock, held while the returned file stays open. The OS frees it when the
    process dies, so there are no stale locks and no pid checks (os.kill kills on Windows)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    f = open(path, "a+")
    try:
        if os.name == "nt":
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        raise SessionLocked(f"{path.parent.name} is open in another process") from None
    return f


class JsonlEvents:
    """on_event sink: one JSON line per event, references only (never full prompts)."""

    def __init__(self, path: Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        self.path = path
        self._lines: list[str] = []           # written in blocks; the file is only open while writing
        self._size = 0

    def __call__(self, type: str, **data) -> None:
        line = json.dumps({"t": round(time.time(), 3), "type": type, **data}, default=str) + "\n"
        self._lines.append(line)
        self._size += len(line)
        if type == "run_end" or self._size >= 8192:
            self.flush()

    def flush(self) -> None:
        lines, self._lines, self._size = self._lines, [], 0
        if lines:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write("".join(lines))

    def close(self) -> None:
        self.flush()
