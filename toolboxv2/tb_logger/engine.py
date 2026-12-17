"""The one background thread `tb-logger` (specs.md E4, E5, E10, §6, P9-P12).

Caller side: QueueHandler.emit renders the record and puts it into a
SimpleQueue (no IO, no lock). Thread side: one asyncio loop with two tasks,
the writer (batches -> anonymize -> one append per file) and the sender
(file -> O2, offsets in .send-state.json, only the .sender.lock holder).
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import os
import queue
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

from . import files
from .anonymize import Anonymizer
from .record import CATEGORIES, day_of, to_entry
from .sender import Client, Endpoint, EndpointRefused, HttpError, basic_auth, failed_count, message_of
from .settings import LogSettings, say

# D8: terminal colour codes (CSI/OSC sequences) are kept out of the files
_ANSI = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\))")

BATCH_ENTRIES = 500
BACKOFF_MIN = 1.0
BACKOFF_MAX = 60.0
AUTH_PAUSE = 300.0
LOCK_RETRY = 1.0
CLEANUP_EVERY = 24 * 3600.0
THREAD_NAME = "tb-logger"

_queue: "queue.SimpleQueue" = queue.SimpleQueue()


class _Mark:
    """Flush marker: set once everything queued before it is on disk (ok) or the disk failed."""
    __slots__ = ("event", "ok")

    def __init__(self):
        self.event = threading.Event()
        self.ok = False


_STOP = object()


class QueueHandler(logging.Handler):
    """Attached to `toolboxV2` at import (P2): records are kept before start()."""

    def __init__(self):
        super().__init__(logging.NOTSET)
        self.instance = "tbv2_main"

    def emit(self, record: logging.LogRecord) -> None:
        try:
            _queue.put((record.levelno, to_entry(record, self.instance)))
        except Exception:
            self.handleError(record)


def put_marker(mark) -> None:
    _queue.put(mark)


def reset_queue_after_fork() -> None:
    """The child must not write what the parent still has queued (and may hold its lock)."""
    global _queue
    _queue = queue.SimpleQueue()


class _CatState:
    __slots__ = ("failures", "last_error", "next_try", "backoff", "down", "said")

    def __init__(self):
        self.failures = 0
        self.last_error = ""
        self.next_try = 0.0
        self.backoff = BACKOFF_MIN
        self.down = ""            # cause key of the current loud failure ("" = ok)
        self.said = set()         # one-off events already reported (partial, rejected)


class Engine:
    def __init__(self, settings: LogSettings):
        self.s = settings
        self.anon = Anonymizer(settings.salt, settings.secret_values)
        self.lock = files.SenderLock(settings.logs_dir)
        self.state: Dict[str, int] = {}
        self.cats = {c: _CatState() for c in CATEGORIES}
        self.thread: Optional[threading.Thread] = None
        self.loop: Optional[asyncio.AbstractEventLoop] = None
        self._wake_send: Optional[asyncio.Event] = None
        self._stop_requested = False
        self._cancelled_send = False
        self._gave_up = False                # sender cannot send at all (endpoint/token)
        self._unwritten: Dict[Path, List[str]] = {}   # rendered lines a failed write keeps (E5)
        self._write_down = ""
        self._next_lock_try = 0.0
        self._next_cleanup = time.monotonic() + CLEANUP_EVERY
        self._endpoint: Optional[Endpoint] = None
        self._endpoint_error = ""
        if settings.endpoint:
            try:
                self._endpoint = Endpoint(settings.endpoint,
                                          allow_http_hosts=settings.allow_http_hosts,
                                          verify_ssl=settings.verify_ssl,
                                          ca_file=settings.ca_file)
            except (EndpointRefused, OSError, ValueError) as e:
                self._endpoint_error = str(e)
        self._client: Optional[Client] = Client(self._endpoint) if self._endpoint else None

    # -- lifecycle (caller threads) ------------------------------------------------
    def start(self) -> None:
        self.thread = threading.Thread(target=self._run, name=THREAD_NAME, daemon=True)
        self.thread.start()

    def alive(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def write_all(self) -> bool:
        """Block until everything queued so far is on disk (no time limit, E5).

        False if the disk refuses the write (already said on stderr): waiting
        would block the caller for good (F22); the entries stay in memory.
        """
        mark = _Mark()
        put_marker(mark)
        self.wake()
        while not mark.event.wait(0.5):
            if not self.alive():
                return False
        return mark.ok

    def wait_sent(self, timeout: float) -> bool:
        """Wait until nothing is pending, at most timeout. Returns early (False) if the
        sender holds the lock and every pending category waits beyond the deadline."""
        end = time.monotonic() + timeout
        while True:
            if self.pending_total() == 0:
                return True
            now = time.monotonic()
            if now >= end or self._gave_up or (self.lock.held and self._blocked_until() > end):
                return False
            self.wake()
            time.sleep(0.05)

    def _blocked_until(self) -> float:
        offsets = self._offsets()
        waits = [self.cats[c].next_try for c in self._active() if self.pending(c, offsets)]
        return min(waits) if waits else 0.0

    def stop(self) -> None:
        """Final drain to disk, cancel sending, end the thread (shutdown waited in flush)."""
        loop = self.loop
        if loop is not None and self.alive():
            try:
                loop.call_soon_threadsafe(self._request_stop)
            except RuntimeError:            # loop already closed
                self._stop_requested = True
        else:
            self._stop_requested = True
        if self.thread is not None:
            while self.thread.is_alive():
                self.thread.join(0.5)
        self.lock.release()

    def wake(self) -> None:
        loop, ev = self.loop, self._wake_send
        if loop is not None and ev is not None:
            try:
                loop.call_soon_threadsafe(ev.set)
            except RuntimeError:            # loop closed during shutdown
                return

    def _request_stop(self) -> None:
        self._stop_requested = True
        if self._wake_send is not None:
            self._wake_send.set()

    # -- status --------------------------------------------------------------------------
    def _offsets(self) -> Dict[str, int]:
        return dict(self.state) if self.lock.held else files.load_state(self.s.logs_dir)

    def pending(self, cat: str, offsets: Optional[Dict[str, int]] = None) -> int:
        if not self.s.sending(cat):
            return 0
        offsets = self._offsets() if offsets is None else offsets
        total = 0
        for p in files.log_files(self.s.logs_dir, cat):
            try:
                total += files.unsent(offsets.get(p.name, 0), p.stat().st_size)
            except FileNotFoundError:
                continue
        return total

    def pending_total(self) -> int:
        offsets = self._offsets()
        return sum(self.pending(c, offsets) for c in CATEGORIES)

    def status(self) -> dict:
        return status_from_disk(self.s, self._offsets(), self.cats)

    # -- thread --------------------------------------------------------------------------
    def _run(self) -> None:
        try:
            asyncio.run(self._main())
        except Exception as e:                     # last resort: loud, the app keeps running
            say(f"logger thread stopped: {type(e).__name__}: {e}")

    async def _main(self) -> None:
        self.loop = asyncio.get_running_loop()
        self._wake_send = asyncio.Event()
        writer = asyncio.create_task(self._writer())
        sender = asyncio.create_task(self._sender())
        await writer                                 # ends after the final drain on stop
        sender.cancel()
        try:
            await sender
        except asyncio.CancelledError:
            self._cancelled_send = True              # send time is up; the rest goes next start
        if self._client is not None:
            await self._client.close()
        self.loop = None

    # -- writer --------------------------------------------------------------------------
    async def _writer(self) -> None:
        while True:
            stopping = self._stop_requested
            try:
                self._drain()
            except Exception as e:
                self._loud_write(f"internal error while writing: {type(e).__name__}: {e}")
            if stopping:
                lost = sum(map(len, self._unwritten.values()))
                if lost:
                    say(f"{lost} log entries could not be written to {self.s.logs_dir} "
                        f"and are lost: {self._write_down}")
                return
            if time.monotonic() >= self._next_cleanup:
                self._next_cleanup = time.monotonic() + CLEANUP_EVERY
                self.cleanup()
            await asyncio.sleep(self.s.flush_interval)

    def _drain(self) -> None:
        marks: List[_Mark] = []
        ok = self._flush_lines()                     # what a failed write kept
        batch: List[tuple] = []
        while True:                                  # read on while the disk fails (F26)
            try:
                item = _queue.get_nowait()
            except queue.Empty:
                break
            if isinstance(item, _Mark):
                marks.append(item)
                continue
            batch.append(item)
            if len(batch) >= BATCH_ENTRIES:
                ok = self._write(batch)
                batch = []
        if batch:
            ok = self._write(batch)
        for m in marks:                              # disk failed: ok stays False (F22)
            m.ok = ok
            m.event.set()

    def _write(self, batch: List[tuple]) -> bool:
        for levelno, entry in batch:
            if levelno < self.s.file_level and entry["cat"] != "audit":
                continue
            for key in ("msg", "exc"):                   # D8
                if isinstance(entry.get(key), str) and "\x1b" in entry[key]:
                    entry[key] = _ANSI.sub("", entry[key])
            for key in ("msg", "exc", "extra", "audit"):
                if entry.get(key) is not None:
                    entry[key] = self.anon.apply(entry[key])
            line = json.dumps(entry, ensure_ascii=False, separators=(",", ":"), default=str)
            path = files.day_file(self.s.logs_dir, entry["cat"], day_of(entry))
            self._unwritten.setdefault(path, []).append(line)
        return self._flush_lines()

    def _flush_lines(self) -> bool:
        """One append per file; on failure the rendered lines stay for the next tick."""
        wrote = False
        for path in list(self._unwritten):
            lines = self._unwritten[path]
            try:
                files.append(path, ("\n".join(lines) + "\n").encode("utf-8"))
            except OSError as e:
                self._loud_write(f"cannot write logs to {self.s.logs_dir}: {e}; "
                                 f"entries are kept in memory until it works again")
                return False
            del self._unwritten[path]
            wrote = True
        if wrote and self._write_down:
            self._write_down = ""
            say(f"writing logs to {self.s.logs_dir} works again")
        if wrote and self._wake_send is not None:
            self._wake_send.set()
        return True

    def _loud_write(self, msg: str) -> None:
        if self._write_down != msg:
            self._write_down = msg
            say(msg)

    def cleanup(self) -> None:
        try:
            files.cleanup(self.s.logs_dir, max_age_days=self.s.max_age_days,
                          max_size_mb=self.s.max_size_mb, keep_audit=self.s.keep_audit,
                          sending=[c for c in CATEGORIES if self.s.sending(c)])
        except OSError as e:
            say(f"log cleanup in {self.s.logs_dir} failed: {e}")
        if self.lock.held:
            fresh = files.load_state(self.s.logs_dir)
            self.state = {k: v for k, v in self.state.items() if k in fresh or
                          (self.s.logs_dir / k).exists()}

    # -- sender --------------------------------------------------------------------------
    def _active(self) -> List[str]:
        return [c for c in CATEGORIES if self.s.sending(c)]

    async def _sender(self) -> None:
        active = self._active()
        if not active:
            return
        if self._endpoint is None:
            for c in active:
                self._fail(c, "endpoint", self._endpoint_error, pause=None)
            self._gave_up = True
            return
        if not self.s.token:
            for c in active:
                self._fail(c, "token", "no ingest token: set OPENOBSERVE_INGEST_TOKEN in .env "
                                       "(tb logs server up / tb logs connect)", pause=None)
            self._gave_up = True
            return
        auth = basic_auth(self.s.user or "tb-logger", self.s.token)
        while not self._stop_requested:
            now = time.monotonic()
            if not self.lock.held and now >= self._next_lock_try:
                self._next_lock_try = now + LOCK_RETRY
                if self.lock.try_acquire():
                    self.state = files.load_state(self.s.logs_dir)
            if self.lock.held:
                for cat in active:
                    if self._stop_requested:
                        break
                    await self._send_cat(cat, auth)
            await self._sleep_until_work(active)

    async def _sleep_until_work(self, active: List[str]) -> None:
        now = time.monotonic()
        wait = LOCK_RETRY
        for c in active:
            if self.cats[c].next_try > now:
                wait = min(wait, self.cats[c].next_try - now)
        self._wake_send.clear()
        try:
            await asyncio.wait_for(self._wake_send.wait(), max(wait, 0.01))
        except asyncio.TimeoutError:
            return

    def _next_batch(self, cat: str):
        for p in files.log_files(self.s.logs_dir, cat):
            off = self.state.get(p.name, 0)
            try:
                size = p.stat().st_size
            except FileNotFoundError:
                continue
            if off > size:                    # file replaced by a shorter one: start over (F45)
                off = 0
            if off < size:
                lines, new_off = files.read_batch(p, off, self.s.batch_max_bytes)
                if new_off > off:
                    return p, lines, new_off
        return None

    async def _send_cat(self, cat: str, auth: str) -> None:
        st = self.cats[cat]
        while time.monotonic() >= st.next_try:
            nxt = self._next_batch(cat)
            if nxt is None:
                return
            path, lines, new_off = nxt
            if not lines:                                  # only blank lines
                self._advance(path, new_off)
                continue
            body = b"[" + b",".join(lines) + b"]"
            url = self._endpoint.path("api", self.s.org, self.s.streams[cat], "_json")
            try:
                code, resp = await self._client.request(
                    "POST", url, body, {"Authorization": auth, "Content-Type": "application/json"})
            except HttpError as e:
                self._fail(cat, "net", str(e), pause="backoff")
                return
            if 200 <= code < 300:
                self._advance(path, new_off)
                failed, err = failed_count(resp)
                if failed:
                    self._event(cat, "partial",
                                f"{cat}: OpenObserve stored a batch only partly ({failed} failed"
                                f"{': ' + err if err else ''}); not retried to avoid duplicates")
                self._ok(cat)
            elif code == 400:
                day = files.parse_name(path.name)[1]
                files.append(self.s.logs_dir / files.REJECTED_DIR / f"{cat}-{day}.jsonl",
                             b"\n".join(lines) + b"\n")
                self._advance(path, new_off)
                self._event(cat, "rejected",
                            f"{cat}: OpenObserve rejected a batch (400: {message_of(resp)}); "
                            f"kept in {self.s.logs_dir / files.REJECTED_DIR}")
                self._ok(cat)
            elif code in (401, 403):
                self._fail(cat, f"auth{code}", f"HTTP {code} {message_of(resp)}: check "
                           f"OPENOBSERVE_INGEST_USER/TOKEN; pausing {cat} for "
                           f"{AUTH_PAUSE / 60:.0f} min", pause="auth")
                return
            else:
                self._fail(cat, f"http{code}", f"HTTP {code} {message_of(resp)}", pause="backoff")
                return

    def _advance(self, path: Path, offset: int) -> None:
        self.state[path.name] = offset
        files.save_state(self.s.logs_dir, self.state)

    def _ok(self, cat: str) -> None:
        st = self.cats[cat]
        if st.down:
            say(f"{cat}: sending to {self._endpoint.display} works again")
        st.down, st.failures, st.last_error = "", 0, ""
        st.backoff, st.next_try = BACKOFF_MIN, 0.0

    def _fail(self, cat: str, cause: str, error: str, pause) -> None:
        st = self.cats[cat]
        st.failures += 1
        st.last_error = error
        now = time.monotonic()
        if pause == "backoff":
            st.next_try = now + st.backoff
            st.backoff = min(st.backoff * 2, BACKOFF_MAX)
        elif pause == "auth":
            st.next_try = now + AUTH_PAUSE
        else:
            st.next_try = float("inf")
        if st.down != cause:
            st.down = cause
            target = self._endpoint.display if self._endpoint else "OpenObserve"
            say(f"{cat}: cannot send to {target}: {error}. Logs stay in {self.s.logs_dir} "
                f"and are sent later")

    def _event(self, cat: str, kind: str, msg: str) -> None:
        st = self.cats[cat]
        if kind not in st.said:
            st.said.add(kind)
            say(msg)


def status_from_disk(s: LogSettings, offsets: Dict[str, int], cats=None) -> dict:
    out = {}
    for c in CATEGORIES:
        fl = files.log_files(s.logs_dir, c)
        size = sent = 0
        for p in fl:
            try:
                sz = p.stat().st_size
            except FileNotFoundError:
                continue
            size += sz
            sent += sz - files.unsent(offsets.get(p.name, 0), sz)
        st = (cats or {}).get(c)
        out[c] = {
            "file": str(fl[-1]) if fl else "",
            "size": size,
            "sent": sent,
            "pending": (size - sent) if s.sending(c) else 0,
            "failures": st.failures if st else 0,
            "last_error": st.last_error if st else "",
            "send": bool(s.send.get(c)),
        }
    return out
