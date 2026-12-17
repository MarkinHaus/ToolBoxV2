"""tb_logger - system and audit logging for ToolBoxV2 (specs.md).

Public API (§3): start, get_logger, flush, shutdown, status, AuditLogger,
LOGGER_NAME. Importing attaches the queue handler to `toolboxV2` (P2), so
records logged before start() are kept and written at start().
`cli` and `openobserve` load on first use.
"""
from __future__ import annotations

import atexit
import logging
import os
import sys
import threading
from typing import Optional

from .anonymize import Anonymizer
from .audit import AuditLogger
from .engine import Engine, QueueHandler, reset_queue_after_fork, status_from_disk

LOGGER_NAME = "toolboxV2"
TERMINAL_FORMAT = "%(asctime)s %(levelname)-8s %(name)s: %(message)s"

__all__ = ["start", "get_logger", "flush", "shutdown", "status", "AuditLogger", "LOGGER_NAME"]


class _Terminal(logging.StreamHandler):
    """Writes to the current sys.stderr (tests and redirects replace it)."""

    def __init__(self, level: int):
        logging.Handler.__init__(self, level)
        self.setFormatter(logging.Formatter(TERMINAL_FORMAT, "%H:%M:%S"))

    anon = Anonymizer("")                # start() hands over the engine's (with .env values)

    def format(self, record: logging.LogRecord) -> str:
        return self.anon.secrets(super().format(record))   # D10: no secrets on the terminal

    @property
    def stream(self):
        return sys.stderr

    @stream.setter
    def stream(self, _value):            # StreamHandler API; the target is always sys.stderr
        return


def _attach():
    """Our two handlers on `toolboxV2`; adds whichever is missing (F33: someone
    replaced the handlers, e.g. `logger.handlers = [NullHandler()]`)."""
    log = logging.getLogger(LOGGER_NAME)
    queue_h = next((h for h in log.handlers if isinstance(h, QueueHandler)), None)
    if queue_h is None:
        queue_h = QueueHandler()
        queue_h._tb_logger = True
        log.addHandler(queue_h)
    if not any(isinstance(h, _Terminal) for h in log.handlers):
        term_h = _Terminal(logging.WARNING)
        term_h._tb_logger = True
        log.addHandler(term_h)
    log.propagate = False
    return queue_h


_queue_handler = _attach()
_lock = threading.RLock()
_engine: Optional[Engine] = None
_atexit_done = False


def get_logger() -> logging.Logger:
    """Always the logger `toolboxV2`; children (`toolboxV2.x`) end up here too."""
    return logging.getLogger(LOGGER_NAME)


def _handlers():
    log = get_logger()
    term = [h for h in log.handlers if isinstance(h, _Terminal)]
    return log, term


def start(manifest=None, *, debug: bool = False) -> logging.Logger:
    """Read the manifest, set levels, clean up, start the thread. Idempotent (P1)."""
    global _engine, _atexit_done
    from . import settings as _settings
    global _queue_handler
    with _lock:
        _queue_handler = _attach()                   # handlers removed since? back on (F33)
        log = get_logger()
        if _engine is not None and _engine.alive():
            _queue_handler.instance = _engine.s.instance
            for h in _handlers()[1]:
                h.anon = _engine.anon
            return log
        try:
            s = _settings.load(manifest, debug=debug)
        except Exception as e:                       # never crash the app over logging
            _settings.say(f"cannot read observability settings ({type(e).__name__}: {e}); "
                          f"writing local files with defaults, sending off")
            s = _settings.default_settings()
            s.salt = _settings.ensure_salt("")
            s.debug = debug
        log, term = _handlers()
        for h in term:
            h.setLevel(s.terminal_level)
        log.setLevel(min(s.file_level, s.terminal_level))
        if _queue_handler is not None:
            _queue_handler.instance = s.instance
        eng = Engine(s)
        for h in term:
            h.anon = eng.anon
        eng.cleanup()
        eng.start()
        _engine = eng
        if not _atexit_done:
            atexit.register(shutdown)
            _atexit_done = True
        return log


def flush(timeout: Optional[float] = None) -> bool:
    """Queue completely on disk (no limit), then wait for sending up to timeout.

    timeout None = 3 s, 30 s in debug mode. True = nothing left to send.
    """
    eng = _engine
    if eng is None or not eng.alive():
        return False
    t = eng.s.shutdown_timeout if timeout is None else timeout
    if not eng.write_all():
        return False
    return eng.wait_sent(t)


def shutdown(timeout: Optional[float] = None) -> None:
    """flush(timeout), then stop the thread. Unsent data goes out at the next start."""
    global _engine
    with _lock:
        eng = _engine
        if eng is None:
            return
        try:
            flush(timeout)
        finally:
            eng.stop()
            _engine = None


def status() -> dict:
    """Per category: file, size, sent, pending, failures, last_error, send (P10)."""
    eng = _engine
    if eng is not None:
        return eng.status()
    from . import files, settings as _settings
    s = _settings.load()
    return status_from_disk(s, files.load_state(s.logs_dir))


def _after_fork_in_child() -> None:
    """The child gets its own queue and thread; the parent's lock stays the parent's."""
    global _engine, _lock
    _lock = threading.RLock()
    reset_queue_after_fork()
    old = _engine
    _engine = None
    if old is None:
        return
    old.lock.forget_after_fork()
    eng = Engine(old.s)
    eng.start()
    _engine = eng


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_in_child)


def __getattr__(name):
    if name in ("cli", "openobserve"):
        from importlib import import_module
        mod = import_module(f"{__name__}.{name}")
        globals()[name] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
