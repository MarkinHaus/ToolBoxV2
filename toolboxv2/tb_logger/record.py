"""LogRecord -> entry dict (specs.md §4) and category per entry (E6).

Runs in the caller's thread (Handler.emit): renders message and traceback,
makes extras JSON-safe. No IO, no lock.
"""
from __future__ import annotations

import datetime as _dt
import logging
from typing import Any

CATEGORIES = ("system", "audit", "error")

_STD_ATTRS = set(vars(logging.LogRecord("", 0, "", 0, "", (), None))) | {
    "message", "asctime", "taskName"}
_AUDIT_KEYS = ("audit_action", "audit_user", "audit_resource", "audit_status", "audit_details")
_FMT = logging.Formatter()


def category(record: logging.LogRecord) -> str:
    """audit if the record carries audit_action, else error from ERROR up, else system."""
    if "audit_action" in record.__dict__:
        return "audit"
    return "error" if record.levelno >= logging.ERROR else "system"


def jsonable(value: Any, _depth: int = 0) -> Any:
    """Plain JSON types are kept; everything else becomes str()."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if _depth > 20:
        return str(value)
    if isinstance(value, dict):
        return {str(k): jsonable(v, _depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [jsonable(v, _depth + 1) for v in value]
    try:
        return str(value)
    except Exception as e:                      # a broken __str__ must not lose the entry
        return f"<unprintable {type(value).__name__}: {type(e).__name__}>"


def _exc_text(exc_info) -> str:
    """Traceback text; an exception instance (not a tuple) or a broken one must not lose the entry (F44)."""
    if isinstance(exc_info, BaseException):
        exc_info = (type(exc_info), exc_info, exc_info.__traceback__)
    try:
        return _FMT.formatException(exc_info)
    except Exception as e:
        return f"<unformattable exc_info {exc_info!r:.200}: {type(e).__name__}>"


def to_entry(record: logging.LogRecord, instance: str) -> dict:
    cat = category(record)
    created = record.created
    ts = _dt.datetime.fromtimestamp(created, _dt.timezone.utc)
    exc = None
    if record.exc_info:
        exc = _exc_text(record.exc_info)
    elif record.exc_text:
        exc = record.exc_text
    if record.stack_info:
        exc = (exc + "\n" if exc else "") + _FMT.formatStack(record.stack_info)
    extra = {k: jsonable(v) for k, v in record.__dict__.items()
             if k not in _STD_ATTRS and k not in _AUDIT_KEYS}
    entry = {
        "_timestamp": int(round(created * 1_000_000)),
        "ts": ts.strftime("%Y-%m-%dT%H:%M:%S.") + f"{ts.microsecond // 1000:03d}Z",
        "level": record.levelname,
        "cat": cat,
        "logger": record.name,
        "msg": record.getMessage(),
        "module": record.module,
        "func": record.funcName,
        "line": record.lineno,
        "pid": record.process,
        "instance": instance,
        "exc": exc,
        "extra": extra,
    }
    if cat == "audit":
        d = record.__dict__
        entry["audit"] = {
            "action": jsonable(d.get("audit_action")),
            "user": jsonable(d.get("audit_user")),
            "resource": jsonable(d.get("audit_resource")),
            "status": jsonable(d.get("audit_status", "SUCCESS")),
            "details": jsonable(d.get("audit_details") or {}),
        }
    return entry


def day_of(entry: dict) -> str:
    """UTC day of the entry (P3), from _timestamp."""
    return entry["ts"][:10]
