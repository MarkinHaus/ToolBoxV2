"""tb_web - one worker for HTTP, WS and SSE, FastTB on top, background workers beside it (specs.md).

Public API: FastTB (§6), runs (§7), bg (§8), nginx (§10), wire (§3). Importing opens no port.
"""
from .errors import NotWired, RunCancelled, RunLost, RunTimeout, UnknownRun, WebError, WorkerLost

_LAZY = {"FastTB": "fasttb", "WebSocketContext": "fasttb", "wire": "_wire", "Run": "runs",
         "runs": None, "bg": None, "nginx": None, "settings": None}

__all__ = ["NotWired", "RunCancelled", "RunLost", "RunTimeout", "UnknownRun", "WebError",
           "WorkerLost", *_LAZY]


def __getattr__(name):
    if name not in _LAZY:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module
    mod = import_module(f"{__name__}.{_LAZY[name] or name}")
    value = mod if _LAZY[name] is None else getattr(mod, name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(__all__)
