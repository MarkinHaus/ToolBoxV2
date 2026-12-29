"""tb_com - transport and work assignment between ToolBox processes (specs.md).

Public API (§4): com = open(app_id); channels, streams, tasks, nodes.
Errors load eagerly (stdlib only); everything that needs pyzmq loads on use.
"""
from .errors import (
    ComClosed,
    ComError,
    ComKeyError,
    InviteError,
    MessageTooLarge,
    NodeLost,
    NoWorker,
    NotAllowed,
    NotReachable,
    ProcessLost,
    StreamBroken,
    TaskCancelled,
    TaskFailed,
    TaskTimeout,
)

_LAZY = {"open": "client", "Com": "client", "Message": "client", "Stream": "streams",
         "Task": "tasks", "TaskStatus": "tasks", "share": "share",
         "cli": None, "relay": None, "settings": None}

__all__ = ["ComClosed", "ComError", "ComKeyError", "InviteError", "MessageTooLarge", "NoWorker",
           "NodeLost", "NotAllowed", "NotReachable", "ProcessLost", "StreamBroken",
           "TaskCancelled", "TaskFailed", "TaskTimeout", *_LAZY]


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
