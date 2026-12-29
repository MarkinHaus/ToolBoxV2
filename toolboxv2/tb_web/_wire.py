"""What tb_web gets from outside (specs.md §3) and the shared tb_com / tb_data handles."""
import atexit
import threading

from .errors import NotWired

_FIX = "call tb_web.wire(get_app=..., request_type=...) or pass FastTB(app_instance=...)"
_hooks = {"get_app": None, "request_type": None, "device_owner": None, "needs_account": None}
_lock = threading.RLock()
_com = _store = None


def wire(get_app=None, request_type=None, device_owner=None, needs_account=None) -> None:
    """Hand in the ToolBox side once. device_owner(app) -> owner dict or None (device trust);
    needs_account() -> bool (localUI: account still missing)."""
    given = {"get_app": get_app, "request_type": request_type,
             "device_owner": device_owner, "needs_account": needs_account}
    _hooks.update({k: v for k, v in given.items() if v is not None})


def app(instance=None):
    if instance is not None:
        return instance
    if _hooks["get_app"] is None:
        raise NotWired(f"no ToolBox app: {_FIX}")
    return _hooks["get_app"]()


def request_type():
    if _hooks["request_type"] is None:
        raise NotWired(f"no request type: {_FIX}")
    return _hooks["request_type"]


def device_owner(app_):
    return _hooks["device_owner"](app_) if _hooks["device_owner"] else None


def needs_account() -> bool:
    return bool(_hooks["needs_account"] and _hooks["needs_account"]())


def com():
    """The process-wide tb_com connection."""
    global _com
    with _lock:
        if _com is None:
            from toolboxv2 import tb_com
            _com = tb_com.open("web")
            atexit.register(_com.close)
        return _com


def space(name: str):
    """A namespace of tb_web in tb_data."""
    global _store
    with _lock:
        if _store is None:
            from toolboxv2 import tb_data
            _store = tb_data.open_store("tb_web")
        return _store.namespace(name)
