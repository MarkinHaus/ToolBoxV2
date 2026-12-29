"""Views of Minu survive a change of the web worker: their State values lie in tb_data."""
import json
import time
from typing import Any, Callable, Dict, Optional, Tuple

from toolboxv2 import get_logger

from .core import MinuJSONEncoder, MinuSession, MinuView

NAMESPACE = "minu.views"
KEEP_S = 24 * 3600          # a view nobody touched for a day is forgotten
_purged = 0.0


def _ns():
    from toolboxv2 import tb_data
    from toolboxv2.utils.system.getting_and_closing_app import running_app_id
    return tb_data.open_store(running_app_id()).namespace(NAMESPACE)


def _plain(value):
    """(as JSON, True), or (None, False) for what only lives in this process."""
    try:
        return json.loads(json.dumps(value)), True
    except (TypeError, ValueError):
        return None, False


def _purge(ns) -> None:
    global _purged
    now = time.time()
    if now - _purged < 3600:
        return
    _purged = now
    for key in ns.list():
        ns.update_json(key, lambda old: None if old and now - old["at"] > KEEP_S else old)


def save(session_id: str, name: str, view: MinuView) -> None:
    """Write what changed since the last save. Two workers that change different States both win."""
    known = view.__dict__.setdefault("_saved_state", {})
    changed = {}
    for key, state in view._state_attrs.items():
        value, ok = _plain(state.value)
        if not ok:
            get_logger().debug(f"Minu {name}: State {key} is not JSON, it stays in this worker")
        elif key not in known or known[key] != value:
            changed[key] = value
    if not changed and "_saved_rev" in view.__dict__:
        return
    ns = _ns()
    _purge(ns)

    def put(old):
        old = old or {"state": {}, "rev": 0}
        return {"name": name, "at": time.time(), "rev": old["rev"] + 1, "state": {**old["state"], **changed}}
    record = ns.update_json(f"{session_id}/{view._view_id}", put)
    _take(view, record)


def _take(view: MinuView, record: Dict[str, Any]) -> None:
    """Bring the view to the saved state, without patches: the caller renders it anew."""
    for key, value in record["state"].items():
        state = view._state_attrs.get(key)
        if state is not None and _plain(state.value) != (value, True):
            state._value = value
            state.update_hash()
    view._saved_state = dict(record["state"])
    view._saved_rev = record["rev"]


def find(session_id: str, name: str) -> Optional[str]:
    """The id of the view with this name in this session."""
    ns = _ns()
    for key in ns.list(f"{session_id}/"):
        record = ns.get_json(key)
        if record and record["name"] == name:
            return key.rsplit("/", 1)[1]
    return None


async def fetch(session: MinuSession, view_id: str, create: Callable[[str], Optional[MinuView]],
                app=None) -> Tuple[Optional[MinuView], Optional[str]]:
    """The view at its newest state -> (view, name), or (None, None). create(name) builds a new one."""
    record = _ns().get_json(f"{session.session_id}/{view_id}") if view_id else None
    if record is None:
        return None, None
    name = record["name"]
    view = session.get_view(view_id)
    if view is None:
        view = create(name)
        if view is None:
            return None, None
        view._view_id = view_id
        for key, state in view._state_attrs.items():
            state._path = f"{view_id}.{key}"
        if getattr(view, "_callback_registry", None) is not None:
            view._callback_registry.view_id = view_id
        session.register_view(view, app=app, key=f"_path:{name}")
        if callable(getattr(view, "on_mount", None)):
            await view.on_mount()               # what is not a State comes from here
        _take(view, record)
        json.dumps(view.to_dict(), cls=MinuJSONEncoder, default=str)    # registers the callbacks
        view.get_patches()
    elif view.__dict__.get("_saved_rev") != record["rev"]:
        _take(view, record)
    return view, name
