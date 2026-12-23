"""
Low-level storage for CloudM (auth, dashboard, user instances): tb_data.
The namespace of a key comes from tb_data.router (specs §17 P1); values are stored as
natural JSON, values migrated from the old DB are read through legacy_value.parse.
"""

from typing import Any, Optional

from toolboxv2 import App, Result, tb_data
from toolboxv2.tb_data.router import target_ns
from toolboxv2.utils.system.legacy_value import parse


def ns(app: App, key: str):
    """tb_data namespace that holds `key`."""
    return tb_data.open_store(app.id).namespace(target_ns(key))


def get(app: App, key: str) -> Any:
    """Value of `key` (None if missing)."""
    return parse(ns(app, key).get_json(key))


def put(app: App, key: str, value) -> None:
    ns(app, key).set_json(key, value)


def remove(app: App, key: str) -> bool:
    """Delete `key`; False if it did not exist."""
    return ns(app, key).delete(key)


def scan(app: App, prefix: str) -> list[tuple[str, Any]]:
    """[(key, value)] of all keys starting with `prefix`, sorted by key."""
    space = ns(app, prefix)
    return [(k, parse(space.get_json(k))) for k in space.list(prefix)]


def _parse_db_result(raw) -> Optional[dict]:
    """A stored value as dict, else None."""
    raw = parse(raw)
    return raw if isinstance(raw, dict) else None


async def _db_set(app: App, key: str, data) -> Result:
    put(app, key, parse(data))
    return Result.ok()


async def _db_get(app: App, key: str) -> Optional[dict]:
    """Value of `key` if it is a dict, else None."""
    return _parse_db_result(get(app, key))


async def _db_take(app: App, key: str) -> Optional[dict]:
    """Read and delete a one-time entry (dict, else None). Of several callers at the same
    time, in any process, one gets it: delete is one tb_data transaction and tells who won."""
    value = await _db_get(app, key)
    return value if value is not None and remove(app, key) else None


async def _db_get_raw(app: App, key: str) -> Optional[str]:
    """Value of `key` as string (index entries hold a user id)."""
    value = get(app, key)
    return None if value is None else str(value)


async def _db_delete(app: App, key: str) -> Result:
    if remove(app, key):
        return Result.ok()
    return Result.default_user_error(info=f"{key} not in database")


async def _db_exists(app: App, key: str) -> bool:
    return ns(app, key).exists(key)
