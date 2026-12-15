"""Leader/Follower instances (specs.md §6, P1-P3, P8).

Local master: the manifest file. Every write reads the file fresh under the
lock and changes ONLY `instances`; everything else stays raw (no ${VAR}
resolution, unknown keys kept). With remote.url set, the remote contract
(remote.py) is used instead. Passive: no threads; the caller drives heartbeat.
"""
from __future__ import annotations

import time
from typing import Dict, List, Tuple

from pydantic import ValidationError

from . import paths, remote
from ._fileio import file_lock
from .errors import InstanceConflict, ManifestError, ManifestValidationError
from .loader import ensure_manifest_file, get_manifest, read_raw, resolve_env_vars, write_raw
from .schema import Instance, InstanceRole, RemoteConfig, TBManifest, iso_utc, parse_iso_utc

# P8: remote heartbeat re-sends what register sent in this process
_REGISTERED: Dict[str, dict] = {}

ONLINE_FACTOR = 3


def _now() -> float:
    return time.time()  # P1: module attribute, patchable at the boundary


def _remote_config(raw: dict) -> RemoteConfig:
    try:
        return RemoteConfig.model_validate(resolve_env_vars(raw.get("remote") or {}))
    except ValidationError as e:
        raise ManifestValidationError(f"Invalid remote block in manifest:\n{e}") from e


def _heartbeat_s(raw: dict) -> int:
    value = raw.get("heartbeat_s", TBManifest.model_fields["heartbeat_s"].default)
    try:
        value = int(value)
    except (TypeError, ValueError) as e:
        raise ManifestValidationError(f"heartbeat_s must be an integer, got {value!r}") from e
    if value <= 0:
        raise ManifestValidationError(f"heartbeat_s must be > 0, got {value}")
    return value


def _parse_items(raw: dict) -> List[Instance]:
    try:
        return [Instance.model_validate(i) for i in (raw.get("instances") or [])]
    except ValidationError as e:
        raise ManifestValidationError(f"Invalid instances in manifest:\n{e}") from e


def _is_online(item: Instance, heartbeat_s: int, now: float) -> bool:
    return now - parse_iso_utc(item.last_seen) <= ONLINE_FACTOR * heartbeat_s


def _dump(items: List[Instance]) -> List[dict]:
    return [i.model_dump(mode="json") for i in items]


def _role(role) -> InstanceRole:
    try:
        return InstanceRole(getattr(role, "value", role))
    except ValueError as e:
        raise ManifestValidationError(
            f"role must be one of {[r.value for r in InstanceRole]}, got {role!r}") from e


def _local_read() -> Tuple[dict, RemoteConfig]:
    raw = read_raw(ensure_manifest_file())
    return raw, _remote_config(raw)


def register_instance(id: str, com_address: str, role) -> None:
    """Add or update an instance; at most one ONLINE leader (InstanceConflict)."""
    role = _role(role)
    item = {"id": id, "com_address": com_address, "role": role.value}
    _, cfg = _local_read()
    if cfg.url:
        remote.post_instance(cfg.url, cfg.access_code, cfg.timeout_s, item)
        _REGISTERED[id] = item
        return

    path = ensure_manifest_file()
    with file_lock(path):
        raw = read_raw(path)
        hb = _heartbeat_s(raw)
        now = _now()
        items = _parse_items(raw)
        if role == InstanceRole.LEADER:
            others = [i for i in items if i.role == InstanceRole.LEADER and i.id != id]
            online = [i.id for i in others if _is_online(i, hb, now)]
            if online:
                raise InstanceConflict(
                    f"Instance '{id}' cannot become leader: '{online[0]}' is the online leader")
            offline_ids = {i.id for i in others}
            items = [i for i in items if i.id not in offline_ids]   # replaced
        entry = Instance.model_validate({**item, "last_seen": iso_utc(now)})
        items = [entry if i.id == id else i for i in items]
        if all(i.id != id for i in items):
            items.append(entry)
        raw["instances"] = _dump(items)
        write_raw(path, raw)
    _REGISTERED[id] = item


def heartbeat(id: str) -> None:
    """Refresh last_seen of a registered instance."""
    _, cfg = _local_read()
    if cfg.url:
        item = _REGISTERED.get(id)
        if item is None:
            raise ManifestError(f"heartbeat('{id}'): register_instance() was not called in this process")
        remote.post_instance(cfg.url, cfg.access_code, cfg.timeout_s, item)
        return

    path = ensure_manifest_file()
    with file_lock(path):
        raw = read_raw(path)
        items = _parse_items(raw)
        for i in items:
            if i.id == id:
                i.last_seen = iso_utc(_now())
                break
        else:
            raise ManifestError(f"heartbeat('{id}'): instance is not registered")
        raw["instances"] = _dump(items)
        write_raw(path, raw)


def unregister_instance(id: str) -> None:
    """Remove an instance (no error if it is not listed)."""
    _, cfg = _local_read()
    _REGISTERED.pop(id, None)
    if cfg.url:
        remote.delete_instance(cfg.url, cfg.access_code, cfg.timeout_s, id)
        return

    path = ensure_manifest_file()
    with file_lock(path):
        raw = read_raw(path)
        items = _parse_items(raw)
        kept = [i for i in items if i.id != id]
        if len(kept) != len(items):
            raw["instances"] = _dump(kept)
            write_raw(path, raw)


def list_instances(online_only: bool = True) -> List[Instance]:
    """Instances of the master; online = last_seen <= 3 x heartbeat_s ago."""
    raw, cfg = _local_read()
    if cfg.url:
        m = get_manifest()
        items, hb = list(m.instances), m.heartbeat_s
    else:
        items, hb = _parse_items(raw), _heartbeat_s(raw)
    if not online_only:
        return items
    now = _now()
    return [i for i in items if _is_online(i, hb, now)]
