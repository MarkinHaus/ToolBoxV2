"""Apps that run inside localUI on its one port: mounting, taking away, coming back after a restart."""
from ..tray.api import register_command_handler

_owner_app = None  # FastTB owner instance that accepts joiners


def set_owner_app(app) -> None:
    """Register the FastTB app that owns '/' on this port."""
    global _owner_app
    _owner_app = app


def _slug(s: str) -> str:
    return "".join(c for c in (s or "").lower() if c.isalnum()) or "app"


def _cmd_mount_app(module: str, attr: str = "app", prefix: str = "",
                   source: str = "", include: list = None,
                   exclude: list = None, **_) -> dict:
    """Re-import a FastTB module from src and merge it into the owner app."""
    if _owner_app is None:
        return {"merged": False, "error": "no owner app on this port"}
    try:
        joiner = reload_from_src(module, attr, include=include, exclude=exclude)
    except Exception as e:
        return {"merged": False, "error": f"import failed: {e}"}
    pfx = prefix or _slug(getattr(joiner, "title", module))
    src = source or module
    conflicts = _owner_app.mount_app(joiner, pfx, src)
    if conflicts:
        return {"merged": False, "conflicts": conflicts}
    return {"merged": True, "prefix": "/" + pfx.strip("/"), "source": src}


def reload_from_src(module_path: str, attr: str = "app",
                    include: list = None, exclude: list = None):
    """Import `module_path` fresh from disk and return getattr(module, attr).

    Guarantees the newest on-disk version regardless of when the owner started:
      - invalidate_caches() drops stale finder caches
      - the entry module is reloaded (or imported if never loaded)
      - already-imported submodules under `module_path` are deep-reloaded so
        multi-file apps pick up edits, not just the top module
    `include`/`exclude` are glob patterns matched against each module's file path
    (include opts extra files in beyond the module_path subtree; exclude removes).
    Uses importlib.reload — same mechanism as the FastTB hot-reload system.
    """
    import fnmatch
    import importlib
    import os
    import sys
    importlib.invalidate_caches()
    include = include or []
    exclude = exclude or []

    def _match(path, patterns):
        p = os.path.abspath(path).replace("\\", "/")
        return any(fnmatch.fnmatch(p, pat) for pat in patterns)

    targets = []
    for name, mod in list(sys.modules.items()):
        if mod is None or name == module_path:
            continue
        f = getattr(mod, "__file__", None)
        under = name.startswith(module_path + ".")
        inc = bool(f) and bool(include) and _match(f, include)
        if not (under or inc):
            continue
        if f and exclude and _match(f, exclude):
            continue
        targets.append((name, mod))

    # Deepest module path first so parents see refreshed children
    targets.sort(key=lambda nm: nm[0].count("."), reverse=True)
    for name, mod in targets:
        try:
            importlib.reload(mod)
        except Exception as e:
            from toolboxv2.tb_logger import get_logger
            get_logger().warning(f"[mount] reload skipped {name}: {e}")

    if module_path in sys.modules:
        mod = importlib.reload(sys.modules[module_path])
    else:
        mod = importlib.import_module(module_path)
    return getattr(mod, attr)


def _cmd_unmount_app(source: str, **_) -> dict:
    if _owner_app is None:
        return {"unmounted": False, "error": "no owner app"}
    if source.startswith("own:"):
        from . import own_apps
        return {"unmounted": own_apps.unpublish(source[4:]), "source": source}
    ok = _owner_app.unmount_app(source)
    if ok and source.startswith("app:"):
        _save_mounted_apps([n for n in load_mounted_apps() if n != source[4:]])
    return {"unmounted": ok, "source": source}


# --- Mount persistence (tb_data, ns tray_api) — survives owner failover / restart ----
_MOUNTS_KEY = "LIVE_UI::mounted_apps"


def _mounts_ns():
    from toolboxv2 import get_app, tb_data
    return tb_data.open_store(get_app("tray_api.mounts").id).namespace("tray_api")


def _mounts_error(what: str, e) -> None:
    """A storage error never breaks starting an app (one extra click); it is logged."""
    from toolboxv2.tb_logger import get_logger
    get_logger().warning(f"mounts: {what} mounted apps failed: {e}")


def load_mounted_apps() -> list:
    """Registry names of apps that were started on this live-UI port."""
    from toolboxv2.tb_data import DataError
    from toolboxv2.utils.system.legacy_value import parse
    try:
        names = parse(_mounts_ns().get_json(_MOUNTS_KEY))
    except DataError as e:
        _mounts_error("loading", e)
        return []
    return [n for n in names if isinstance(n, str)] if isinstance(names, list) else []


def _save_mounted_apps(names) -> None:
    from toolboxv2.tb_data import DataError
    try:
        _mounts_ns().set_json(_MOUNTS_KEY, sorted(set(names)))
    except DataError as e:
        _mounts_error("saving", e)


def restore_mounted_apps() -> dict:
    """Re-mount persisted apps. Call once this process became the owner."""
    return {name: _cmd_start_app(name, _persist=False) for name in load_mounted_apps()}


def _cmd_start_app(name: str, _persist: bool = True, **_) -> dict:
    """Lazy-start a registered user-facing app (feature.yaml) inside the owner.

    Only apps from the registry can be started — never an arbitrary module path.
    Idempotent: an already mounted app just returns its prefix.
    """
    from toolboxv2.utils.system.user_apps import get_user_app
    entry = get_user_app(name)
    if not entry or not entry["mount"]:
        return {"merged": False, "error": f"no launchable app '{name}'"}
    m = entry["mount"]
    source = f"app:{name}"
    prefix = "/" + (m.get("prefix") or name).strip("/")
    if _owner_app is not None and source in (getattr(_owner_app, "_mounted_sources", {}) or {}):
        return {"merged": True, "prefix": prefix, "source": source, "already": True}
    res = _cmd_mount_app(module=m["module"], attr=m.get("attr", "app"),
                         prefix=prefix.strip("/"), source=source)
    if res.get("merged") and _persist:
        _save_mounted_apps(load_mounted_apps() + [name])
    return res


def register_collective_commands(owner_app) -> None:
    """Call this on the owner process after building its FastTB app."""
    set_owner_app(owner_app)
    register_command_handler("mount_app", _cmd_mount_app)
    register_command_handler("unmount_app", _cmd_unmount_app)
    register_command_handler("start_app", _cmd_start_app)
