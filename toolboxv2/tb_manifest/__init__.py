"""tb_manifest - the one reference to the ToolBox data system.

Public API: see specs.md §4. Paths and errors are stdlib-only and loaded
eagerly; everything needing pydantic/yaml loads on first use (P5).
"""
from .errors import (InstanceConflict, ManifestError, ManifestValidationError,
                     RemoteUnavailable)
from .paths import (cache_file, config_dir, data_root, env_file, home, info_dir,
                    is_packaged_install, manifest_file, pids_dir, resolve)

_LAZY = {
    "get_manifest": "loader",
    "save_manifest": "loader",
    "set_values": "loader",
    "validate": "loader",
    "register_instance": "instances",
    "heartbeat": "instances",
    "unregister_instance": "instances",
    "list_instances": "instances",
    "ConfigConverter": "converter",
    "TBManifest": "schema",
    "Instance": "schema",
}

__all__ = [
    "home", "manifest_file", "cache_file", "env_file", "data_root", "config_dir",
    "info_dir", "pids_dir", "is_packaged_install", "resolve",
    "ManifestError", "ManifestValidationError", "RemoteUnavailable", "InstanceConflict",
    *_LAZY,
]


def __getattr__(name):
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module
    value = getattr(import_module(f"{__name__}.{module}"), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(__all__)
