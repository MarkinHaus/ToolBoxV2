"""tb_data - encrypted local data store for ToolBoxV2 (specs.md).

Public API (§3): open_store -> Store -> Store.namespace(name) -> Namespace.
Errors load eagerly (stdlib only); store, crypto (cryptography) and cli load on use.
"""
from .errors import (
    DataError,
    DeviceKeyError,
    IntegrityError,
    PackageError,
    SinceTooOld,
    StoreBusy,
)

_LAZY = {"open_store": "store", "Store": "store", "Namespace": "store", "Change": "notify",
         "Watch": "notify", "ExportInfo": "package", "ImportReport": "package",
         "cli": None, "migrate": None, "settings": None}

__all__ = ["DataError", "DeviceKeyError", "IntegrityError", "PackageError", "SinceTooOld",
           "StoreBusy", *_LAZY]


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
