"""FileHandler: thin adapter on tb_data (specs §14, E34). Legacy API, new code uses tb_data.

A handler named <name> keeps its keys in namespace fh.<name lower>.config or .data (by the
filename ending), one tb_data key per handler key, the layout `tb data migrate` writes. The
filename itself does not select the storage (as before: one store per name and kind).
Usable as a mixin (`class Tools(MainTool, FileHandler)`).
"""
import re
from typing import Any, Dict, List, Optional


class FileHandler:

    def __init__(self, filename: str, name: str = "mainTool",
                 keys: Optional[Dict[str, str]] = None, defaults: Optional[Dict[str, Any]] = None):
        if not (filename.endswith(".config") or filename.endswith(".data")):
            raise ValueError(f"Filename must end with .config or .data: {filename}")
        self.file_handler_filename = filename
        owner = name.replace('.', '-')     # not self.name: mods inherit from this class and own that attribute
        kind = "config" if filename.endswith(".config") else "data"
        self._fh_ns_name = f"fh.{re.sub(r'[^a-z0-9_.-]', '_', owner.lower())}.{kind}"
        self._data: Dict[str, Any] = {}
        self.file_handler_key_mapper: Dict[str, str] = {}
        if keys or defaults:
            self.set_defaults_keys_file_handler(keys or {}, defaults or {})

    def _fh_ns(self):
        from toolboxv2 import tb_data
        from toolboxv2.utils.system.getting_and_closing_app import running_app_id
        return tb_data.open_store(running_app_id()).namespace(self._fh_ns_name)

    # ---- legacy API --------------------------------------------------------------------
    def load_file_handler(self) -> "FileHandler":
        ns = self._fh_ns()
        self._data.update({k: ns.get_json(k) for k in ns.list()})
        return self

    def save_file_handler(self) -> "FileHandler":
        ns = self._fh_ns()
        for k in set(ns.list()) - set(self._data):
            ns.delete(k)
        for k, v in self._data.items():
            ns.set_json(k, v)
        return self

    def get_file_handler(self, key: str, default: Any = None) -> Any:
        key = self.file_handler_key_mapper.get(key, key)
        return self._data.get(key, default)

    def add_to_save_file_handler(self, key: str, value: Any) -> bool:
        if key in self.file_handler_key_mapper:
            self._data[key] = value
            key = self.file_handler_key_mapper[key]
        self._data[key] = value
        return True

    def remove_key_file_handler(self, key: str) -> None:
        self._data.pop(self.file_handler_key_mapper.get(key, key), None)

    def set_defaults_keys_file_handler(self, keys: Dict[str, str], defaults: Dict[str, Any]) -> None:
        for short_key, full_key in keys.items():
            self.file_handler_key_mapper[short_key] = full_key
            self.file_handler_key_mapper[full_key] = short_key
            if short_key in defaults:
                self._data[full_key] = defaults[short_key]
                self._data[short_key] = defaults[short_key]

    def delete_file(self) -> None:
        ns = self._fh_ns()
        for k in ns.list():
            ns.delete(k)
        self._data.clear()

    # ---- short API ---------------------------------------------------------------------
    def get(self, key: str, default: Any = None) -> Any:
        return self.get_file_handler(key, default)

    def set(self, key: str, value: Any) -> bool:
        return self.add_to_save_file_handler(key, value)

    def delete(self, key: str) -> None:
        self.remove_key_file_handler(key)

    def load(self) -> "FileHandler":
        return self.load_file_handler()

    def save(self) -> "FileHandler":
        return self.save_file_handler()

    def keys(self) -> List[str]:
        return list(self._data.keys())

    def list_keys(self) -> List[str]:
        """keys() without clashing with a `keys` attribute of a mixin user."""
        return list(self._data.keys())

    def items(self) -> List[tuple]:
        return list(self._data.items())

    def list_items(self) -> List[tuple]:
        return list(self._data.items())

    def to_dict(self) -> Dict[str, Any]:
        return self._data.copy()

    def update(self, data: Dict[str, Any]) -> "FileHandler":
        for key, value in data.items():
            self.set(key, value)
        return self

    def __enter__(self) -> "FileHandler":
        return self.load()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if exc_type is None:
            self.save()

    def __getitem__(self, key: str) -> Any:
        value = self.get(key)
        if value is None:
            raise KeyError(key)
        return value

    def __setitem__(self, key: str, value: Any) -> None:
        self.set(key, value)

    def __delitem__(self, key: str) -> None:
        self.delete(key)

    def __contains__(self, key: str) -> bool:
        return key in self._data

    def __len__(self) -> int:
        return len(getattr(self, "_data", {}))

    def __iter__(self):
        return iter(self._data)


__all__ = ["FileHandler"]
