"""Mod DB: thin adapter on tb_data (tb_data specs E45, §14).

Same API and return values as the old default mode LC (`TBEF.DB.GET/SET/DELETE/IF_EXIST/
APPEND_ON_SET`, `get_mod("DB")`). Storage is tb_data only: the namespace of a key comes from
the prefix router (specs §17 P1, `tb_data.router`), everything else is `legacy.db`. A value
is stored as JSON of what the caller passed (as `tb data migrate` stores it).

Legacy (E34): only for callers that are not on tb_data yet (user data mods until the CloudM
rework). New code uses `toolboxv2.tb_data` directly.
"""
from typing import Any

from toolboxv2 import MainTool, Result, get_app
from toolboxv2.utils.system.types import ToolBoxInterfaces

Name = "DB"
export = get_app(from_="DB.EXPORT").tb


def pre_function(*args, **kwargs) -> tuple[list, dict]:
    """Unchanged from the old mod: `set` stores str() of data (the LC contract)."""
    encoded_args = map(lambda x: str(x) if type(x).__name__ in ['str', 'int', 'dict', 'list', 'tupel'] else x, args)
    encoded_kwargs = {k: str(v) if k == 'data' else v for k, v in kwargs.items()}
    return list(encoded_args), encoded_kwargs


class _Duplicate(Exception):
    pass


class Tools(MainTool):
    version = "0.1.0"

    def __init__(self, app=None):
        self.name = "DB"
        self.color = "YELLOWBG"
        MainTool.__init__(self, v=self.version, name=self.name, color=self.color)

    # -- tb_data ----------------------------------------------------------------
    def _ns(self, key: str):
        from toolboxv2 import tb_data
        from toolboxv2.tb_data.router import target_ns
        return tb_data.open_store(self.app.id).namespace(target_ns(key))

    def _items(self, prefix: str = ""):
        """-> sorted [(key, namespace)] over every router namespace."""
        from toolboxv2 import tb_data
        from toolboxv2.tb_data.router import NAMESPACES
        store = tb_data.open_store(self.app.id)
        return sorted(((k, store.namespace(n)) for n in NAMESPACES
                       for k in store.namespace(n).list(prefix)), key=lambda t: t[0])

    # -- API ----------------------------------------------------------------------
    @export(mod_name=Name, name="Version", version=version)
    def get_version(self):
        return self.version

    @export(mod_name=Name, helper="Get data from an Database instance", version=version,
            interface=ToolBoxInterfaces.internal, test=False)
    def get(self, query: str) -> Result:
        """'all' -> [(key, value)], 'all-k' -> [key], else every value whose key starts with
        query without '*' (LC: an exact key is a prefix of itself and comes first)."""
        if query == "all":
            data = [(k, ns.get_json(k)) for k, ns in self._items()]
        elif query == "all-k":
            data = [k for k, _ in self._items()]
        else:
            data = [ns.get_json(k) for k, ns in self._items(query.replace("*", ""))]
        if not data:
            return Result.default_internal_error(info=f"No data found for key {query}").set_origin("DB")
        return Result.ok(data=data, data_info=f"tb_data {query}").set_origin("DB")

    @export(mod_name=Name, helper="Test if an key is in the Database instance", version=version,
            interface=ToolBoxInterfaces.internal, test=False)
    def if_exist(self, query: str) -> Result:
        if query.endswith("*"):
            return Result.ok(data=len(self._items(query.replace("*", "")))).set_origin("DB")
        return Result.ok(data=1 if self._ns(query).exists(query) else 0).set_origin("DB")

    @export(mod_name=Name, helper="Set data to an Database instance", version=version,
            interface=ToolBoxInterfaces.internal, pre_compute=pre_function, test=False)
    def set(self, query: str, data: Any) -> Result:
        if not query or data is None:
            return Result.default_user_error(info=f"key {query!r} and a value are required")
        try:
            self._ns(query).set_json(query, data)
        except TypeError as e:
            return Result.default_user_error(info=f"value for {query!r} is not JSON: {e}")
        return Result.ok().set_origin("DB")

    @export(mod_name=Name, helper="Delete data from an Database instance", version=version,
            interface=ToolBoxInterfaces.internal, test=False)
    def delete(self, query: str, matching: bool = False) -> Result:
        """matching or '*' -> every key with that prefix; else the exact key."""
        if matching or "*" in query:
            items = self._items(query.replace("*", ""))
        else:
            items = [(query, self._ns(query))] if self._ns(query).exists(query) else []
        if not items:
            return Result.default_user_error(info=f"'{query=}' not in database KeyError")
        removed = [(k, ns.get_json(k)) for k, ns in items]
        for k, ns in items:
            ns.delete(k)
        return Result.ok(data=removed,
                         data_info=f"Data deleted successfully removed {len(removed)} items").set_origin("DB")

    @export(mod_name=Name, helper="append data to an Database instance subset", version=version,
            interface=ToolBoxInterfaces.internal, test=False)
    def append_on_set(self, query: str, data: Any) -> Result:
        """LC: new key -> data; else every item must be new (else user error), then added."""
        if data is None:
            return Result.default_user_error(info="None value is not valid value must have a to str & be serialise")
        items = data if isinstance(data, list) else [data]

        def add(old):
            if old is None:
                return list(items)
            if not isinstance(old, list):
                raise _Duplicate(f"key is {query}, stored value is not a list")
            for v in items:
                if v in old:
                    raise _Duplicate(f"key is {query}, {v} existing in set")
            return old + items
        try:
            self._ns(query).update_json(query, add)
        except _Duplicate as e:
            return Result.default_user_error(info=str(e)).set_origin("DB")
        return Result.ok().set_origin("DB")
