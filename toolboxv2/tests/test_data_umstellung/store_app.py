"""Test-App über einen echten tb_data-Store (P9): ersetzt Fakes von TBEF.DB / a_run_any.

`StoreApp().db` ist eine Dict-Sicht über alle Namensräume des Stores (Werte als JSON-Objekte),
geschrieben wird in den Namensraum, den tb_data.router dem Key zuordnet. Der Store liegt im
TB_HOME des Testlaufs (je Worker eigenes TB_HOME, conftest).
"""
import logging
import uuid

from toolboxv2 import tb_data
from toolboxv2.tb_data.router import NAMESPACES, target_ns
from toolboxv2.tb_logger import AuditLogger


class StoreView:
    def __init__(self, app_id: str):
        self.store = tb_data.open_store(app_id)

    def _ns(self, key):
        for name in NAMESPACES:
            space = self.store.namespace(name)
            if space.exists(key):
                return space
        return None

    def __contains__(self, key):
        return self._ns(key) is not None

    def __getitem__(self, key):
        space = self._ns(key)
        if space is None:
            raise KeyError(key)
        return space.get_json(key)

    def __setitem__(self, key, value):
        self.store.namespace(target_ns(key)).set_json(key, value)

    def keys(self):
        return [k for name in NAMESPACES for k in self.store.namespace(name).list()]


class StoreApp:
    def __init__(self, prefix: str = "storeapp"):
        self.id = f"{prefix}-{uuid.uuid4().hex[:10]}"
        self.db = StoreView(self.id)
        self.audit_logger = AuditLogger(logging.getLogger("toolboxV2.tests.auth"))
