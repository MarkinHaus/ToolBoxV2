"""specs.md §1 E5 + §3: tb_manifest stands alone.

toolboxv2/__init__.py is outside tb_manifest and imports toolboxv2.utils on
its own. To measure tb_manifest's OWN import graph, a fresh `python -I`
registers the parent `toolboxv2` as a bare namespace (no __init__ run) and
then uses the full public API with a temp TB_HOME. This happens in a child
process only, so no global state leaks into other tests (Regel 6).
"""
import json
import unittest

from ._helpers import HomeCase, TB_PKG_DIR, run_python

_PRELUDE = r"""
import json, sys, types
pkg = types.ModuleType("toolboxv2")
pkg.__path__ = [sys.argv[1]]
sys.modules["toolboxv2"] = pkg
def tb_mods():
    return sorted(m for m in sys.modules if m.startswith("toolboxv2"))
def foreign():
    return [m for m in tb_mods()
            if m != "toolboxv2" and not m.startswith("toolboxv2.tb_manifest")]
"""

_FULL_USE = _PRELUDE + r"""
import toolboxv2.tb_manifest as tm
lazy_heavy = sorted(m for m in ("pydantic", "yaml") if m in sys.modules)
m = tm.get_manifest()
ok, msgs = tm.validate(m)
tm.register_instance("iso", "127.0.0.1:1", "leader")
tm.list_instances()
tm.unregister_instance("iso")
from toolboxv2.tb_manifest.converter import ConfigConverter
ConfigConverter(m).apply_all()
print(json.dumps({"lazy_heavy": lazy_heavy, "foreign": foreign(), "ok": ok}))
"""

_PATHS_ONLY = _PRELUDE + r"""
import toolboxv2.tb_manifest.paths as p
p.home(); p.env_file(); p.data_root()
print(json.dumps({"heavy": sorted(m for m in ("pydantic", "yaml") if m in sys.modules),
                  "foreign": foreign()}))
"""


class IsolationTest(HomeCase):

    def _run(self, code):
        proc = run_python(code, args=[str(TB_PKG_DIR)],
                          env=self.subprocess_env(TB_HOME=self.home),
                          cwd=str(self.tmp), isolated=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return json.loads(proc.stdout.strip().splitlines()[-1])

    def test_full_api_loads_no_other_toolboxv2_module(self):
        out = self._run(_FULL_USE)
        self.assertEqual(out["foreign"], [])
        self.assertTrue(out["ok"])

    def test_package_import_is_lazy(self):
        out = self._run(_FULL_USE)
        self.assertEqual(out["lazy_heavy"], [],
                         "import toolboxv2.tb_manifest must not load pydantic/yaml yet")

    def test_paths_module_is_light(self):
        out = self._run(_PATHS_ONLY)
        self.assertEqual(out["heavy"], [])
        self.assertEqual(out["foreign"], [])


if __name__ == "__main__":
    unittest.main()
