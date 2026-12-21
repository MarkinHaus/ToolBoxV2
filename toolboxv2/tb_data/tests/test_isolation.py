"""specs.md §2 (E4, E34): tb_data lädt nur tb_data*, tb_manifest*, tb_logger* (+ cryptography,
lazy wie tb_manifest P5); kein Modul unter toolboxv2/tb_* benutzt die Legacy-APIs.

Der Legacy-Scan liest Quelltext. Das ist hier gewollt (Owner, E34: „per Test, Import-Scan“):
geprüft wird eine statische Regel über alle Pakete, kein Verhalten. Der Scanner bekommt
einen eigenen Gegenprobe-Test auf erzeugten Dateien.
"""
import ast
import json
import tempfile
import unittest
from pathlib import Path

from ._helpers import APP, TB_PKG_DIR, DataCase

LEGACY_NAMES = {"BlobFile", "BlobStorage", "FileHandler", "FileHandlerV2"}
LEGACY_MODULES = ("toolboxv2.utils.extras.blobs", "toolboxv2.utils.system.file_handler",
                  "toolboxv2.mods.DB")


def legacy_uses(path: Path) -> list:
    """-> list of 'file:line what' for every legacy use in one Python file."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found = []

    def hit(node, what):
        found.append(f"{path}:{node.lineno} {what}")
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            names = {a.name for a in node.names}
            if any(mod == m or mod.startswith(m + ".") or mod.endswith(m.split("toolboxv2")[1])
                   for m in LEGACY_MODULES):
                hit(node, f"from {mod} import …")
            if mod.endswith("mods") and "DB" in names:
                hit(node, "from …mods import DB")
            for n in names & LEGACY_NAMES:
                hit(node, f"import {n}")
        elif isinstance(node, ast.Import):
            for a in node.names:
                if any(a.name == m or a.name.startswith(m + ".") for m in LEGACY_MODULES):
                    hit(node, f"import {a.name}")
        elif isinstance(node, ast.Attribute):
            if node.attr == "DB" and isinstance(node.value, ast.Name) and node.value.id == "TBEF":
                hit(node, "TBEF.DB")
            if node.attr in LEGACY_NAMES:
                hit(node, f".{node.attr}")
        elif isinstance(node, ast.Call):
            f = node.func
            name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
            if name == "get_mod" and node.args and isinstance(node.args[0], ast.Constant) \
                    and node.args[0].value == "DB":
                hit(node, 'get_mod("DB")')
    return found


def scan(root: Path) -> list:
    out = []
    for pkg in sorted(root.glob("tb_*")):
        if not pkg.is_dir():
            continue
        for f in sorted(pkg.rglob("*.py")):
            if "tests" in f.relative_to(pkg).parts:     # tests may use the old code (fixtures)
                continue
            out += legacy_uses(f)
    return out


class LegacyRuleTest(unittest.TestCase):

    def test_no_tb_package_uses_legacy_apis(self):
        """E34: kein Modul unter toolboxv2/tb_* nutzt BlobFile, BlobStorage, FileHandler, TBEF.DB, mods.DB."""
        self.assertEqual(scan(TB_PKG_DIR), [])

    def test_scanner_sees_each_legacy_use(self):
        """Gegenprobe: jede verbotene Form in einem erzeugten tb_x-Paket wird gefunden."""
        bad = {
            "a.py": "from toolboxv2.utils.extras.blobs import BlobFile\n",
            "b.py": "from toolboxv2 import FileHandler\n",
            "c.py": "from toolboxv2 import TBEF\nTBEF.DB.GET\n",
            "d.py": "import toolboxv2.mods.DB.tb_adapter\n",
            "e.py": "def f(app):\n    return app.get_mod('DB')\n",
            "f.py": "from ..utils.extras.blobs import BlobStorage\n",
            "g.py": "from toolboxv2.mods import DB\n",
            "h.py": "import toolboxv2\nx = toolboxv2.FileHandler\n",
        }
        with tempfile.TemporaryDirectory() as d:
            pkg = Path(d) / "tb_x"
            pkg.mkdir()
            (Path(d) / "tb_x" / "tests").mkdir()
            (pkg / "tests" / "test_ok.py").write_text(bad["a.py"])      # tests are allowed
            (pkg / "clean.py").write_text("from toolboxv2 import tb_data\nimport sqlite3\n")
            for name, src in bad.items():
                (pkg / name).write_text(src)
            hits = scan(Path(d))
        files = sorted({Path(h.split(":")[0]).name for h in hits})
        self.assertEqual(files, sorted(bad))


_FULL_USE = r"""
import io
import toolboxv2.tb_data as tbd
lazy = sorted(m for m in ("cryptography", "yaml", "pydantic", "minio") if m in sys.modules)
s = tbd.open_store(ARGS[0])
ns = s.namespace("iso")
ns.set("k", b"v"); ns.get("k"); ns.update_json("n", lambda v: (v or 0) + 1); ns.list()
w = ns.watch("", lambda c: None); w.close()
info = s.export(io.BytesIO())
s.status(); s.conflicts()
from toolboxv2.tb_data import cli
cli.main(["status", "--app-id", ARGS[0]])
cli.main(["migrate", "--dry-run", "--app-id", ARGS[0]])
s.close()
print(json.dumps({"lazy": lazy, "foreign": foreign(), "minio": "minio" in sys.modules}))
"""


class ImportGraphTest(DataCase):

    def _run(self):
        proc = self.child(_FULL_USE, APP)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return json.loads(proc.stdout.strip().splitlines()[-1])

    def test_full_api_loads_only_tb_data_manifest_logger(self):
        out = self._run()
        self.assertEqual(out["foreign"], [])
        self.assertFalse(out["minio"], "minio only lazily for --from-minio")

    def test_package_import_is_lazy(self):
        """wie tb_manifest P5: `import toolboxv2.tb_data` lädt cryptography/yaml/pydantic erst bei Nutzung."""
        self.assertEqual(self._run()["lazy"], [])


if __name__ == "__main__":
    unittest.main()
