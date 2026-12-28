"""Environment of the cliAdapter tests: a real TB_HOME in this process, tools called like localCLI calls them."""
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock


class HomeCase(unittest.TestCase):
    """Own TB_HOME for each test. Tools hold no state, so the process does not have to be a new one."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="cliadapter_"))
        self.addCleanup(shutil.rmtree, self.root, True)
        (self.root / "tb-manifest.yaml").write_text("app:\n  profile: server\n", encoding="utf-8")
        env = {"TB_HOME": str(self.root), "HOME": str(self.root)}
        patch = mock.patch.dict(os.environ, env)
        patch.start()
        self.addCleanup(patch.stop)
        for name in ("TB_ENABLED_FEATURES", "TB_DATA_KEY"):
            os.environ.pop(name, None)

    def tool(self, name):
        from toolboxv2.tb_core import cliAdapter
        return cliAdapter.load(name)

    def page(self, tool, *path, query="", limit=200):
        return tool.page(tuple(path), query, limit)

    def row(self, page, id):
        found = next((r for r in page.rows if r.id == id), None)
        self.assertIsNotNone(found, f"{id!r} not in {[r.id for r in page.rows]}")
        return found

    def act(self, tool, path, key, row_id=None, /, admin=True, confirm=None, **values):
        """Like localCLI: through the guard, never the action itself."""
        from toolboxv2.tb_core.cliAdapter import guard
        return guard.run(tool, tuple(path), key, row_id, values, admin=admin, confirm=confirm)

    def everything(self, page):
        from toolboxv2.tb_core import cliAdapter
        return cliAdapter.as_text(page)
