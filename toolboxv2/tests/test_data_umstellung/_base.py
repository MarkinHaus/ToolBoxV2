"""Helpers for the tb_data Phase 9 tests (Umstellung, tb_data specs §14, E45).

Rules (docs/devdocs/testing_guide.md): own TB_HOME and HOME per test, the real app in a
child process (a new process = restart), real tb_data files read from outside. No doubles.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURES = REPO_ROOT / "toolboxv2" / "tb_data" / "tests" / "fixtures" / "legacy"
TIMEOUT = 180
MARK = "@@RESULT@@"
_CLEARED = ("TB_HOME", "TB_DATA_KEY", "TB_R_KEY", "DB_MODE_KEY", "DB_MODE_KEY_TEST",
            "IS_OFFLINE_DB", "DEVICE_KEY_DIR", "TB_USER_FILES_DB", "SERVER_ID")


class UmstellungCase(unittest.TestCase):

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="tbd9_")).resolve()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.home, self.userhome = self.tmp / "home", self.tmp / "userhome"
        self.home.mkdir()
        self.userhome.mkdir()
        self.env = {k: v for k, v in os.environ.items()
                    if k not in _CLEARED and not k.startswith(("MINIO_", "CLOUD_"))}
        self.env.update(TB_HOME=str(self.home), HOME=str(self.userhome),
                        USERPROFILE=str(self.userhome), PYTHONPATH=str(REPO_ROOT))
        self._saved = dict(os.environ)
        os.environ.clear()
        os.environ.update(self.env)
        self.addCleanup(self._restore_env)

    def _restore_env(self):
        os.environ.clear()
        os.environ.update(self._saved)

    # -- child processes -----------------------------------------------------------
    def py(self, body: str, check: bool = True):
        """Run `body` in a new Python process; `out = …` in body is returned (JSON)."""
        code = "import json\nout = None\n" + textwrap.dedent(body) + \
               f"\nprint({MARK!r} + json.dumps(out, default=repr), flush=True)\n"
        p = subprocess.run([sys.executable, "-c", code], env=dict(os.environ), cwd=str(self.tmp),
                           capture_output=True, text=True, timeout=TIMEOUT)
        if check and (p.returncode != 0 or MARK not in p.stdout):
            self.fail(f"child failed rc={p.returncode}\nSTDOUT:\n{p.stdout[-3000:]}\n"
                      f"STDERR:\n{p.stderr[-3000:]}")
        line = [ln for ln in p.stdout.splitlines() if ln.startswith(MARK)]
        return json.loads(line[-1][len(MARK):]) if line else None

    def app_py(self, body: str):
        """`body` runs with a real `app = get_app(...)` (TB_HOME of this test)."""
        return self.py("from toolboxv2 import get_app, TBEF\napp = get_app('tbd9-test')\n"
                       + textwrap.dedent(body))

    def tb(self, *argv):
        return subprocess.run([sys.executable, "-m", "toolboxv2", *argv], env=dict(os.environ),
                              cwd=str(self.tmp), capture_output=True, text=True, timeout=TIMEOUT)

    # -- tb_data from outside ----------------------------------------------------------
    @property
    def app_id(self) -> str:
        from toolboxv2.tb_data.cli import default_app_id
        return default_app_id()

    def stored(self, ns: str, key: str, app_id: str = None):
        """Value as JSON from tb_data (new process each time: what a restart sees)."""
        return self.py(f"from toolboxv2 import tb_data\n"
                       f"out = tb_data.open_store({(app_id or self.app_id)!r})"
                       f".namespace({ns!r}).get_json({key!r})")

    def keys(self, ns: str, prefix: str = "", app_id: str = None):
        return self.py(f"from toolboxv2 import tb_data\n"
                       f"out = tb_data.open_store({(app_id or self.app_id)!r})"
                       f".namespace({ns!r}).list({prefix!r})")

    def data_files(self, app_id: str = None):
        d = self.home / ".data" / (app_id or self.app_id)
        return [p for p in d.rglob("*") if p.is_file() and
                (p.name.startswith("tb_data.db") or p.parent.name == "blobs")]

    def assert_not_plain(self, *values, app_id: str = None):
        """Values never in plain text on disk (key names are readable by design, specs §18.2)."""
        files = self.data_files(app_id)
        self.assertTrue(files, "no tb_data files written")
        for p in files:
            raw = p.read_bytes()
            for v in values:
                self.assertFalse((v.encode() if isinstance(v, str) else v) in raw,
                                 f"{v!r} in plain text in {p}")

    # -- legacy system (fixtures made with the old code) ---------------------------------
    def expected_legacy(self) -> dict:
        return json.loads((FIXTURES / "expected.json").read_text(encoding="utf-8"))

    def install_legacy_and_migrate(self, extra_minidict: dict = None) -> dict:
        """Fixtures (old code) into TB_HOME/HOME; `extra_minidict` is added to MiniDictDB.json
        in the old format (Fernet(old device key) of str(dict), as MiniDictDB.exit wrote it)."""
        exp = self.expected_legacy()
        shutil.copytree(FIXTURES / "home", self.home, dirs_exist_ok=True)
        shutil.copytree(FIXTURES / "userhome", self.userhome, dirs_exist_ok=True)
        os.rename(self.home / ".data" / exp["app_id"], self.home / ".data" / self.app_id)
        os.environ["TB_R_KEY"] = exp["TB_R_KEY"]
        if extra_minidict:
            import ast
            from toolboxv2.tb_data.migrate import _OldKey
            path = self.home / ".data" / self.app_id / "MiniDictDB.json"
            old = _OldKey()
            data = ast.literal_eval(old.decrypt(json.loads(path.read_text())["data"].encode()).decode())
            data.update(extra_minidict)
            path.write_text(json.dumps({"data": old.fernet.encrypt(str(data).encode()).decode()}))
        p = self.tb("data", "migrate", "--app-id", self.app_id)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        return exp
