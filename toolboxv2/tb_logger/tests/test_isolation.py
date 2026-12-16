"""specs.md E3, §2: tb_logger depends only on the stdlib and tb_manifest.

A fresh `python -I` registers `toolboxv2` as a bare namespace (no
toolboxv2/__init__.py side effects), uses the full public API against a temp
TB_HOME and reports every toolboxv2 module that got loaded (Regel 6: in a
child process only).
"""
import json
import unittest

from ._helpers import CHILD_PRELUDE, TB_PKG_DIR, LoggerCase, manifest_yaml, run_python

_USE = CHILD_PRELUDE + r"""
import toolboxv2.tb_logger as tbl
from toolboxv2.tb_logger import cli, openobserve
log = tbl.start()
log.error("iso")
tbl.AuditLogger(log).log_action("u", "A", "/r")
tbl.status()
cli.main(["status"])
tbl.shutdown()
print(json.dumps({"foreign": foreign()}))
"""


class IsolationTest(LoggerCase):

    def test_full_api_loads_only_tb_logger_and_tb_manifest(self):
        import os
        self.write_manifest(manifest_yaml())
        proc = run_python(_USE, args=[str(TB_PKG_DIR)], env=dict(os.environ), cwd=str(self.tmp))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        out = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertEqual(out["foreign"], [])
        self.assertEqual(len(self.lines("error")), 1)


if __name__ == "__main__":
    unittest.main()
