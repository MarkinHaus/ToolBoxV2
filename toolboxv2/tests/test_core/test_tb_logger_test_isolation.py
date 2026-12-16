"""F34: tests/conftest.py stops a tb_logger that a test started in its own temp
TB_HOME before the test's cleanups run (rmtree would race the logger thread).
A logger in the session TB_HOME keeps running.
"""
import os
import shutil
import tempfile
import unittest
from unittest import mock

import toolboxv2.tb_logger as tbl


class LoggerStoppedBeforeCleanupsTest(unittest.TestCase):

    def test_temp_home_logger_stopped_before_cleanups(self):
        tmp = tempfile.mkdtemp(prefix="tbl_iso_")
        self.addCleanup(shutil.rmtree, tmp)          # would fail if the thread still wrote
        self.addCleanup(self._assert_stopped)        # LIFO: runs before the rmtree
        tbl.shutdown(timeout=1.0)
        with mock.patch.dict(os.environ, {"TB_HOME": tmp}):
            tbl.start()
            tbl.get_logger().error("in temp home")
        self.assertTrue(tbl._engine is not None and tbl._engine.alive())

    def _assert_stopped(self):
        self.assertIsNone(tbl._engine, "logger in a temp TB_HOME still running at cleanup")


if __name__ == "__main__":
    unittest.main()
