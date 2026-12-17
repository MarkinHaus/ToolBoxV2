"""F34: tests/conftest.py stops a tb_logger whose logs_dir lies in a folder that is
being deleted (shutil.rmtree: TemporaryDirectory, addCleanup, tearDown), so the logger
thread does not write into it during the delete ("Directory not empty").
A logger elsewhere keeps running.
"""
import os
import shutil
import tempfile
import unittest
from unittest import mock

import toolboxv2.tb_logger as tbl


def _start_in(home):
    with mock.patch.dict(os.environ, {"TB_HOME": home}):
        tbl.start()
        tbl.get_logger().error("in temp home")


class LoggerStoppedBeforeDeleteTest(unittest.TestCase):

    def setUp(self):
        tbl.shutdown(timeout=1.0)
        self.addCleanup(tbl.shutdown, 1.0)

    def test_with_temporary_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            _start_in(tmp)
            self.assertTrue(tbl._engine.alive())
        self.assertIsNone(tbl._engine, "logger in the deleted folder still running")

    def test_other_folder_deleted_logger_keeps_running(self):
        home = tempfile.mkdtemp(prefix="tbl_iso_home_")
        self.addCleanup(shutil.rmtree, home)
        _start_in(home)
        shutil.rmtree(tempfile.mkdtemp(prefix="tbl_iso_other_"))
        self.assertTrue(tbl._engine is not None and tbl._engine.alive())


if __name__ == "__main__":
    unittest.main()
