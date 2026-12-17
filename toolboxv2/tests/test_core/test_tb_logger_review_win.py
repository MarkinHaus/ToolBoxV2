"""OODA 5 tb_logger, Markin's review on Windows (2026-12-17).

F43  Windows: the sender lock sat on byte 0 of .sender.lock. msvcrt locks are
     mandatory, so every read of that file failed (PermissionError in
     test_send.py:43). The lock now sits far beyond EOF.
F44  exc_info given as an exception instance (not a tuple) lost the entry
     (TypeError in to_entry -> handleError).
F45  a day file replaced by a shorter one (deleted by hand, recreated) was
     never sent again: the stored offset was beyond its end.
F46  docker output was decoded with the platform default (cp1252 on Windows):
     a byte it cannot map raised UnicodeDecodeError instead of a clear message.
"""
import logging
import os
import sys
import types
import unittest
from unittest import mock

from toolboxv2.tb_logger import files
from toolboxv2.tb_logger.record import to_entry
from toolboxv2.tb_logger.tests._helpers import LoggerCase, wait_until


class _FakeMsvcrt(types.ModuleType):
    LK_NBLCK, LK_UNLCK = 2, 0

    def __init__(self):
        super().__init__("msvcrt")
        self.calls = []

    def locking(self, fd, mode, n):
        self.calls.append((mode, os.lseek(fd, 0, os.SEEK_CUR), n))


class LockByteTest(LoggerCase):

    def test_windows_lock_is_beyond_eof_for_lock_and_unlock(self):
        fake = _FakeMsvcrt()
        lock = files.SenderLock(self.home / "lockdir")
        with mock.patch.dict(sys.modules, {"msvcrt": fake}), mock.patch.object(files.os, "name", "nt"):
            self.assertTrue(lock.try_acquire())
            lock.release()
        self.assertEqual([(2, files.LOCK_BYTE, 1), (0, files.LOCK_BYTE, 1)], fake.calls)
        self.assertGreater(files.LOCK_BYTE, 2 ** 30)       # never inside a real file

    @unittest.skipUnless(os.name == "nt", "real msvcrt lock: Windows only")
    def test_windows_locked_file_stays_readable_and_exclusive(self):
        a, b = files.SenderLock(self.home / "l"), files.SenderLock(self.home / "l")
        self.assertTrue(a.try_acquire())
        try:
            self.assertEqual("", a.path.read_text(encoding="utf-8"))   # was PermissionError
            self.assertFalse(b.try_acquire())                           # still exclusive
        finally:
            a.release()
        self.assertTrue(b.try_acquire())
        b.release()


class ExcInstanceTest(unittest.TestCase):

    def _record(self, exc_info):
        return logging.LogRecord("x", logging.ERROR, __file__, 1, "failed", None, exc_info)

    def test_exception_instance_keeps_traceback(self):
        try:
            raise ValueError("boom")
        except ValueError as e:
            err = e
        entry = to_entry(self._record(err), "inst")
        self.assertEqual("failed", entry["msg"])
        self.assertIn("ValueError: boom", entry["exc"])
        self.assertIn("raise ValueError", entry["exc"])

    def test_garbage_exc_info_keeps_entry(self):
        entry = to_entry(self._record(("not", "a", "tuple")), "inst")
        self.assertEqual("failed", entry["msg"])
        self.assertIn("unformattable", entry["exc"])


class ReplacedFileTest(LoggerCase):

    def test_shorter_replacement_file_is_sent(self):
        srv = self.server()
        self.start(endpoint=srv.endpoint)
        log = self.tbl.get_logger()
        log.error("first " + "x" * 400)
        self.assertTrue(self.tbl.flush())
        (day_file,) = self.files("error")
        day_file.unlink()                               # removed by hand, same day
        log.error("second")
        self.assertTrue(self.tbl.flush())
        wait_until(lambda: len(srv.records("error_logs")) >= 2, timeout=5)
        self.assertEqual(["first " + "x" * 400, "second"],
                         [r["msg"] for r in srv.records("error_logs")])

    def test_cleanup_keeps_unsent_replacement(self):
        logs = self.home / "logs2"
        logs.mkdir()
        p = logs / "error-2000-01-01.jsonl"
        p.write_bytes(b'{"msg":"new"}\n')
        files.save_state(logs, {p.name: 10_000})        # offset of the old, longer file
        deleted = files.cleanup(logs, max_age_days=1, max_size_mb=100, keep_audit=True,
                                sending={"error"}, today="2026-12-17")
        self.assertEqual([], deleted)
        self.assertTrue(p.exists())


class DockerOutputTest(LoggerCase):

    def test_undecodable_docker_output_gives_setup_error(self):
        from toolboxv2.tb_logger import openobserve
        bindir = self.home / "bin"
        bindir.mkdir()
        code = ("import sys; sys.stdout.buffer.write('\u2550 ok '.encode() + b'\\x90\\xff\\n');"
                " sys.stderr.buffer.write(b'bad \\x90\\xff'); sys.exit(1)")
        script = bindir / "fake_docker.py"
        script.write_text(code, encoding="utf-8")
        if os.name == "nt":
            (bindir / "docker.bat").write_text(f'@"{sys.executable}" "{script}" %*\n', encoding="utf-8")
        else:
            exe = bindir / "docker"
            exe.write_text(f"#!{sys.executable}\n{code}\n", encoding="utf-8")
            exe.chmod(0o755)
        with mock.patch.dict(os.environ, {"PATH": str(bindir) + os.pathsep + os.environ["PATH"]}):
            proc = openobserve._docker("version", check=False)
            self.assertIn("\u2550 ok", proc.stdout)
            with self.assertRaises(openobserve.ServerSetupError) as cm:
                openobserve._docker("version")
        self.assertIn("bad", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
