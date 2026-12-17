"""OODA 5 tb_logger, F33: code that replaces the handlers of every logger
(`logger.handlers = [NullHandler()]`, like tests/a_util.py) silenced tb_logger
for good. `start()` puts its handlers back.
"""
import logging
import unittest

from toolboxv2.tb_logger.tests._helpers import LoggerCase


def _strip_all_handlers():
    for lg in logging.Logger.manager.loggerDict.values():
        if isinstance(lg, logging.Logger):
            lg.handlers = [logging.NullHandler()]


class HandlersRestoredTest(LoggerCase):

    def setUp(self):
        super().setUp()
        lg = logging.getLogger("toolboxV2")
        saved, prop = list(lg.handlers), lg.propagate
        self.addCleanup(setattr, lg, "propagate", prop)
        self.addCleanup(setattr, lg, "handlers", saved)

    def test_stripped_before_start(self):
        _strip_all_handlers()
        log = self.start()
        log.error("after strip")
        self.assertTrue(self.tbl.flush(timeout=5.0))
        self.assertEqual(["after strip"], [e["msg"] for e in self.lines("error")])

    def test_stripped_while_running_then_start_again(self):
        log = self.start()
        _strip_all_handlers()
        self.tbl.start()                             # e.g. the App starts again
        log.error("again")
        self.assertTrue(self.tbl.flush(timeout=5.0))
        entries = self.lines("error")
        self.assertEqual(["again"], [e["msg"] for e in entries])
        self.assertEqual("tbv2_test", entries[0]["instance"])
        queue_handlers = [h for h in log.handlers if type(h).__name__ == "QueueHandler"]
        self.assertEqual(1, len(queue_handlers))


if __name__ == "__main__":
    unittest.main()
