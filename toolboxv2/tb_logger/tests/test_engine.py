"""specs.md E4, E5, §3 (flush/shutdown, timeouts), §6: one thread, the caller
never blocks, nothing is ever discarded, shutdown limits only the sending.
"""
import multiprocessing as mp
import os
import threading
import time
import unittest

from ._helpers import FakeO2, LoggerCase, STREAMS, free_port, wait_until


def _child_logs(home):            # runs in a forked/spawned child
    os.environ["TB_HOME"] = home
    import toolboxv2.tb_logger as tbl
    tbl.start()
    tbl.get_logger().error("from child %d", os.getpid())
    tbl.shutdown()


class NonBlockingTest(LoggerCase):

    def test_emit_does_not_wait_for_slow_network(self):
        srv = self.server(delay=3.0)                 # every POST takes 3 s
        self.start(endpoint=srv.endpoint, send={"system": True})
        log = self.tbl.get_logger()
        log.warning("warm up")                       # sender is now stuck in a POST
        wait_until(lambda: srv.ingest_requests())
        t = time.perf_counter()
        for i in range(2000):
            log.warning("msg %d", i)
        self.assertLess(time.perf_counter() - t, 1.0)

    def test_one_logger_thread(self):
        srv = self.server()
        before = {t.name for t in threading.enumerate()}
        self.start(endpoint=srv.endpoint, send={"system": True, "audit": True})
        added = [t for t in threading.enumerate() if t.name not in before]
        self.assertEqual([t.name for t in added], ["tb-logger"])


class NeverDiscardTest(LoggerCase):

    def test_outage_then_everything_sent_once(self):
        port = free_port()                           # nothing listens yet
        self.start(endpoint=f"https://127.0.0.1:{port}")
        log = self.tbl.get_logger()
        for i in range(3000):
            log.error("e%d", i)
        self.assertFalse(self.tbl.flush(timeout=0.5))   # cannot send: still pending
        self.assertEqual(len(self.lines("error")), 3000)
        self.assertGreater(self.tbl.status()["error"]["pending"], 0)
        srv = self.server(port=port)                 # target comes back
        wait_until(lambda: len(srv.records(STREAMS["error"])) >= 3000, timeout=90)
        msgs = [r["msg"] for r in srv.records(STREAMS["error"])]
        self.assertEqual(msgs, [f"e{i}" for i in range(3000)])
        wait_until(lambda: self.tbl.status()["error"]["pending"] == 0)


class ShutdownTimeoutTest(LoggerCase):
    """Queue always fully on disk; sending is cut after 3 s (30 s in debug)."""

    def _shutdown_against_slow_server(self, debug):
        srv = self.server(delay=6.0)
        self.start(endpoint=srv.endpoint, debug=debug)
        for i in range(500):
            self.tbl.get_logger().error("s%d", i)
        t = time.perf_counter()
        self.tbl.shutdown()
        return srv, time.perf_counter() - t

    def test_default_cuts_sending_after_3s_queue_on_disk(self):
        srv, took = self._shutdown_against_slow_server(debug=False)
        self.assertGreaterEqual(took, 2.5)
        self.assertLess(took, 5.5)
        self.assertEqual(len(self.lines("error")), 500)
        self.assertEqual(srv.records(STREAMS["error"]), [])   # answer came too late

    def test_debug_waits_up_to_30s(self):
        srv, took = self._shutdown_against_slow_server(debug=True)
        self.assertGreaterEqual(took, 5.5)
        self.assertLess(took, 30.5)
        self.assertEqual(len(srv.records(STREAMS["error"])), 500)

    def test_unsent_rest_goes_out_on_next_start(self):
        port = free_port()
        self.start(endpoint=f"https://127.0.0.1:{port}")
        self.tbl.get_logger().error("left over")
        self.tbl.shutdown()
        srv = self.server(port=port)
        self.start(endpoint=srv.endpoint)
        wait_until(lambda: srv.records(STREAMS["error"]))
        self.assertEqual([r["msg"] for r in srv.records(STREAMS["error"])], ["left over"])


class ChildProcessTest(LoggerCase):
    """§3: a child process (fork where the OS has it, spawn otherwise) logs too."""

    def test_child_records_reach_the_file(self):
        self.start()
        self.tbl.get_logger().error("from parent")
        self.tbl.flush()
        method = "fork" if "fork" in mp.get_all_start_methods() else "spawn"
        p = mp.get_context(method).Process(target=_child_logs, args=(str(self.home),))
        p.start()
        p.join(60)
        self.assertEqual(p.exitcode, 0)
        self.tbl.flush()
        msgs = [r["msg"] for r in self.lines("error")]
        self.assertEqual(msgs[0], "from parent")
        self.assertEqual(msgs[1:], [f"from child {p.pid}"])


if __name__ == "__main__":
    unittest.main()
