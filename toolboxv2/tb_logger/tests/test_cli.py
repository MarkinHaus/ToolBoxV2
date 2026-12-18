"""specs.md §10, E16: `tb logs` = tb_logger.cli.main(argv) -> exit code.

Called as the `tb logs ...` dispatcher calls it (P: argv after "logs").
"""
import contextlib
import io
import unittest

from ._helpers import LoggerCase
from toolboxv2 import tb_manifest as tm


class CliTest(LoggerCase):

    def run_cli(self, *argv):
        from toolboxv2.tb_logger import cli
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = cli.main(list(argv))
        return code, out.getvalue()

    def test_status_lists_every_category(self):
        self.start()
        self.tbl.get_logger().error("x")
        self.tbl.flush()
        code, out = self.run_cli("status")
        self.assertEqual(code, 0)
        for cat in ("system", "audit", "error"):
            self.assertIn(cat, out)

    def test_tail_prints_last_lines(self):
        self.start()
        for i in range(5):
            self.tbl.get_logger().error("line %d", i)
        self.tbl.flush()
        code, out = self.run_cli("tail", "error", "-n", "2")
        self.assertEqual(code, 0)
        self.assertNotIn("line 2", out)
        self.assertIn("line 3", out)
        self.assertIn("line 4", out)

    def test_send_switch_persists_in_manifest_keeps_env_syntax(self):
        self.start()
        code, _ = self.run_cli("send", "on", "system")
        self.assertEqual(code, 0)
        self.assertTrue(tm.get_manifest(reload=True).observability.send.system)
        text = (self.home / "tb-manifest.yaml").read_text(encoding="utf-8")
        self.assertIn("${OPENOBSERVE_INGEST_TOKEN:}", text)
        code, _ = self.run_cli("send", "off", "error")
        self.assertFalse(tm.get_manifest(reload=True).observability.send.error)

    def test_unknown_category_fails(self):
        self.start()
        code, _ = self.run_cli("send", "on", "telemetry")
        self.assertNotEqual(code, 0)


if __name__ == "__main__":
    unittest.main()
