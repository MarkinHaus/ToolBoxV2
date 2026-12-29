"""specs.md §3: tb_com laedt nur tb_manifest, tb_logger und pyzmq; tb_data nur fuer share."""
import subprocess
import sys
import unittest

from ._helpers import TB_PKG_DIR, ComCase

_MODS = "sorted({m.split('.')[1] for m in sys.modules if m.startswith('toolboxv2.')})"


class IsolationTest(ComCase):

    def test_full_use_loads_only_its_own(self):
        a, = self.spawn(self.home(), "a", fresh=True)
        a("com.openchannel('x', rec)")
        a("com.register('f', lambda: 1)")
        a("[com.send('x', 1), com.run('f').result(5), com.status(), com.invite()]")
        self.assertEqual(a(_MODS), ["tb_com", "tb_logger", "tb_manifest"])

    def test_import_is_lazy(self):
        """`import toolboxv2.tb_com` allein laedt kein zmq (wie tb_data, tb_manifest)."""
        code = ("import sys, types; p = types.ModuleType('toolboxv2'); p.__path__ = [sys.argv[1]]; "
                "sys.modules['toolboxv2'] = p; import toolboxv2.tb_com as c; before = 'zmq' in sys.modules; "
                "c.open; print(before, 'zmq' in sys.modules)")
        r = subprocess.run([sys.executable, "-I", "-c", code, str(TB_PKG_DIR)], capture_output=True, text=True, timeout=60)
        self.assertEqual(r.stdout.split(), ["False", "True"], r.stderr)

    def test_every_error_is_a_com_error(self):
        a, = self.spawn(self.home(), "a")
        names = ["NotReachable", "NodeLost", "ProcessLost", "NoWorker", "TaskFailed", "TaskTimeout",
                 "TaskCancelled", "NotAllowed", "InviteError", "MessageTooLarge", "StreamBroken",
                 "ComKeyError", "ComClosed"]
        self.assertEqual(a(f"[n for n in {names!r} if not issubclass(getattr(tb_com, n), tb_com.ComError)]"), [])


if __name__ == "__main__":
    unittest.main()
