"""Phase 6: Funde beim Bauen, die specs.md nicht nennt."""
import socket
import subprocess
import sys
import time
import unittest

import yaml

from ._helpers import TB_PKG_DIR, ComCase


class ManifestInUseTest(ComCase):

    def test_broken_manifest_does_not_stop_the_bus(self):
        """Halb gespeicherte oder falsche Datei im Betrieb: alte Rechte gelten weiter, danach die neuen."""
        a = self.spawn(self.home("ha"), "a")[0]
        b = self.spawn(self.home("hb"), "b")[0]
        name_b, name_a = self.pair(a, b, {"run": ["f"]})
        a("com.register('f', lambda: 1, reach='global')")
        self.linked(b, a)
        call = f"com.run('f', to={name_a!r}).result(5)"
        path = a.home / "tb-manifest.yaml"
        good = path.read_text()
        for bad in ("com: [", "", good.replace("run:", "rnu:")):
            path.write_text(bad)
            time.sleep(0.6)
            self.assertEqual(b(call), 1, bad[:20])
            self.assertTrue(a("com.is_hub"))
        raw = yaml.safe_load(good)
        raw["com"]["nodes"][name_b]["run"] = []
        path.write_text(yaml.safe_dump(raw))
        self.until(lambda: self._refused(b, call), 5)

    def _refused(self, b, call):
        try:
            b(call)
        except Exception as e:
            return e.type == "NotAllowed"

    def test_taken_port_names_the_setting(self):
        with socket.create_server(("127.0.0.1", 0)) as s:
            with self.assertRaises(AssertionError) as cm:
                self.spawn(self.home(port=s.getsockname()[1]), "a")
        self.assertIn("com.port", str(cm.exception))


class CloseTest(ComCase):

    def test_counted_message_arrives_although_the_channel_closes(self):
        """send() == 1 heisst zugestellt, auch wenn der Empfaenger direkt danach schliesst."""
        a, b = self.spawn(self.home(), "a", "b")
        a.do("""
            def flood():
                n = 0
                for i in range(300):
                    com.openchannel('ready', lambda m: go.set()) if i == 0 else None
                    go.wait(5); go.clear()
                    n += com.send('x', i)
                    com.send('sent', i)
                return n
            go = threading.Event()
            job = threading.Thread(target=lambda: total.append(flood())); total = []
            job.start()
        """)
        b.do("""
            sent, seen = threading.Event(), []
            com.openchannel('sent', lambda m: sent.set())
            for i in range(300):
                com.openchannel('x', lambda m: seen.append(m.data))
                com.send('ready')
                com.closechannel('x')
                sent.wait(5); sent.clear()
        """)
        a.do("job.join(10)")
        time.sleep(0.1)
        self.assertEqual(b("len(seen)"), a("total[0]"))


class NoAsyncioLoopTest(ComCase):

    def test_works_without_zmq_asyncio(self):
        """zmq.asyncio braucht unter Windows tornado; tb_com kommt ohne aus."""
        code = ("import sys, types; p = types.ModuleType('toolboxv2'); p.__path__ = [sys.argv[1]]; "
                "sys.modules['toolboxv2'] = p; import zmq.asyncio; zmq.asyncio.Poller = zmq.asyncio.Socket = None; from toolboxv2 import tb_com; "
                "c = tb_com.open('x'); c.register('f', lambda: 7); print(c.run('f').result(5)); c.close()")
        r = subprocess.run([sys.executable, "-I", "-c", code, str(TB_PKG_DIR)], capture_output=True, text=True,
                           timeout=60, env={**self.env, "TB_HOME": str(self.home())}, cwd=str(self.tmp))
        self.assertEqual(r.stdout.strip(), "7", r.stderr)


if __name__ == "__main__":
    unittest.main()
