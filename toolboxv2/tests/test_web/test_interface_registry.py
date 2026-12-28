"""interface_registry between two real processes (icli -> Minu, GUI -> icli)."""
import unittest

from toolboxv2.tb_web.tests._helpers import WebCase

START = '''
import asyncio, threading
from toolboxv2.utils.system.interface_registry import get_registry
reg, got = get_registry(), []
loop = asyncio.new_event_loop(); threading.Thread(target=loop.run_forever, daemon=True).start()
def wait(coro): return asyncio.run_coroutine_threadsafe(coro, loop).result(10)
'''


class InterfaceRegistryTest(WebCase):

    def test_messages_by_id_and_prefix_in_order(self):
        a, b = self.spawn(2)
        for p in (a, b):
            p.do(START)
        a.do('reg.publish_sync("icli.x", {"n": 0})')                # before start(): no error, nothing is sent
        self.assertFalse(a('wait(reg.publish("icli.x", {"n": 0}))'))
        self.assertTrue(b('reg.register_sub("icli.x", lambda d: got.append(["one", d["n"]]))'))
        self.assertTrue(b('reg.register_sub("icli.", lambda d: got.append(["all", d["n"]]), filter_prefix=True)'))
        b.do('''
            async def co(d): got.append(["co", d["n"]])
            async def sub(): return reg.register_sub("icli.x", co)
            assert wait(sub())
        ''')
        self.assertTrue(a("wait(reg.start())"))
        self.until(lambda: a('wait(reg.publish("icli.y", {"n": 0}))') and b("bool(got)"), what="first message")
        b.do("got.clear()")
        a.do('for n in range(1, 21): reg.publish_sync("icli.x", {"n": n, "path": __import__("pathlib").Path("p")})')
        self.until(lambda: b("len([g for g in got if g[1]])") == 60)
        for kind in ("one", "all", "co"):
            self.assertEqual(b(f"[n for k, n in got if k == {kind!r} and n]"), [*range(1, 21)], kind)

        b.do("wait(reg.stop()); got.clear()")
        a('wait(reg.publish("icli.x", {"n": 99}))')
        self.assertTrue(b("wait(reg.start())"))
        self.assertEqual(b("got"), [])


if __name__ == "__main__":
    unittest.main()
