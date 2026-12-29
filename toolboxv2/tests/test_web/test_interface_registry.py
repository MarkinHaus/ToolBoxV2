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
        b('reg.register_sub("icli.z", lambda d: got.append(["z", d["n"]]))')
        self.until(lambda: a('wait(reg.publish("icli.x", {"n": 99})) and wait(reg.publish("icli.z", {"n": 1}))')
                   and b("bool(got)"), what="message after the new start")
        self.assertEqual(b("[g for g in got if g[0] != 'z']"), [], "stop() keeps old subscriptions")

    def test_one_failing_callback_does_not_stop_the_others(self):
        a, b = self.spawn(2)
        a.do(START)
        b.do(START + '''
def bad(d): raise ValueError("on purpose")
reg.register_sub("e.x", bad); reg.register_sub("e.x", lambda d: got.append(d["n"]))
''')
        self.assertTrue(a("wait(reg.start())"))
        self.until(lambda: a('wait(reg.publish("e.x", {"n": 1}))') and b("bool(got)"), what="the second callback")

    def test_many_threads_connect_at_once(self):
        p = self.spawn(1)
        p = p[0] if isinstance(p, (list, tuple)) else p
        p.do(START + '''
fails = []
def sub(n):
    try:
        assert reg.register_sub(f"t.{n}", got.append)
    except Exception as e:
        fails.append(repr(e))
ts = [threading.Thread(target=sub, args=(n,)) for n in range(8)]
for t in ts: t.start()
wait(reg.start())
for t in ts: t.join()
''')
        self.assertEqual(p("fails"), [])


if __name__ == "__main__":
    unittest.main()
