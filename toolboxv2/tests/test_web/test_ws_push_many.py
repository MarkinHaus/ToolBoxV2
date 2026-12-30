"""Many messages at the same moment from one process: none gets lost on the way to another (tb_web_push/OODA4_bericht.md)."""
from toolboxv2.tb_web.tests._helpers import WebCase, Ws


class ManyAtOnceTest(WebCase):

    def test_all_arrive_on_the_other_process(self):
        receiver, sender = self.spawn(2)
        receiver.serve()
        ws = Ws(receiver.port, "/ws/frei")
        self.addCleanup(ws.close)
        ws.send({"raum": "r"})
        ws.recv()
        sender.do('''
            from toolboxv2.tb_web.ws import hub as webhub
            webhub().install(tb)
            async def many():
                await asyncio.gather(*(tb.ws_broadcast("r", {"n": n}) for n in range(300)))
        ''')
        sender("asyncio.run(many())")
        got = []
        try:
            while len(got) < 300:
                got.append(ws.recv(3)["n"])
        except TimeoutError:
            pass
        self.assertEqual(sorted(got), list(range(300)))
