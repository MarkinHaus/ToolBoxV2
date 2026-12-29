"""Eine Minu-Seite hinter zwei Web-Workern: der naechste Klick darf beim anderen landen (tb_web specs.md §9)."""
import re

from toolboxv2.tb_web.tests._helpers import WebCase, Ws, http, lan_ip

SETUP = '''
from toolboxv2.mods.Minu.minu_bridge import MinuBridge
from toolboxv2.mods.Minu.core import MinuView, State, Column, Text, Button
import toolboxv2.mods.Minu as Minu
minu = MinuBridge(app)
app.auth = False

@minu.view("/open_zaehler")
class Zaehler(MinuView):
    n = State(0)
    name = State("")
    gruss = "?"                             # kein State: on_mount baut es in jedem Worker neu
    async def on_mount(self):
        self.gruss = "hallo"
    def render(self):
        return Column(Text(f"{self.gruss} n={self.n.value} name={self.name.value}"), Button("+", on_click="plus"))
    async def plus(self, event):
        self.n.value += 1
    async def kaputt(self, event):
        raise ValueError("mit Absicht")

for wert in (None, True, False):
    minu.public = wert
    minu.view(f"/open_{wert}")(type(f"Tuer{wert}", (Zaehler,), {}))
minu.public = None
minu.view("/privat", ws_public=False)(type("WsZu", (Zaehler,), {}))
Minu.register_view("zaehler", Zaehler)
'''


class TwoWorkers(WebCase):

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.a, cls.b = cls.spawn(), cls.spawn()
        for p in (cls.a, cls.b):
            p.do(SETUP)
            p.serve()

    def browser(self):
        """-> (Kopfzeilen mit Cookie, viewId)"""
        first = http(self.a.port, "/open_zaehler?format=json")
        self.assertEqual(first.status, 200, first.text)
        head = {"Cookie": first.headers["Set-Cookie"].split(";")[0]}
        return head, first.json

    def click(self, p, head, view_id, handler="plus", **data):
        return http(p.port, "/open_zaehler/event", headers=head,
                    data={"viewId": view_id, "handler": handler, "data": data})

    def test_clicks_on_both_workers_count_together(self):
        head, page = self.browser()
        for i, p in enumerate((self.a, self.b, self.b, self.a, self.b), 1):
            got = self.click(p, head, page["viewId"])
            self.assertEqual(got.status, 200, got.text)
            self.assertEqual(got.json["view"]["state"]["n"], i)
            self.assertIn(f"hallo n={i} ", got.text)
        self.click(self.a, head, page["viewId"], "__state_update__", path="name", value="Anna")
        again = http(self.b.port, "/open_zaehler?format=json", headers=head).json
        self.assertEqual((again["viewId"], again["view"]["state"]["n"], again["view"]["state"]["name"]),
                         (page["viewId"], 5, "Anna"))

    def test_ws_on_the_other_worker(self):
        head, page = self.browser()
        ws = Ws(self.b.port, "/ws/open_zaehler", headers=head)
        ws.send({"type": "init", "sessionId": page["sessionId"]})
        self.assertEqual(ws.recv()["type"], "init_ok")
        self.click(self.a, head, page["viewId"])
        ws.send({"type": "event", "viewId": page["viewId"], "handler": "plus"})
        got = ws.recv()
        while got["type"] != "event_result":
            got = ws.recv()
        self.assertEqual(got["view"]["state"]["n"], 2)
        ws.close()

    def test_nobody_gets_the_view_of_somebody_else(self):
        head, page = self.browser()
        self.click(self.a, head, page["viewId"], "__state_update__", path="name", value="geheim")
        other_head, other = self.browser()
        self.assertNotEqual(other["viewId"], page["viewId"])
        self.assertEqual(other["view"]["state"]["name"], "")
        got = self.click(self.a, other_head, page["viewId"])        # fremde viewId: es zaehlt die eigene Seite
        self.assertEqual((got.json["view"]["viewId"], got.json["view"]["state"]["name"]), (other["viewId"], ""))
        ws = Ws(self.a.port, "/ws/open_zaehler", headers=other_head)
        ws.send({"type": "init", "sessionId": "geraten"})
        self.assertEqual(ws.recv()["type"], "error")
        ws.close()

    def test_module_pages_of_minu_too(self):
        token = self.a("login('minu')")
        first = http(self.a.port, "/api/Minu/render?view=zaehler&format=json", token=token)
        data = first.json.get("result", {}).get("data") or first.json
        self.assertIn("viewId", data, first.text)
        for i, p in enumerate((self.b, self.a, self.b), 1):
            got = http(p.port, "/api/Minu/event", token=token, data={
                "session_id": data["sessionId"], "view_id": data["viewId"], "handler": "plus"})
            self.assertEqual(got.status, 200, got.text)
            self.assertEqual(p(f"Minu._sessions[{data['sessionId']!r}].get_view({data['viewId']!r}).n.value"), i)

    def test_who_gets_in_from_the_network(self):
        lan, token = lan_ip(), self.a("login('gast')")
        app_auth = self.a("app.auth")
        self.a.do("app.auth = None")
        try:
            for wert, fremd in ((None, 401), (True, 200), (False, 401)):
                for path, data in ((f"/open_{wert}?format=json", None), (f"/open_{wert}/event", {"handler": "plus"})):
                    with self.subTest(path):
                        far = http(self.a.port, path, host=lan, data=data).status
                        self.assertEqual(far == 401, fremd == 401, far)
                        self.assertNotEqual(http(self.a.port, path, host=lan, data=data, token=token).status, 401)
            self.assertEqual(http(self.a.port, "/open_None?format=json").status, 200)       # localhost
            self.assertEqual(http(self.a.port, "/open_False?format=json").status, 401)
        finally:
            self.a.do(f"app.auth = {app_auth}")
        ws = Ws(self.a.port, "/ws/privat", host=lan)
        self.addCleanup(ws.close)
        self.assertEqual(ws.code(), 1008)

    def test_error_details_only_for_this_machine(self):
        lan = lan_ip()
        for host, sees in (("127.0.0.1", True), (lan, False)):
            first = http(self.a.port, "/open_True?format=json", host=host)
            head = {"Cookie": first.headers["Set-Cookie"].split(";")[0]}
            got = http(self.a.port, "/open_True/event", host=host, headers=head,
                       data={"viewId": first.json["viewId"], "handler": "kaputt", "data": {}})
            ws = Ws(self.a.port, "/ws/open_True", host=host, headers=head)
            self.addCleanup(ws.close)
            ws.send({"type": "init", "sessionId": first.json["sessionId"]})
            self.assertEqual(ws.recv()["type"], "init_ok")
            ws.send({"type": "event", "viewId": first.json["viewId"], "handler": "kaputt"})
            for text in (got.text, str(ws.recv())):
                with self.subTest(host=host, text=text[:80]):
                    self.assertIn("mit Absicht" if sees else "Something went wrong", text)
                    self.assertEqual(any(w in text for w in ("mit Absicht", "Traceback", ".py")), sees)

    def test_only_changes_are_written_and_old_views_go(self):
        self.a.do("""
            import time as zeit
            from toolboxv2.mods.Minu import saved
            asyncio.set_event_loop(asyncio.new_event_loop())
            eins = Zaehler(); saved.save("s", "z", eins)
            zwei = Zaehler(); zwei._view_id = eins._view_id
            key = f"s/{eins._view_id}"
            saved._take(zwei, saved._ns().get_json(key))
            eins.n.value, zwei.name.value = 5, "Anna"
            saved.save("s", "z", eins); saved.save("s", "z", zwei)
            saved._ns().set_json("alt/x", {"name": "z", "at": zeit.time() - 2 * saved.KEEP_S, "rev": 1, "state": {}})
        """)
        self.assertEqual(self.a("[saved._ns().get_json(key)['state'][k] for k in ('n', 'name')]"), [5, "Anna"])
        self.a.do("saved._purged = 0; eins.n.value = 6; saved.save('s', 'z', eins)")
        self.assertEqual(self.a("[saved._ns().get_json(k) is None for k in ('alt/x', key)]"), [True, False])

    def test_page_calls_its_own_address_for_ws(self):
        html = http(self.a.port, "/open_zaehler", headers={"Accept": "text/html"}).text
        self.assertIn("window.location.host + '/ws'", html)
        self.assertIsNone(re.search(r"8468|TB_WS_PORT", html))
