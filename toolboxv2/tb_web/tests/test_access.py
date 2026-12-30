"""specs.md §5: jede Zeile der Tabellen, von localhost, aus dem Netz, hinter einem Proxy. HTTP, SSE und WS."""
from ._helpers import Refused, WebCase, Ws, http, lan_ip

MODS = {"open_modules": ["Offen", "CloudM.Extra"],
        "level_requirements": {"Stufe": 2, "Probe.open_hallo": 1}}


class AccessCase(WebCase):
    MANIFEST = {"mods": MODS}

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.p = cls.spawn().serve()
        cls.port = cls.p.port
        cls.token = {None: None, **{n: cls.p(f"login({n!r}, {lv})")
                                    for n, lv in (("nutzer", 1), ("vertraut", 2), ("admin", -1))}}

    def ws_code(self, path, **kw):
        """None = Verbindung steht, sonst der Code, mit dem der Server schliesst."""
        ws = Ws(self.port, path, **kw)
        try:
            ws.send({"a": 1})
            m = ws.ws
            from ._helpers import in_loop
            got = in_loop(m.receive(10))
            return None if isinstance(got.data, str) and "ACCESS_DENIED" not in got.data else m.close_code
        finally:
            ws.close()


class ModLevelTest(AccessCase):

    #            Funktion                ohne  nutzer vertraut admin
    TABLE = {
        "Probe/hallo":                  (401, 200, 200, 200),       # Zeile 7: Standard
        "Probe/open_hallo":             (401, 200, 200, 200),       # Zeile 2 vor 3
        "Stufe/hallo":                  (401, 403, 200, 200),       # Zeile 5
        "Stufe/open_hallo":             (200, 200, 200, 200),       # Zeile 3 vor 5
        "ToolBox/hallo":                (401, 403, 403, 200),       # Zeile 4: Vorgabe im Manifest
        "ToolBox/open_hallo":           (200, 200, 200, 200),       # Zeile 3 vor 4
        "Offen/hallo":                  (200, 200, 200, 200),       # Zeile 6
        "CloudM.Extra/hallo":           (401, 200, 200, 200),       # Zeile 6: nie fuer CloudM.*
    }

    def test_every_rule_over_api_and_sse(self):
        for prefix in ("/api/", "/sse/"):
            for fn, wanted in self.TABLE.items():
                got = tuple(http(self.port, prefix + fn, token=t).status for t in self.token.values())
                with self.subTest(prefix + fn):
                    self.assertEqual(got, wanted)

    def test_same_rules_over_ws(self):
        """Zu wenig Rechte: Schliessen mit 1008, kein Aufruf des Handlers."""
        for path, wanted in {"/ws/Probe/open_echo": (None, None, None, None),
                             "/ws/Probe/echo": (1008, None, None, None),
                             "/ws/ToolBox/echo": (1008, 1008, 1008, None)}.items():
            got = tuple(self.ws_code(path, headers={"Authorization": f"Bearer {t}"} if t else None)
                        for t in self.token.values())
            with self.subTest(path):
                self.assertEqual(got, wanted)

    def test_handler_named_in_the_message_is_checked_too(self):
        """Ueber die allgemeine Verbindung /ws kommt niemand an der Regel vorbei."""
        ws = Ws(self.port, "/ws")
        for handler in ("Probe/echo", "ToolBox/echo"):
            ws.send({"handler": handler})
            self.assertEqual(ws.recv()["code"], "ACCESS_DENIED")
        ws.close()
        ws = Ws(self.port, "/ws", headers={"Authorization": f"Bearer {self.token['admin']}"})
        ws.send({"handler": "ToolBox/echo"})
        self.assertIn("mod", ws.recv())
        ws.close()

    def test_not_exported_stays_hidden_even_for_admins(self):
        for fn in ("Probe/intern", "Probe/open_intern"):
            self.assertEqual(http(self.port, f"/api/{fn}", token=self.token["admin"]).status, 404)

    def test_a_normal_user_still_gets_the_own_profile(self):
        """S3: die Seite ruft als normaler Nutzer CloudM.Auth auf; fremde Profile bleiben zu."""
        a = http(self.port, "/api/CloudM.Auth/get_user_data", data={}, token=self.token["nutzer"])
        self.assertEqual((a.status, a.json["result"]["data"]["username"]), (200, "nutzer"), a)
        a = http(self.port, "/api/CloudM.Auth/get_user_data", data={"user_id": "id-admin"}, token=self.token["nutzer"])
        self.assertNotIn("admin@example.test", a.text)
        self.assertEqual(http(self.port, "/api/CloudM.Auth/get_user_data", data={}).status, 401)

    def test_login_functions_are_open(self):
        """Ohne sie kaeme niemand hinein: die Regel laesst durch, die Funktion entscheidet."""
        a = http(self.port, "/api/CloudM.Auth/validate_session", data={"session_token": self.token["nutzer"]})
        self.assertEqual((a.status, a.json["result"]["data"]["user_name"]), (200, "nutzer"), a)


class AdminModulesTest(AccessCase):
    """Eigene Werte im Manifest ersetzen die Vorgabe."""
    MANIFEST = {"mods": {"admin_modules": ["Probe"], "level_requirements": {"Probe.hallo": 1, "ToolBox.hallo": 0}}}

    def test_values_from_the_manifest(self):
        for fn, wanted in {"Probe/open_wer": (200, 200, 200, 200),
                           "Probe/hallo": (401, 200, 200, 200),         # Zeile 2 vor 4
                           "ToolBox/hallo": (200, 200, 200, 200),       # Level 0 = oeffentlich
                           "Offen/hallo": (401, 200, 200, 200)}.items():
            with self.subTest(fn):
                self.assertEqual(tuple(http(self.port, f"/api/{fn}", token=t).status
                                       for t in self.token.values()), wanted)
        self.assertEqual(self.ws_code("/ws/Probe/echo", headers={"Authorization": f"Bearer {self.token['nutzer']}"}),
                         1008)


class FastTbRuleTest(AccessCase):

    PROXY = ({"X-Forwarded-For": "203.0.113.7"}, {"X-Real-IP": "203.0.113.7"}, {"Forwarded": "for=203.0.113.7"},
             {"Host": "example.test"})

    def test_without_a_setting_localhost_or_open_else_login(self):
        lan = lan_ip()
        for path, local, net in (("/normal", 200, 401), ("/oeffentlich", 200, 200), ("/frei", 200, 200),
                                 ("/zu", 401, 401), ("/health", 200, 200), ("/gibtsnicht", 404, None)):
            with self.subTest(path):
                self.assertEqual(http(self.port, path).status, local)
                if net:
                    self.assertEqual(http(self.port, path, host=lan).status, net)
                    self.assertEqual(http(self.port, path, host=lan, token=self.token["nutzer"]).status, 200)

    def test_behind_a_proxy_nobody_is_localhost(self):
        for h in self.PROXY:
            with self.subTest(h):
                self.assertEqual(http(self.port, "/normal", headers=h).status, 401)
                self.assertEqual(self.ws_code("/ws/normal", headers=h), 1008)
                self.assertEqual(http(self.port, "/metrics", headers=h).status, 401)

    def test_from_the_net_claiming_to_be_localhost(self):
        """Die Host-Zeile schreibt der Absender: `Host: localhost` aus dem Netz oeffnet nichts."""
        lan, claim = lan_ip(), {"Host": "localhost"}
        self.assertEqual(http(self.port, "/normal", host=lan, headers=claim).status, 401)
        self.assertEqual(http(self.port, "/metrics", host=lan, headers=claim).status, 401)
        self.assertEqual(self.ws_code("/ws/normal", host=lan, headers=claim), 1008)

    def test_ws_same_rules(self):
        lan = lan_ip()
        for path, local, net in (("/ws/normal", None, 1008), ("/ws/open_normal", None, None),
                                 ("/ws/frei", None, None), ("/ws/zu", 1008, 1008)):
            with self.subTest(path):
                self.assertEqual(self.ws_code(path), local)
                self.assertEqual(self.ws_code(path, host=lan), net)
                self.assertIsNone(self.ws_code(path, host=lan,
                                               headers={"Authorization": f"Bearer {self.token['nutzer']}"}))
        self.assertEqual([v for _, v in self.notes("ws_auf")].count(""), 0)

    def test_refused_ws_never_reaches_the_handler(self):
        before = len(self.notes("ws_auf"))
        self.assertEqual(self.ws_code("/ws/zu"), 1008)
        self.assertEqual(len(self.notes("ws_auf")), before)

    def test_static_files_need_the_same(self):
        d = self.tmp / "st"
        (d / "web" / "assets").mkdir(parents=True, exist_ok=True)
        (d / "web" / "assets" / "login.html").write_text("Anmeldung")
        (d / "liste.txt").write_text("inhalt")
        self.p.do(f'app.mount_static("", {str(d)!r})')
        lan = lan_ip()
        self.assertEqual(http(self.port, "/liste.txt").text, "inhalt")
        self.assertEqual(http(self.port, "/liste.txt", host=lan).status, 401)
        self.assertEqual(http(self.port, "/web/assets/login.html", host=lan).text, "Anmeldung")

    def test_browser_goes_to_login_and_back(self):
        a = http(self.port, "/zu", headers={"Accept": "text/html,*/*"})
        self.assertEqual((a.status, a.headers["Location"]), (302, "/web/assets/login.html?next=/zu"))

    def test_metrics_and_live_only_localhost_or_admin(self):
        lan = lan_ip()
        for path in ("/metrics", "/live", "/live/snapshot"):
            with self.subTest(path):
                self.assertEqual(http(self.port, path).status, 200)
                self.assertEqual([http(self.port, path, host=lan, token=self.token[n]).status
                                  for n in (None, "nutzer", "admin")], [401, 403, 200])


class AppAuthTest(AccessCase):

    def test_setting_of_the_app_and_route_before_app(self):
        lan = lan_ip()
        for auth, wanted in ((True, {"/normal": 401, "/oeffentlich": 401, "/frei": 200, "/zu": 401}),
                             (False, {"/normal": 200, "/oeffentlich": 200, "/frei": 200, "/zu": 401})):
            self.p.do(f"app.auth = {auth}")
            for host in ("127.0.0.1", lan):
                with self.subTest(auth=auth, host=host):
                    self.assertEqual({p: http(self.port, p, host=host).status for p in wanted}, wanted)
            self.assertEqual(self.ws_code("/ws/open_normal"), 1008 if auth else None)
            self.assertEqual(http(self.port, "/health", host=lan).status, 200)


class IdentityTest(AccessCase):

    def who(self, **kw):
        return http(self.port, "/wer", **kw).json["user"]

    def test_bearer_gives_a_cookie_that_works_alone(self):
        a = http(self.port, "/wer", token=self.token["nutzer"])
        self.assertEqual(a.json["user"], "id-nutzer")
        cookie = a.headers["Set-Cookie"].split(";")[0]
        self.assertEqual(self.who(headers={"Cookie": cookie}), "id-nutzer")
        self.assertEqual(self.who(headers={"Cookie": cookie[:-3] + "xyz"}), "")

    def test_order_api_key_bearer_cookie(self):
        self.p.do("""
            from toolboxv2.tb_web.session import SessionData
            app._server.worker._session_manager.register_api_key("schluessel-1",
                SessionData.authenticated_session("id-key", "key"))
        """)
        cookie = http(self.port, "/wer", token=self.token["vertraut"]).headers["Set-Cookie"].split(";")[0]
        key = {"X-API-Key": "schluessel-1"}
        self.assertEqual(self.who(headers={**key, "Cookie": cookie}, token=self.token["nutzer"]), "id-key")
        self.assertEqual(self.who(headers={"Cookie": cookie}, token=self.token["nutzer"]), "id-nutzer")
        self.assertEqual(self.who(headers={"Cookie": cookie}), "id-vertraut")
        self.assertEqual(self.who(headers={"X-API-Key": "falsch"}), "")

    def test_token_in_the_address_counts_no_more(self):
        t = self.token["admin"]
        self.assertEqual(http(self.port, f"/wer?session_token={t}&token={t}").json["user"], "")
        self.assertEqual(self.ws_code(f"/ws/zu?session_token={t}"), 1008)

    def test_ws_token_as_subprotocol(self):
        """Desktop-App ohne Cookie: ["tb", "tb.token.<Token>"]; der Server antwortet nur mit "tb"."""
        ws = Ws(self.port, "/ws/zu", protocols=("tb", f"tb.token.{self.token['nutzer']}"))
        self.assertEqual(ws.protocol, "tb")
        ws.send('"wer"')
        self.assertEqual(ws.recv()["user"], "id-nutzer")
        ws.close()
        self.assertEqual(self.ws_code("/ws/zu", protocols=("tb", "tb.token.falsch")), 1008)

    def test_ws_with_cookie(self):
        cookie = http(self.port, "/wer", token=self.token["nutzer"]).headers["Set-Cookie"].split(";")[0]
        self.assertIsNone(self.ws_code("/ws/zu", headers={"Cookie": cookie}))


class DeviceTrustTest(WebCase):
    """Geraetevertrauen: verknuepftes Geraet, nur von localhost, nie im Betrieb."""

    def start(self, name, profile, environment):
        home = self.make_home(name, app={"name": "T", "profile": profile, "environment": environment})
        p = self.spawn(home=home)
        p.do("""
            import json
            from toolboxv2.mods.CloudM.auth.device_account import device_owner_file
            f = device_owner_file(tb); f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps({"user_id": "id-besitzer", "username": "besitzer"}))
        """)
        return p.serve()

    def test_only_local(self):
        p = self.start("vertrauen", "local", "development")
        self.assertEqual(http(p.port, "/wer").json, {"user": "id-besitzer", "level": -1, "ip": "127.0.0.1"})
        for kw in ({"host": lan_ip()}, {"headers": {"X-Forwarded-For": "1.2.3.4"}}, {"headers": {"Host": "x.test"}}):
            with self.subTest(kw):
                self.assertEqual(http(p.port, "/wer", **kw).json["user"], "")

    def test_unlink_takes_effect_without_restart(self):
        p = self.start("trennen", "local", "development")
        self.assertEqual(http(p.port, "/wer").json["user"], "id-besitzer")
        p("device_owner_file(tb).unlink()")
        self.until(lambda: http(p.port, "/wer").json["user"] == "", 8, "Vertrauen aus")

    def test_never_in_production(self):
        p = self.start("betrieb", "local", "production")
        self.assertEqual(http(p.port, "/wer").json["user"], "")


class ForeignSiteTest(AccessCase):

    EVIL = {"Origin": "https://evil.test"}

    def test_foreign_origin_cannot_change_anything(self):
        for path, data in (("/post", {"name": "x"}), ("/api/Offen/hallo", {"name": "x"})):
            with self.subTest(path):
                self.assertEqual(http(self.port, path, data=data, headers=self.EVIL).status, 403)
                self.assertEqual(http(self.port, path, data=data, headers={"Sec-Fetch-Site": "cross-site"}).status, 403)
                self.assertEqual(http(self.port, path, data=data).status, 200)
                self.assertEqual(http(self.port, path, data=data, headers={
                    "Origin": f"http://localhost:{self.port}"}).status, 200)

    def test_foreign_origin_gets_no_websocket(self):
        """Neu: dieselbe Regel gilt fuer WS; sonst liest eine fremde Seite mit dem Cookie des Nutzers mit."""
        with self.assertRaises(Refused) as cm:
            Ws(self.port, "/ws/frei", headers=self.EVIL)
        self.assertEqual(cm.exception.args[0], 403)
        self.assertIsNone(self.ws_code("/ws/frei", headers={"Origin": f"http://localhost:{self.port}"}))

    def test_foreign_origin_may_not_read(self):
        self.assertIsNone(http(self.port, "/frei", headers=self.EVIL).headers["Access-Control-Allow-Origin"])


class ClientIpTest(WebCase):
    """N6: X-Forwarded-For zaehlt nur, wenn nginx an ist und auf diesem Rechner laeuft."""

    def test_only_from_our_own_nginx(self):
        lan, claim = lan_ip(), {"X-Forwarded-For": "203.0.113.7"}
        for enabled, local in ((False, "127.0.0.1"), (True, "203.0.113.7")):
            p = self.spawn(home=self.make_home(f"n{enabled}", nginx={"enabled": enabled})).serve()
            with self.subTest(nginx=enabled):
                self.assertEqual(http(p.port, "/wer", headers=claim).json["ip"], local)
                self.assertEqual(http(p.port, "/wer", headers=claim, host=lan).json["ip"], lan)
