"""specs.md §4, §5: die eingebauten Anmelde-Endpunkte mit echtem Konto in CloudM (nachgetragen in Phase 6)."""
import json

from ._helpers import WebCase, http


class LoginTest(WebCase):

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.p = cls.spawn().serve()
        cls.port = cls.p.port

    def validate(self, name):
        """So meldet sich die Seite an -> Kopfzeile mit dem Cookie."""
        token = self.p(f"login({name!r})")
        a = http(self.port, "/validateSession", data={"session_token": token, "Username": name}, token=token)
        self.assertEqual(a.status, 200, a)
        self.assertEqual((a.json["result"]["data"]["user_name"], a.json["result"]["data"]["level"]), (name, 1))
        return {"Cookie": a.headers["Set-Cookie"].split(";")[0]}

    def test_login_ask_profile_logout(self):
        self.assertEqual(http(self.port, "/IsValidSession").status, 401)
        cookie = self.validate("dora")
        self.assertEqual(http(self.port, "/IsValidSession", headers=cookie).status, 200)
        a = http(self.port, "/api_user_data", headers=cookie)
        self.assertEqual(a.json["result"]["data"]["username"], "dora")
        a = http(self.port, "/web/logoutS", data={}, headers=cookie)
        self.assertEqual((a.status, a.headers["Location"]), (302, "/web/assets/logout.html"))
        gone = {"Cookie": a.headers["Set-Cookie"].split(";")[0]}
        self.assertEqual(http(self.port, "/IsValidSession", headers=gone).status, 401)

    def test_wrong_or_missing_token(self):
        for data, token in (({}, None), ({"session_token": "falsch"}, "falsch")):
            with self.subTest(token):
                a = http(self.port, "/validateSession", data=data, token=token)
                self.assertEqual(a.status, 401)
                self.assertNotIn("Error:", a.text)

    def test_without_login_no_profile_and_no_logout(self):
        self.assertEqual(http(self.port, "/api_user_data").status, 401)
        self.assertEqual(http(self.port, "/web/logoutS", data={}).status, 403)

    def test_forged_cookie(self):
        """Der Inhalt eines Cookies laesst sich nicht aendern, ohne die Unterschrift zu brechen."""
        import base64
        name, value = self.validate("emil")["Cookie"].split("=", 1)
        body, _, sign = value.rpartition(".")
        data = json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))
        data["level"] = -1
        forged = base64.urlsafe_b64encode(json.dumps(data).encode()).decode().rstrip("=")
        self.assertEqual(http(self.port, "/wer", headers={"Cookie": f"{name}={forged}.{sign}"}).json["level"], 0)

    def test_other_logins_answer_without_crashing(self):
        """Ohne eingerichteten Anbieter: eine Antwort, kein interner Fehler."""
        for path in ("/auth/discord/url", "/auth/google/url", "/auth/discord/callback", "/auth/google/callback",
                     "/auth/magic/verify"):
            with self.subTest(path):
                a = http(self.port, path)
                self.assertNotRegex(a.text, r"\w+Error: ")          # so sieht eine Ausnahme aus
                self.assertLess(a.status, 501)

    def test_client_logs(self):
        logs = {"logs": [{"type": "log", "level": "INFO", "message": "a"}, {"type": "audit", "action": "X"}, 7]}
        self.assertEqual(http(self.port, "/api/client-logs", data=logs).json, {"status": "ok", "ingested": 2})
        self.assertEqual(http(self.port, "/api/client-logs").status, 405)

    def test_ip_geo_and_cors(self):
        self.assertEqual(http(self.port, "/api/ip").json, {"ip": "127.0.0.1"})
        self.assertEqual(http(self.port, "/api/geo").json["country"], "Internal")
        a = http(self.port, "/frei", method="OPTIONS", headers={"Origin": "http://tauri.localhost"})
        self.assertEqual((a.status, a.headers["Access-Control-Allow-Origin"]), (204, "http://tauri.localhost"))
