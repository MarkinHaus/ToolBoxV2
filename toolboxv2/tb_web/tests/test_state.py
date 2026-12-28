"""specs.md §9: was mehrere Web-Worker sehen muessen, ueberlebt den Ausfall eines Workers."""
from ._helpers import WebCase, http


class StateTest(WebCase):

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.a, cls.b = cls.spawn(2)
        cls.a.serve()
        cls.b.serve()

    MGR = "app._server.worker._session_manager"

    def test_cookie_counts_on_every_worker_without_a_configured_secret(self):
        """Kein cookie_secret im Manifest: beide nehmen dasselbe, erzeugte Geheimnis."""
        token = self.a("login('anna')")
        cookie = {"Cookie": http(self.a.port, "/wer", token=token).headers["Set-Cookie"].split(";")[0]}
        self.assertEqual(http(self.b.port, "/wer", headers=cookie).json["user"], "id-anna")

    def test_generated_secret_is_random(self):
        """Ein festes Ersatz-Geheimnis im Quelltext hiesse: jeder faelscht ein Admin-Cookie."""
        other = self.spawn(home=self.make_home("zweites")).serve()
        token = other("login('eva', -1)")
        cookie = {"Cookie": http(other.port, "/wer", token=token).headers["Set-Cookie"].split(";")[0]}
        self.assertEqual(http(other.port, "/wer", headers=cookie).json["user"], "id-eva")
        self.assertEqual(http(self.a.port, "/wer", headers=cookie).json["user"], "")

    def test_changed_session_is_seen_by_the_other_worker(self):
        token = self.a("login('berta')")
        cookie = {"Cookie": http(self.a.port, "/wer", token=token).headers["Set-Cookie"].split(";")[0]}
        self.a.do(f"""
            m = {self.MGR}
            s = m.cookie_session.get_from_cookie_header({cookie['Cookie']!r})
            m.set_session_data(s, level=2)
        """)
        a = http(self.b.port, "/wer", headers=cookie)
        self.assertEqual(a.json["level"], 2)
        fresh = {"Cookie": a.headers["Set-Cookie"].split(";")[0]}
        self.assertEqual(http(self.a.port, "/wer", headers=fresh).json["level"], 2)

    def test_api_key_everywhere_and_revoked_everywhere(self):
        self.a.do(f"""
            from toolboxv2.tb_web.session import SessionData
            {self.MGR}.register_api_key("schluessel-klartext", SessionData.authenticated_session("id-key", "key"))
        """)
        key = {"X-API-Key": "schluessel-klartext"}
        self.assertEqual(http(self.b.port, "/wer", headers=key).json["user"], "id-key")
        self.b(f"{self.MGR}.revoke_api_key('schluessel-klartext')")
        self.assertEqual(http(self.a.port, "/wer", headers=key).json["user"], "")

    def test_worker_dies_the_other_knows_session_and_runs(self):
        home = self.make_home("ausfall")
        a, b = self.spawn(2, home=home)
        a.serve()
        b.serve()
        cookie = {"Cookie": http(a.port, "/wer", token=a("login('carl')")).headers["Set-Cookie"].split(";")[0]}
        run_id = http(a.port, "/start", headers=cookie).json["id"]
        a.kill()
        self.assertEqual(http(b.port, "/wer", headers=cookie).json["user"], "id-carl")
        self.assertEqual(b(f"[app.runs.get({run_id!r}).status, app.runs.get({run_id!r}).user]"), ["wartet", "id-carl"])
