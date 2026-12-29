"""What a signed-in person can reach over /api: the own account and exported functions, nothing else.

Real server process, real passkey sign-up, real store; every attack goes through HTTP.
"""
import http.cookiejar
import json
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from toolboxv2.tb_core.localUI.tests._helpers import UICase
from toolboxv2.tests.test_mini.test_cloudm.test_passkey import SoftKey

AUTH = "/api/CloudM.Auth/"


class Person:
    """A browser with its own cookies; without a name it is not signed in."""

    def __init__(self, port, name=None):
        self.base, self.id = f"http://localhost:{port}", None
        self.http = urllib.request.build_opener(urllib.request.ProxyHandler({}),
                                                urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
        if name:
            key = SoftKey()
            self.passkey("register_finish", credential=key.create(self.passkey("register_start", username=name), self.base))
            got = self.passkey("login_finish", credential=key.get(self.passkey("login_start", username=name), self.base))
            self.id, self.token = got["user_id"], got["access_token"]
            assert self.call("/validateSession", {"session_token": self.token}, self.token)[0] == 200

    def call(self, path, data=None, token=None):
        head = {"Content-Type": "application/json", **({"Authorization": "Bearer " + token} if token else {})}
        try:
            r = self.http.open(urllib.request.Request(self.base + path, json.dumps(data or {}).encode(), head), timeout=30)
        except urllib.error.HTTPError as e:
            r = e
        return r.status, r.read().decode("utf-8", "replace")

    def passkey(self, step, **data):
        return json.loads(self.call(AUTH + "passkey_" + step, data)[1])["result"]["data"]

    def me(self):
        return json.loads(self.call(AUTH + "get_user_data", {"user_id": self.id})[1])["result"]["data"]


class ForeignAccountTest(UICase):

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.eve, cls.bob, cls.nobody = Person(cls.ui.port, "eve"), Person(cls.ui.port, "bob"), Person(cls.ui.port)

    def denied(self, answer, *codes):
        self.assertIn(answer[0], codes, answer)
        self.assertNotIn("access_token", answer[1])

    def test_foreign_profile_is_neither_read_nor_changed(self):
        for person, codes in ((self.eve, (403,)), (self.nobody, (401, 403))):
            for wrap in (lambda d: d, lambda d: {"data": d}):
                with self.subTest(signed_in=bool(person.id)):
                    self.denied(person.call(AUTH + "get_user_data", wrap({"user_id": self.bob.id})), *codes)
                    self.denied(person.call(AUTH + "update_user_data", wrap({"user_id": self.bob.id, "username": "taken"})), *codes)
        self.assertEqual("bob", self.bob.me()["username"])

    def test_nobody_raises_the_own_level(self):
        for change in ({"level": -1}, {"level": 5}, {"settings": {"local_admin": True}}, {"settings": {"anonymous": True}}):
            for wrap in (lambda d: d, lambda d: {"data": d}):
                with self.subTest(change):
                    self.denied(self.eve.call(AUTH + "update_user_data", wrap({"user_id": self.eve.id, **change})), 403)
        me = self.eve.me()
        self.assertEqual(1, me["level"])
        self.assertNotIn("local_admin", me["settings"])

    def test_the_own_profile_still_works(self):
        for body in ({"user_id": self.eve.id, "settings": {"theme": "dark"}}, {"mod_data": {"Notes": {"n": 1}}}):
            self.assertEqual(200, self.eve.call(AUTH + "update_user_data", body)[0])
        me = json.loads(self.eve.call(AUTH + "get_user_data")[1])["result"]["data"]
        self.assertEqual((self.eve.id, "dark", {"n": 1}), (me["user_id"], me["settings"]["theme"], me["mod_data"]["Notes"]))

    def test_the_bearer_token_alone_is_enough(self):
        """custom_auth.js sends no cookie and no user id."""
        page = Person(self.ui.port)
        status, body = page.call(AUTH + "get_user_data", token=self.bob.token)
        self.assertEqual((200, self.bob.id), (status, json.loads(body)["result"]["data"]["user_id"]))
        self.denied(page.call(AUTH + "get_user_data", {"user_id": self.eve.id}, self.bob.token), 403)

    def test_device_code_only_for_the_own_account(self):
        self.denied(self.eve.call(AUTH + "create_device_invite", {"user_id": self.bob.id}), 403)
        self.denied(self.nobody.call(AUTH + "create_device_invite", {"user_id": self.bob.id}), 401, 403)
        code = json.loads(self.eve.call(AUTH + "create_device_invite")[1])["result"]["data"]["code"]
        got = json.loads(self.nobody.call(AUTH + "verify_device_invite", {"code": code})[1])["result"]["data"]
        self.assertEqual(self.eve.id, got["user_id"])

    def test_functions_that_are_not_exported_to_the_web(self):
        key = "AUTH_USER::" + self.bob.id
        for path, body in (("/api/DB/get", {"args_": [key]}), ("/api/DB/get?args_=" + key, {}), ("/api/DB/get", {"query": key}),
                           ("/api/DB/delete", {"args_": [key]}), (AUTH + "refresh_jwt_token", {"user_id": self.bob.id}),
                           (AUTH + "refresh_jwt_token", {"args_": [None, None, self.bob.id]}), (AUTH + "list_users", {}),
                           ("/api/Reachable/hidden", {})):
            with self.subTest(path, body=body):
                answer = self.eve.call(path, body)
                self.denied(answer, 400, 404)
                self.assertNotIn("bob", answer[1])
        self.assertEqual("bob", self.bob.me()["username"])

    def test_inner_call_arguments_are_refused_for_exported_functions_too(self):
        for name in ("args_", "kwargs_", "tb_run_with_specification", "get_results"):
            with self.subTest(name):
                self.denied(self.eve.call(AUTH + "get_user_data", {name: [None, None, self.bob.id]}), 400)

    def test_exported_functions_still_run(self):
        self.assertEqual(200, self.eve.call("/api/CloudM.Auth/get_auth_config")[0])
        self.assertEqual(200, self.eve.call("/api/Reachable/double", {"n": 4})[0])

    @classmethod
    def prepare(cls):
        cls.home.mod("Reachable", '''
            """Exports one function to the web and keeps one inside."""
            from toolboxv2 import get_app
            Name = "Reachable"
            version = "0.0.1"
            export = get_app("Reachable.Export").tb

            @export(mod_name=Name, version=version, api=True)
            def double(n: int = 1):
                return int(n) * 2

            @export(mod_name=Name, version=version)
            def hidden():
                return "secret bob"
        ''')


class AdminTest(UICase):
    """The owner of a linked device is admin and may still manage other accounts."""

    @classmethod
    def prepare(cls):
        data = cls.home.python("""
            import asyncio
            from toolboxv2 import get_app
            from toolboxv2.mods.CloudM.auth.models import UserData
            from toolboxv2.mods.CloudM.auth.user_store import _save_user
            app = get_app("localUI")
            asyncio.run(_save_user(app, UserData(user_id="usr_bob", username="bob", email="")))
            out(str(app.data_dir))
        """)
        (Path(data) / "device_owner.json").write_text(json.dumps({"user_id": "u1", "username": "eva"}), encoding="utf-8")

    def test_admin_manages_another_account(self):
        admin = Person(self.ui.port)
        status, body = admin.call(AUTH + "update_user_data", {"user_id": "usr_bob", "level": 2, "username": "robert"})
        self.assertEqual(200, status, body)
        got = json.loads(admin.call(AUTH + "get_user_data", {"user_id": "usr_bob"})[1])["result"]["data"]
        self.assertEqual(("robert", 2), (got["username"], got["level"]))


if __name__ == "__main__":
    unittest.main()
