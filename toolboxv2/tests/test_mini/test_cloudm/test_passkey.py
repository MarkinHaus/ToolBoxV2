"""Passkey ceremonies against the real webauthn library and the real tb_data store.
SoftKey is an authenticator in software: real ES256 keys, real signatures."""
import base64
import hashlib
import json
import os
import secrets
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import cbor2
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.hashes import SHA256

from toolboxv2.mods.CloudM.auth import api_passkey as api
from toolboxv2.mods.CloudM.auth import db_helpers
from toolboxv2.mods.CloudM.auth.config import get_passkey_config
from toolboxv2.mods.CloudM.auth.user_store import _load_user
from toolboxv2.tests.test_data_umstellung.store_app import StoreApp

ORIGIN = "http://localhost:8467"


def b64(raw):
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def request(user_id="", host="localhost:8467"):
    session = SimpleNamespace(validated=bool(user_id), anonymous=not user_id, user_id=user_id)
    return SimpleNamespace(session=session, request=SimpleNamespace(headers=SimpleNamespace(host=host)))


class SoftKey:
    def __init__(self):
        self.id, self.key, self.count = secrets.token_bytes(32), ec.generate_private_key(ec.SECP256R1()), 0

    def _client(self, kind, options, origin):
        return json.dumps({"type": kind, "challenge": options["challenge"], "origin": origin}).encode()

    def _credential(self, client, **response):
        return {"id": b64(self.id), "rawId": b64(self.id), "type": "public-key",
                "response": {"clientDataJSON": b64(client), **{k: b64(v) for k, v in response.items()}}}

    def create(self, options, origin=ORIGIN):
        n = self.key.public_key().public_numbers()
        cose = cbor2.dumps({1: 2, 3: -7, -1: 1, -2: n.x.to_bytes(32, "big"), -3: n.y.to_bytes(32, "big")})
        auth = (hashlib.sha256(options["rp"]["id"].encode()).digest() + b"\x45" + bytes(4) + bytes(16)
                + len(self.id).to_bytes(2, "big") + self.id + cose)
        return self._credential(self._client("webauthn.create", options, origin),
                                attestationObject=cbor2.dumps({"fmt": "none", "attStmt": {}, "authData": auth}))

    def get(self, options, origin=ORIGIN):
        self.count += 1
        client = self._client("webauthn.get", options, origin)
        auth = hashlib.sha256(options["rpId"].encode()).digest() + b"\x05" + self.count.to_bytes(4, "big")
        signature = self.key.sign(auth + hashlib.sha256(client).digest(), ec.ECDSA(SHA256()))
        return self._credential(client, authenticatorData=auth, signature=signature)


@patch.dict(os.environ, {"TB_JWT_SECRET": "unit-secret-0123456789-0123456789-0123"})
class PasskeyFlowTest(unittest.IsolatedAsyncioTestCase):

    def setUp(self):
        self.app, self.key = StoreApp(), SoftKey()

    async def sign_up(self, name="marie"):
        options = (await api.passkey_register_start(app=self.app, request=request(), username=name)).get()
        return (await api.passkey_register_finish(app=self.app, credential=self.key.create(options))).get()

    async def login_options(self):
        return (await api.passkey_login_start(app=self.app, request=request())).get()

    async def test_sign_up_then_login(self):
        created = await self.sign_up()
        self.assertTrue(created["authenticated"])
        result = (await api.passkey_login_finish(
            app=self.app, credential=self.key.get(await self.login_options()))).get()
        self.assertEqual((result["user_id"], result["username"], result["level"]), (created["user_id"], "marie", 1))
        self.assertEqual((await _load_user(self.app, created["user_id"])).passkeys[0]["sign_count"], 1)

    async def test_challenge_is_stored_and_used_once(self):
        await self.sign_up()
        options = await self.login_options()
        entry = f"AUTH_CHALLENGE::{options['challenge']}"
        self.assertEqual(db_helpers.get(self.app, entry)["origin"], ORIGIN)
        answer = self.key.get(options)
        self.assertFalse((await api.passkey_login_finish(app=self.app, credential=answer)).is_error())
        self.assertIsNone(db_helpers.get(self.app, entry))
        self.assertTrue((await api.passkey_login_finish(app=self.app, credential=answer)).is_error())

    async def test_foreign_account_is_refused(self):
        victim = (await self.sign_up("victim"))["user_id"]
        for caller in ("", "usr_other"):
            r = await api.passkey_register_start(app=self.app, request=request(caller), user_id=victim, username="x")
            self.assertEqual(r.info.exec_code, 403)
        self.assertEqual(len((await _load_user(self.app, victim)).passkeys), 1)

    async def test_signed_in_user_adds_a_second_passkey(self):
        own = (await self.sign_up())["user_id"]
        options = (await api.passkey_register_start(app=self.app, request=request(own), username="ignored")).get()
        self.assertEqual(options["user"]["name"], "marie")
        self.assertEqual([c["id"] for c in options["excludeCredentials"]], [b64(self.key.id)])
        added = (await api.passkey_register_finish(app=self.app, credential=SoftKey().create(options))).get()
        self.assertEqual(added["user_id"], own)
        self.assertNotIn("access_token", added)
        self.assertEqual(len((await _load_user(self.app, own)).passkeys), 2)

    async def test_wrong_origin_key_and_garbage_are_refused(self):
        await self.sign_up()
        other = SoftKey()
        other.id = self.key.id  # known credential, foreign private key
        for answer in (self.key.get(await self.login_options(), "http://evil.example"),
                       other.get(await self.login_options()),
                       {"id": "x", "response": {"clientDataJSON": "%%%"}}, {}, "text", None):
            self.assertTrue((await api.passkey_login_finish(app=self.app, credential=answer)).is_error())

    async def test_nothing_is_created_before_the_signature(self):
        options = (await api.passkey_register_start(app=self.app, request=request(), username="ghost")).get()
        answer = self.key.create(options, "http://evil.example")
        self.assertTrue((await api.passkey_register_finish(app=self.app, credential=answer)).is_error())
        self.assertEqual(db_helpers.scan(self.app, "AUTH_USER::"), [])


class RelyingPartyTest(unittest.TestCase):

    def config(self, host=None, **env):
        with patch.dict(os.environ, env):
            for name in ("PASSKEY_RP_ID", "PASSKEY_ORIGIN", "APP_BASE_URL", "TB_ENV"):
                if name not in env:
                    os.environ.pop(name, None)
            c = get_passkey_config(host)
            return c["rp_id"], c["origin"]

    def test_local_ui_port_follows_the_request(self):
        self.assertEqual(self.config("localhost:8470"), ("localhost", "http://localhost:8470"))
        self.assertEqual(self.config("127.0.0.1:8467"), ("localhost", ORIGIN))

    def test_host_header_never_decides_elsewhere(self):
        self.assertEqual(self.config("evil.example"), ("localhost", ORIGIN))
        self.assertEqual(self.config("localhost:1", TB_ENV="production", APP_BASE_URL_PROD="https://a.example"),
                         ("a.example", "https://a.example"))
        self.assertEqual(self.config("localhost:1", PASSKEY_RP_ID="b.example", PASSKEY_ORIGIN="https://b.example"),
                         ("b.example", "https://b.example"))


if __name__ == "__main__":
    unittest.main()
