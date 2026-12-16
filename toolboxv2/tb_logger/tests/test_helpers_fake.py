"""Regel 10: the FakeO2 double is checked itself (answer shapes, TLS with the
test CA). A contract run against a real OpenObserve follows in OODA 5
(blocked here: image registry not reachable).
"""
import base64
import json
import ssl
import unittest
import urllib.error
import urllib.request

from ._helpers import CA_FILE, INGEST_TOKEN, FakeO2


class FakeO2Test(unittest.TestCase):

    def setUp(self):
        self.srv = FakeO2().start()
        self.addCleanup(self.srv.stop)
        self.ctx = ssl.create_default_context(cafile=str(CA_FILE))

    def post(self, path, body, user="u", pw=INGEST_TOKEN):
        req = urllib.request.Request(self.srv.endpoint + path, data=json.dumps(body).encode(),
                                     method="POST", headers={
            "Authorization": "Basic " + base64.b64encode(f"{user}:{pw}".encode()).decode(),
            "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, context=self.ctx, timeout=10) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def test_ingest_answer_shape(self):
        code, body = self.post("/api/default/error_logs/_json", [{"a": 1}, {"a": 2}])
        self.assertEqual(code, 200)
        self.assertEqual(body, {"code": 200, "status": [
            {"name": "error_logs", "successful": 2, "failed": 0}]})
        self.assertEqual(self.srv.records("error_logs"), [{"a": 1}, {"a": 2}])

    def test_wrong_token_401(self):
        code, _ = self.post("/api/default/error_logs/_json", [{}], pw="o2oi_wrong")
        self.assertEqual(code, 401)

    def test_token_api_shape(self):
        code, body = self.post("/api/default/ingestion-tokens", {"name": "tb-logger"},
                               user="root@example.com", pw="R00t-Pass#1")
        self.assertEqual(code, 200)
        self.assertTrue(body["data"]["token"].startswith("o2oi_"))
        self.assertEqual(len(body["data"]["token"]), 37)
        self.assertEqual(body["data"]["name"], "tb-logger")

    def test_untrusted_without_ca(self):
        with self.assertRaises(urllib.error.URLError) as cm:
            urllib.request.urlopen(self.srv.endpoint + "/healthz", timeout=10,
                                   context=ssl.create_default_context())
        self.assertIn("CERTIFICATE_VERIFY_FAILED", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
