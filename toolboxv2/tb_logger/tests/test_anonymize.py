"""specs.md §5 (+ E7, E18): anonymization rules, each with a counter-check.

Real example data, pure function (P4): Anonymizer(salt, secret_values).apply(obj).
Every rule has a positive case and a "looks similar, must stay" case.
"""
import hashlib
import hmac
import unittest
from pathlib import Path

from toolboxv2.tb_logger.anonymize import Anonymizer

SALT = "b" * 64
R = "[REDACTED]"


def pseudo(value, salt=SALT):
    return "u_" + hmac.new(salt.encode(), str(value).encode(), hashlib.sha256).hexdigest()[:16]


class _Case(unittest.TestCase):
    def setUp(self):
        self.a = Anonymizer(SALT)

    def same(self, value):
        self.assertEqual(self.a.apply(value), value)


class UserIdTest(_Case):

    def test_user_keys_become_salted_pseudonyms(self):
        rec = {"user_id": "user_42", "uid": 1001, "username": "alice", "user": "bob",
               "email": "alice@example.org", "sub": "auth0|5f1c"}
        out = self.a.apply(rec)
        self.assertEqual(out, {k: pseudo(v) for k, v in rec.items()})

    def test_nested_and_audit_user(self):
        out = self.a.apply({"audit": {"user": "user_42", "action": "LOGIN"},
                            "extra": {"items": [{"user_id": "u7"}]}})
        self.assertEqual(out["audit"], {"user": pseudo("user_42"), "action": "LOGIN"})
        self.assertEqual(out["extra"]["items"][0]["user_id"], pseudo("u7"))

    def test_email_in_text(self):
        out = self.a.apply("login failed for alice.m+tb@mail.example.co.uk from app")
        self.assertEqual(out, f"login failed for {pseudo('alice.m+tb@mail.example.co.uk')} from app")

    def test_stable_per_salt(self):
        self.assertEqual(self.a.apply({"user_id": "x"}), self.a.apply({"user_id": "x"}))
        self.assertNotEqual(Anonymizer("c" * 64).apply({"user_id": "x"}),
                            self.a.apply({"user_id": "x"}))

    def test_counter_similar_keys_and_text_stay(self):
        self.same({"user_agent": "Mozilla/5.0", "users_online": 12, "subject": "Hello",
                   "user_count": 3})
        self.same("mail me at alice@localhost or @handle, see a@b")


class IpTest(_Case):

    def test_ipv4_truncated_to_24(self):
        self.assertEqual(self.a.apply("from 192.168.1.77:8080 and 10.0.0.5"),
                         "from 192.168.1.0:8080 and 10.0.0.0")
        self.assertEqual(self.a.apply({"client": "203.0.113.200"}), {"client": "203.0.113.0"})

    def test_ipv6_truncated_to_48(self):
        self.assertEqual(self.a.apply("peer 2001:db8:abcd:12:3:4:5:6 ok"), "peer 2001:db8:abcd:: ok")
        self.assertEqual(self.a.apply("[2001:db8:abcd:12::1]:443"), "[2001:db8:abcd::]:443")

    def test_counter_not_ips_stay(self):
        self.same("version v1.2.3, 999.1.1.1, 10.0.0.256, at 12:30:45, mac aa:bb:cc:dd:ee:ff")
        self.same({"ratio": "1.5.2", "port": 8080})


class HomePathTest(_Case):

    def test_home_variants_become_tilde(self):
        home = str(Path.home())
        self.assertEqual(self.a.apply(f"open {home}/proj/a.py"), "open ~/proj/a.py")
        self.assertEqual(self.a.apply("File \"/home/alice/tb/x.py\", line 3"),
                         "File \"~/tb/x.py\", line 3")
        self.assertEqual(self.a.apply("/Users/Bob/Library/x"), "~/Library/x")
        self.assertEqual(self.a.apply(r"C:\Users\Markin\Workspace\a.py"), r"~\Workspace\a.py")
        self.assertEqual(self.a.apply("C:/Users/Markin/a.py"), "~/a.py")

    def test_counter_similar_paths_stay(self):
        self.same("/homes/alice/x /var/home-backup/y /opt/Users-list C:\\Program Files\\x")


class SecretKeyTest(_Case):

    def test_secret_keys_redacted(self):
        rec = {"password": "hunter22", "db_passwd": "x1", "pwd": "p", "client_secret": "s",
               "access_token": "t", "refresh_token": "r", "api_key": "k", "apiKey": "k2",
               "Authorization": "Basic Zm9vOmJhcg==", "cookie": "sid=1", "session": "abc",
               "private_key": "-----BEGIN", "aws_access_key_id": "AKIA",
               "credentials": {"a": 1}}
        out = self.a.apply(rec)
        self.assertEqual(out, {k: R for k in rec})

    def test_counter_similar_keys_stay(self):
        self.same({"max_tokens": 4096, "tokens_used": 12, "tokenizer": "bpe",
                   "session_count": 3, "keyboard": "de", "passed": True,
                   "secretary": "Ann", "author": "Bo"})


class SecretPatternTest(_Case):

    def test_patterns_in_text(self):
        jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjMifQ.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"
        cases = {
            "Authorization: Bearer abc.DEF-123_xyz": "Authorization: Bearer " + R,
            "auth Basic dXNlcjpwYXNzd29yZA== ok": "auth Basic " + R + " ok",
            f"jwt={jwt};": "jwt=" + R + ";",
            "token o2oi_AbCdEf0123456789abcdef0123456789 sent": "token " + R + " sent",
            "key sk-proj-aB3dE5fG7hJ9kL1mN3pQ5rS7 used": "key " + R + " used",
            "gh ghp_aB3dE5fG7hJ9kL1mN3pQ5rS7tU9vW1xY3z": "gh " + R,
            "slack xoxb-1234567890-abcdefghij": "slack " + R,
            "dsn https://bob:hunter22@db.example.org:5432/x":
                "dsn https://bob:" + R + "@db.example.org:5432/x",
            "login password=hunter22 user=x": "login password=" + R + " user=x",
            'cfg {"api_key": "k-1", "n": 1}': 'cfg {"api_key": "' + R + '", "n": 1}',
        }
        for raw, want in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(self.a.apply(raw), want)

    def test_counter_similar_text_stays(self):
        self.same("Bearer of bad news; Basic idea; sk-learn; eyJ alone; o2oi_; "
                  "https://example.org/a:b@c; user=x; passwords are hard")


class SecretValueTest(unittest.TestCase):
    """E18: literal values (>= 8 chars) from the .env are redacted wherever they appear."""

    def test_env_values_redacted_short_ones_kept(self):
        a = Anonymizer(SALT, secret_values=["Zq9!plain-db-pass", "short7"])
        self.assertEqual(a.apply({"msg": "connect with Zq9!plain-db-pass now", "n": "short7"}),
                         {"msg": f"connect with {R} now", "n": "short7"})


class StructureTest(_Case):

    def test_structure_and_types_kept(self):
        rec = {"n": 1, "f": 1.5, "b": True, "none": None, "list": [1, "x"], "nested": {"k": "v"}}
        self.assertEqual(self.a.apply(rec), rec)

    def test_input_not_mutated(self):
        rec = {"password": "x", "inner": {"user_id": "u"}}
        self.a.apply(rec)
        self.assertEqual(rec, {"password": "x", "inner": {"user_id": "u"}})


if __name__ == "__main__":
    unittest.main()
