"""F41 (owner review 2026-12-17): `Bearer`/`Basic` were only redacted in exact spelling, and
header style `Authorization: Token x` not at all. Auth schemes are case-insensitive (RFC 9110).
Prose such as "basic configuration" must stay readable.
"""
import unittest

from toolboxv2.tb_logger.anonymize import REDACTED, Anonymizer

A = Anonymizer("salt")
TOKEN = "a1B2c3D4e5F6g7H8"


class AuthCaseTest(unittest.TestCase):

    def check_gone(self, text, secret=TOKEN):
        out = A.apply(text)
        self.assertNotIn(secret, out, out)
        self.assertIn(REDACTED, out)
        self.assertEqual(out, A.secrets(text) if "@" not in text else out)   # terminal rule same
        return out

    def test_scheme_any_case(self):
        for t in (f"bearer {TOKEN}", f"BEARER {TOKEN}", f"basic {TOKEN}", f"token {TOKEN}",
                  f"Token {TOKEN}", f"Bearer {TOKEN}", f"Basic {TOKEN}"):
            with self.subTest(t=t):
                self.check_gone("call failed: " + t)

    def test_header_style(self):
        for t in (f"Authorization: Token {TOKEN}", f"authorization:bearer {TOKEN}",
                  f"Proxy-Authorization: Basic {TOKEN}", f"X-Api-Key: {TOKEN}",
                  f"x-auth-token: {TOKEN}", f"headers Authorization: {TOKEN} sent"):
            with self.subTest(t=t):
                self.check_gone(t)

    def test_header_scheme_readable_unknown_word_not_kept(self):
        self.assertEqual(A.apply(f"Authorization: Token {TOKEN}"), f"Authorization: Token {REDACTED}")
        out = A.apply("Authorization: geheimeswort xy")       # not a scheme: the value goes
        self.assertNotIn("geheimeswort", out)

    def test_prose_stays(self):
        for t in ("basic configuration loaded", "token rotation finished",
                  "Bearer of bad news", "using basic authentication for the setup"):
            with self.subTest(t=t):
                self.assertEqual(A.apply(t), t)

    def test_exact_spelling_keeps_p6_rule(self):
        self.check_gone("Bearer abcdefgh", "abcdefgh")         # letters only, >= 8: as before


if __name__ == "__main__":
    unittest.main()
