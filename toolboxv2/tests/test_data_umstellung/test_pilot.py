"""tb_data Phase 9 Pilot (§14): CodeVerification, tray_api auf tb_data direkt.

Handprüfung je Aufrufer: über die Mod-API schreiben, neuer Prozess liest es wieder, der Wert
liegt verschlüsselt im Namensraum nach §17 P1; migrierte Altwerte findet die neue API.
"""
import textwrap

from ._base import UmstellungCase

CV = """
r = lambda fn, **kw: app.run_any(("CodeVerification", fn), get_results=True, **kw)
"""


class CodeVerificationTest(UmstellungCase):

    def cv(self, body):
        return self.app_py(CV + textwrap.dedent(body))

    def test_code_survives_restart_encrypted_and_one_time(self):
        code = self.cv("""
            tid = r("add_template", scope="T", name="one", usage_type="one_time", max_uses=1).get()
            out = r("generate", scope="T", template_id=tid).get()
        """)
        self.assertIn(code, self.stored("codeverification", "verification_codes_T"))
        self.assert_not_plain(code)
        out = self.cv(f"""
            out = [r("validate_api", scope="T", code={code!r}).get(),
                   r("validate_api", scope="T", code={code!r}).get()]
        """)
        self.assertEqual(out[0]["template_name"], "one")
        self.assertIsNone(out[1])

    def test_migrated_codes_are_kept_at_the_same_key(self):
        old = {"oldcode": {"template_id": "x", "created_at": 1.0, "uses_count": 0, "scope": "T"}}
        import json
        self.install_legacy_and_migrate({"verification_codes_T": json.dumps(old)})
        code = self.cv("""
            tid = r("add_template", scope="T", name="t", usage_type="timed", max_uses=9).get()
            out = r("generate", scope="T", template_id=tid).get()
        """)
        self.assertEqual(sorted(self.stored("codeverification", "verification_codes_T")),
                         sorted(["oldcode", code]))


class TrayMountsTest(UmstellungCase):

    def test_mounts_survive_restart_in_tray_api_namespace(self):
        self.app_py("""
            from toolboxv2.utils.workers.fast import tray_api
            tray_api._save_mounted_apps(["zeta-app", "alpha-app"])
        """)
        self.assertEqual(self.stored("tray_api", "LIVE_UI::mounted_apps"), ["alpha-app", "zeta-app"])
        self.assert_not_plain("zeta-app")
        out = self.app_py("""
            from toolboxv2.utils.workers.fast import tray_api
            out = tray_api.load_mounted_apps()
        """)
        self.assertEqual(out, ["alpha-app", "zeta-app"])

    def test_migrated_mounts_are_found(self):
        import json
        self.install_legacy_and_migrate({"LIVE_UI::mounted_apps": json.dumps(["old-app"])})
        out = self.app_py("""
            from toolboxv2.utils.workers.fast import tray_api
            out = tray_api.load_mounted_apps()
        """)
        self.assertEqual(out, ["old-app"])


SAVE_USER = """
import asyncio
from toolboxv2.mods.CloudM.auth.models import UserData
from toolboxv2.mods.CloudM.auth.user_store import _save_user
asyncio.run(_save_user(app, UserData(user_id="usr_k1", username="kim-geheim", email="kim@x.org", level=1)))
"""


class UserManagerTest(UmstellungCase):

    def test_tb_user_list_and_delete_use_cloudm_auth(self):
        self.app_py(SAVE_USER)
        self.assertEqual(self.stored("cloudm.auth", "AUTH_USER::usr_k1")
                         and "kim-geheim" in str(self.stored("cloudm.auth", "AUTH_USER::usr_k1")), True)
        p = self.tb("user", "list")
        self.assertIn("kim-geheim", p.stdout, p.stdout + p.stderr)
        p = self.tb("user", "delete", "--user-id", "usr_k1", "--force")
        self.assertIn("Deleted user usr_k1", p.stdout, p.stdout + p.stderr)
        self.assertEqual(self.keys("cloudm.auth", "AUTH_USER"), [])

    def test_migrated_user_is_listed(self):
        import json
        rec = {"user_id": "usr_old", "username": "olga-alt", "email": "o@x.org", "level": 1}
        self.install_legacy_and_migrate({"AUTH_USER::usr_old": str(rec)})   # LC str(dict)
        p = self.tb("user", "list")
        self.assertIn("olga-alt", p.stdout, p.stdout + p.stderr)


class DbShellTest(UmstellungCase):
    """`tb db` (interaktiv) zeigt und setzt Werte direkt in tb_data, Key = <namensraum>/<key>."""

    def test_shell_lists_and_sets_tb_data_values(self):
        self.app_py("app.run_any(TBEF.DB.SET, query='CONTAINER::s1', data='port-4711')")
        p = subprocess_input(self, "db", stdin="s\nlegacy.db/note::1\n{\"a\": 1}\n\na\nb\nq\n")
        self.assertIn("containermanager/CONTAINER::s1", p.stdout, p.stdout + p.stderr)
        self.assertIn("port-4711", p.stdout)
        self.assertEqual(self.stored("legacy.db", "note::1"), {"a": 1})

    def test_status_counts_keys_per_namespace(self):
        self.app_py("app.run_any(TBEF.DB.SET, query='CONTAINER::s1', data='x')")
        p = self.tb("db", "status")
        self.assertRegex(p.stdout, r"containermanager\s+1 keys", p.stdout + p.stderr)


def subprocess_input(case, *argv, stdin=""):
    import subprocess
    import sys
    import os
    return subprocess.run([sys.executable, "-m", "toolboxv2", *argv], env=dict(os.environ),
                          cwd=str(case.tmp), input=stdin, capture_output=True, text=True,
                          timeout=180)
