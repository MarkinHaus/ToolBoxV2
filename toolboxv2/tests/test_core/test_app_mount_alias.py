"""R9 B4: Auto-Mount und start_app muessen dieselbe Source-Sprache sprechen.

isaa kann beim Start des Owners (8467) schon gemountet sein, unter der Source
"app:isaa". start_app muss sie dort finden und {"already": true} melden, statt
ein zweites Mal zu mounten (frueher: Routen-Konflikte).

Run: python -m unittest toolboxv2.tests.test_core.test_app_mount_alias -v
"""
import unittest


class TestAutoMountSourceAlias(unittest.TestCase):
    def test_start_app_already_true_when_auto_mounted(self):
        from toolboxv2.tb_core.localUI import tray_api
        from toolboxv2.utils.system import user_apps

        class Owner:
            _mounted_sources = {"app:isaa": {"prefix": "/isaa"}}

        entry = {"mount": {"module": "fake.pkg.appmod", "prefix": "isaa"}}
        orig_get = user_apps.get_user_app
        tray_api.set_owner_app(Owner())
        user_apps.get_user_app = lambda name: entry
        try:
            res = tray_api._cmd_start_app("isaa", _persist=False)
        finally:
            user_apps.get_user_app = orig_get
            tray_api.set_owner_app(None)
        self.assertEqual(res.get("merged"), True)
        self.assertEqual(res.get("already"), True, str(res))


if __name__ == "__main__":
    unittest.main()
