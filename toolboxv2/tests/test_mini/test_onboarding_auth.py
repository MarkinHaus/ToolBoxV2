"""Tests for zero-friction onboarding and local admin (unittest only)."""
import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch


class TestProfileType(unittest.TestCase):
    def test_local_profile_exists(self):
        from toolboxv2.tb_manifest.schema import ProfileType
        self.assertEqual(ProfileType.LOCAL.value, "local")


class TestManifestAutoInit(unittest.TestCase):
    def test_create_default_keeps_first_run(self):
        # tb_manifest: get_manifest() creates the default file, but WITHOUT
        # app.profile, so onboarding (first run) still happens. The old
        # ManifestLoader.load_or_create_default() wrote profile "local"; no
        # product path used it (App start fell back to an in-memory TBManifest).
        import os
        from toolboxv2 import tb_manifest as tm
        from toolboxv2.utils.clis.first_run import onboarding_state
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"TB_HOME": tmp}):
            self.assertFalse(tm.manifest_file().exists())
            manifest = tm.get_manifest(reload=True)
            self.assertTrue(tm.manifest_file().exists())
            self.assertIsNone(manifest.app.profile)
            self.assertTrue(onboarding_state(app=None)["first_run"])

    def test_existing_manifest_untouched(self):
        import os
        from toolboxv2 import tb_manifest as tm
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"TB_HOME": tmp}):
            tm.get_manifest(reload=True)              # creates the default
            mtime = tm.manifest_file().stat().st_mtime_ns
            tm.get_manifest(reload=True)
            self.assertEqual(tm.manifest_file().stat().st_mtime_ns, mtime)


class TestEnsureLocalAdmin(unittest.TestCase):
    def test_creates_anonymous_root_once(self):
        from toolboxv2.mods.CloudM.auth import local_admin

        saved = {}

        async def fake_save(app, user):
            saved["user"] = user

        find_mock = AsyncMock(return_value=None)
        with patch.object(local_admin, "_find_user_by_email", find_mock), \
             patch.object(local_admin, "_save_user", side_effect=fake_save):
            user = asyncio.run(local_admin.ensure_local_admin(app=None))

        self.assertEqual(user.level, -1)
        self.assertTrue(user.settings["anonymous"])
        self.assertTrue(user.settings["local_admin"])
        self.assertEqual(user.email, local_admin.LOCAL_ADMIN_EMAIL)
        self.assertIs(saved["user"], user)

    def test_idempotent_returns_existing(self):
        from toolboxv2.mods.CloudM.auth import local_admin
        from toolboxv2.mods.CloudM.auth.models import UserData

        existing = UserData(user_id="usr_x", username="root",
                            email=local_admin.LOCAL_ADMIN_EMAIL, level=-1)
        save_mock = AsyncMock()
        with patch.object(local_admin, "_find_user_by_email",
                          AsyncMock(return_value=existing)), \
             patch.object(local_admin, "_save_user", save_mock):
            user = asyncio.run(local_admin.ensure_local_admin(app=None))
            self.assertIs(user, existing)
        save_mock.assert_not_awaited()


class TestUpdateUserDataRename(unittest.TestCase):
    def test_rename_flips_anonymous_flag(self):
        from toolboxv2.mods.CloudM.auth import api_session
        from toolboxv2.mods.CloudM.auth.models import UserData

        user = UserData(user_id="usr_x", username="root",
                        email="local-admin@toolbox.local", level=-1,
                        settings={"anonymous": True, "local_admin": True})
        save_mock = AsyncMock()
        with patch.object(api_session, "_load_user", AsyncMock(return_value=user)), \
             patch.object(api_session, "_save_user", save_mock):
            res = asyncio.run(api_session.update_user_data(
                app=None, user_id="usr_x", username="markin"))

        self.assertFalse(res.as_result().is_error()
                         if hasattr(res, "as_result") else res.is_error())
        self.assertEqual(user.username, "markin")
        self.assertFalse(user.settings["anonymous"])
        self.assertEqual(user.level, -1)  # level untouched by rename
        save_mock.assert_awaited_once()


class TestDashboardMagicLinkWiring(unittest.TestCase):
    def test_request_my_magic_link_passes_email_kwarg(self):
        import toolboxv2.mods.CloudM.UserDashboard as ud

        captured = {}

        class _FakeApi:
            def as_result(self):
                from toolboxv2 import Result
                return Result.ok({"message": "Magic link sent"})

        async def fake_request_magic_link(app, **kwargs):
            captured.update(kwargs)
            return _FakeApi()

        class _FakeUser:
            email = "a@b.de"
            username = "markin"

        async def fake_current_user(app, request):
            return _FakeUser()

        with patch.object(ud, "request_magic_link", fake_request_magic_link), \
             patch.object(ud, "get_current_user_from_request", fake_current_user):
            res = asyncio.run(ud.request_my_magic_link(app=None, request=object()))

        self.assertEqual(captured.get("email"), "a@b.de")
        self.assertNotIn("username", captured)
        self.assertFalse(res.is_error())

class TestCustomServiceCommandBuild(unittest.TestCase):
    def test_named_custom_service_builds_tb_args(self):
        import sys
        import os
        from toolboxv2.utils.clis import service_manager as sm

        captured = {}

        class FakeMgr(sm.ServiceManager):
            def __init__(self):
                pass  # skip filesystem setup
            def load_config(self):
                return {"services": {"myflow": {"custom": True, "args": ["run", "x"]}}}
            def is_service_running(self, name):
                return (False, None)
            def get_service_args(self, name):
                return ["run", "x"]
            def configure_service(self, *a, **k):
                pass

        mgr = FakeMgr()
        with patch.object(sm.subprocess, "Popen") as popen, \
             patch.object(sm.time, "sleep", lambda *_: None):
            popen.return_value.pid = 4242
            # second is_service_running (verify) — patch instance to report running
            calls = {"n": 0}
            def running(name):
                calls["n"] += 1
                return (calls["n"] > 1, 4242 if calls["n"] > 1 else None)
            mgr.is_service_running = running
            mgr.pids_dir = __import__("pathlib").Path(tempfile.mkdtemp())
            mgr.start_service("myflow", args=["run", "x"])

        cmd = popen.call_args[0][0]
        # service_manager replaces python.exe ÔåÆ pythonw.exe on Windows to suppress console windows.
        # Accept either python.exe or pythonw.exe as the executable.
        exe_base = os.path.basename(cmd[0]).lower()
        self.assertTrue(exe_base.startswith("python"), f"Expected python executable, got {cmd[0]}")
        self.assertEqual(cmd[1:3], ["-m", "toolboxv2"])
        self.assertNotIn("myflow", cmd)         # custom → no service name in cmd
        self.assertEqual(cmd[3:], ["run", "x"])  # user args appended

if __name__ == "__main__":
    unittest.main()
