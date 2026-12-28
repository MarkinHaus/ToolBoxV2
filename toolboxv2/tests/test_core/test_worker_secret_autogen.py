"""R1: TB_COOKIE_SECRET auto-generation on first start (production).

Regelwerk 2026-11-11 Version 3, Task R1: the workers must never crash in
production without a secret; the secret lives in the ONE .env at
tb_manifest.env_file() (= <TB_HOME>/.env, the install dir); empty
`TB_JWT_SECRET=` lines (installer .env) must be filled in place by the
single writer save_env_file.
"""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


def _packaged(install_dir):
    """The install dir is TB_HOME (tb_manifest.paths); no other path env exists."""
    return mock.patch.dict(os.environ, {"TB_HOME": str(install_dir)})


class SecretAutogenTest(unittest.TestCase):
    KEYS = ("TB_ENV", "TAURI_ENV", "TB_JWT_SECRET", "TB_COOKIE_SECRET",
            "TB_CONFIG")

    def setUp(self):
        self._saved = {k: os.environ.get(k) for k in self.KEYS}
        for k in self.KEYS:
            os.environ.pop(k, None)
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.install = self.tmp / "install"          # TB_HOME (.env lives HERE)
        (self.tmp / "empty.yaml").write_text("{}\n", encoding="utf-8")
        os.environ["TB_CONFIG"] = str(self.tmp / "empty.yaml")

    def tearDown(self):
        for k, v in self._saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self._tmp.cleanup()

    def test_production_config_autogenerates_stable_secret(self):
        """Two processes without a configured secret: both sign with the same one, kept in tb_data."""
        code = ("from toolboxv2.tb_web.settings import load; s = load().session; "
                "print(s.cookie_secret)")
        env = {**os.environ, "TB_ENV": "production", "TB_JWT_SECRET": "", "TB_COOKIE_SECRET": "",
               "TB_HOME": str(self.install)}
        first, second = (subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True,
                                        timeout=60) for _ in range(2))
        secret = first.stdout.split()[-1] if first.stdout.split() else first.stderr
        self.assertGreaterEqual(len(secret), 64, first.stderr)
        self.assertEqual(secret, second.stdout.split()[-1])
        self.assertEqual([], sorted(self.tmp.rglob(".env")))

    def test_tb_workers_gives_login_and_cookie_one_secret(self):
        """In production the login refuses to work without a secret: `tb workers` makes it, once, in the .env."""
        from toolboxv2.tb_web.settings import load
        from toolboxv2.utils.clis import cli_worker_manager as wm
        seen = []
        with _packaged(self.install), mock.patch.dict(os.environ, TB_ENV="production", TB_JWT_SECRET="",
                                                      TB_COOKIE_SECRET=""):
            for _ in range(2):
                os.environ.update(TB_JWT_SECRET="", TB_COOKIE_SECRET="")
                m = wm.WorkerManager(load())
                m._command = lambda kind, port: [
                    sys.executable, "-c", "import os,sys; open(sys.argv[1],'w').write(os.environ['TB_JWT_SECRET'])",
                    str(self.tmp / "seen")]
                m.start(wm.WorkerType.BG).process.wait(30)
                seen.append((self.tmp / "seen").read_text())
            self.assertIn(f"TB_JWT_SECRET={seen[0]}", (self.install / ".env").read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(seen[0]), 64)
        self.assertEqual(seen[0], seen[1])

    def test_empty_env_lines_do_not_block_persistence(self):
        from toolboxv2.init_onboarding import ensure_secret
        self.install.mkdir(parents=True, exist_ok=True)
        env_file = self.install / ".env"
        env_file.write_text('TB_ENV="production"\nTB_JWT_SECRET=\nTB_COOKIE_SECRET=\n',
                            encoding="utf-8")
        with _packaged(self.install):
            s1 = ensure_secret(persist=True)
            self.assertTrue(s1)
            content = env_file.read_text(encoding="utf-8", errors="surrogateescape")
            self.assertIn(f"TB_JWT_SECRET={s1}", content,
                          "empty line must be filled in place")
            self.assertIn(f"TB_COOKIE_SECRET={s1}", content)
            self.assertIn('TB_ENV="production"', content,
                          "unrelated lines must survive")

            # restart: env empty again, secret must come from the .env file
            os.environ.pop("TB_JWT_SECRET", None)
            os.environ.pop("TB_COOKIE_SECRET", None)
            s2 = ensure_secret(persist=True)
            self.assertEqual(s1, s2)

    def test_packaged_install_persists_outside_site_packages(self):
        import toolboxv2.init_onboarding as io_mod
        fake_sp = self.tmp / "site-packages" / "toolboxv2"
        fake_sp.mkdir(parents=True)
        user_dir = self.tmp / "userdir"
        with mock.patch.object(io_mod, "tb_root_dir", fake_sp), _packaged(user_dir):
            path = io_mod._writable_env_path()
            self.assertEqual(Path(user_dir) / ".env", Path(path),
                             "packaged installs must write to user dir")
            self.assertNotIn("site-packages", str(path))


if __name__ == "__main__":
    unittest.main()
