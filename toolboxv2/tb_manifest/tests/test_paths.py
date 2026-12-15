"""specs.md §2 (TB_HOME resolution, layout) and §4 path API.

The four resolution stages depend on WHERE paths.py lives. Stages 2-4 copy
the real paths.py into real directory trees (checkout, installer, plain venv)
and run it there in a fresh `python -I` - exactly what happens in an install.
That also proves paths.py is stdlib-only without relative imports (§3).
"""
import json
import os
import shutil
import sys
import unittest
from pathlib import Path

import toolboxv2.tb_manifest as tm

from ._helpers import HomeCase, PKG_DIR, REMOVED_ENVS, run_python

PATHS_PY = PKG_DIR / "paths.py"

_PROBE = r"""
import importlib.util, json, sys
spec = importlib.util.spec_from_file_location("tbm_paths_probe", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
print(json.dumps({
    "home": str(mod.home()),
    "packaged": mod.is_packaged_install(),
    "heavy": sorted(m for m in ("pydantic", "yaml") if m in sys.modules),
    "tb": sorted(m for m in sys.modules if m.startswith("toolboxv2")),
}))
"""


class PathApiTest(HomeCase):
    """In-process: TB_HOME set, the real package."""

    def test_tb_home_env_wins(self):
        self.assertEqual(tm.home(), self.home)

    def test_tb_home_is_read_per_call(self):
        other = self.tmp / "other"
        other.mkdir()
        os.environ["TB_HOME"] = str(other)
        self.assertEqual(tm.home(), other)

    def test_layout_under_home(self):
        h = self.home
        self.assertEqual(tm.manifest_file(), h / "tb-manifest.yaml")
        self.assertEqual(tm.cache_file(), h / "manifest.cache.yaml")
        self.assertEqual(tm.env_file(), h / ".env")
        self.assertEqual(tm.data_root(), h / ".data")
        self.assertEqual(tm.config_dir(), h / ".config")
        self.assertEqual(tm.info_dir(), h / ".info")
        self.assertEqual(tm.pids_dir(), h / ".info" / "pids")

    def test_resolve_relative_is_under_home_not_cwd(self):
        cwd = self.tmp / "cwd"
        cwd.mkdir()
        old = os.getcwd()
        os.chdir(cwd)
        self.addCleanup(os.chdir, old)
        self.assertEqual(tm.resolve("./dist"), self.home / "dist")
        self.assertEqual(tm.resolve("mods/x"), self.home / "mods" / "x")
        self.assertEqual(tm.resolve(Path("logs")), self.home / "logs")

    def test_resolve_absolute_stays(self):
        absolute = (self.tmp / "elsewhere").resolve()
        self.assertEqual(tm.resolve(str(absolute)), absolute)
        self.assertEqual(tm.resolve(absolute), absolute)

    def test_removed_envs_have_no_effect(self):
        decoy = self.tmp / "decoy"
        decoy.mkdir()
        for name in REMOVED_ENVS:
            os.environ[name] = str(decoy)
        self.assertEqual(tm.home(), self.home)
        self.assertEqual(tm.env_file(), self.home / ".env")
        self.assertEqual(tm.data_root(), self.home / ".data")
        self.assertEqual(tm.info_dir(), self.home / ".info")
        tm.get_manifest(reload=True)
        self.assertTrue((self.home / "tb-manifest.yaml").is_file())
        self.assertEqual(list(decoy.iterdir()), [], "decoy dir must stay untouched")

    def test_empty_tb_home_is_ignored(self):
        os.environ.pop("TB_HOME")
        fallback = tm.home()
        os.environ["TB_HOME"] = "   "
        self.assertEqual(tm.home(), fallback)


class ResolutionStagesTest(HomeCase):
    """Stages 2-4 of §2: real trees, real paths.py, fresh interpreter."""

    def setUp(self):
        super().setUp()
        self.user_home = self.tmp / "userhome"
        self.local_appdata = self.tmp / "localappdata"
        self.user_home.mkdir()
        self.local_appdata.mkdir()

    def _place(self, *parts) -> Path:
        target = self.tmp.joinpath(*parts, "toolboxv2", "tb_manifest", "paths.py")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(PATHS_PY, target)
        return target

    def _probe(self, paths_file: Path, tb_home: str = None, **extra_env) -> dict:
        env = {k: v for k, v in os.environ.items()
               if k not in REMOVED_ENVS and k != "TB_HOME"}
        env.update(HOME=str(self.user_home), USERPROFILE=str(self.user_home),
                   LOCALAPPDATA=str(self.local_appdata))
        if tb_home is not None:
            env["TB_HOME"] = tb_home
        env.update(extra_env)
        proc = run_python(_PROBE, args=[str(paths_file)], env=env,
                          cwd=str(self.tmp), isolated=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return json.loads(proc.stdout.strip().splitlines()[-1])

    def _appdata_default(self) -> Path:
        if sys.platform == "win32":
            return self.local_appdata / "toolboxv2"
        if sys.platform == "darwin":
            return self.user_home / "Library" / "Application Support" / "toolboxv2"
        return self.user_home / ".local" / "share" / "toolboxv2"

    def test_stage1_tb_home_beats_installation(self):
        root = self.tmp / "inst"
        p = self._place("inst", "uv-tools", "toolboxv2", "Lib", "site-packages")
        (root / "install.manifest").write_text("install_mode: uv\n")
        forced = self.tmp / "forced"
        out = self._probe(p, tb_home=str(forced))
        self.assertEqual(Path(out["home"]).resolve(), forced.resolve())

    def test_stage2_checkout_is_package_dir(self):
        p = self._place("repo")
        out = self._probe(p)
        self.assertFalse(out["packaged"])
        self.assertEqual(Path(out["home"]).resolve(), (self.tmp / "repo" / "toolboxv2").resolve())

    def test_stage3_installer_root_uv_tools(self):
        root = self.tmp / "inst"
        p = self._place("inst", "uv-tools", "toolboxv2", "Lib", "site-packages")
        (root / "install.manifest").write_text("install_mode: uv\n")
        out = self._probe(p)
        self.assertTrue(out["packaged"])
        self.assertEqual(Path(out["home"]).resolve(), root.resolve())

    def test_stage3_installer_root_venv(self):
        root = self.tmp / "inst2"
        p = self._place("inst2", ".venv", "lib", "python3", "site-packages")
        (root / "install.manifest").write_text("install_mode: venv\n")
        out = self._probe(p)
        self.assertTrue(out["packaged"])
        self.assertEqual(Path(out["home"]).resolve(), root.resolve())

    def test_stage4_appdata_without_install_marker(self):
        p = self._place("plain", "uv-tools", "x", "lib", "site-packages")
        out = self._probe(p)
        self.assertTrue(out["packaged"])
        self.assertEqual(Path(out["home"]).resolve(), self._appdata_default().resolve())

    def test_stage4_appdata_dist_packages(self):
        p = self._place("sys", "usr", "lib", "python3", "dist-packages")
        out = self._probe(p)
        self.assertTrue(out["packaged"])
        self.assertEqual(Path(out["home"]).resolve(), self._appdata_default().resolve())

    def test_removed_envs_ignored_in_installation(self):
        p = self._place("plain", "venv", "lib", "site-packages")
        decoy = str(self.tmp / "decoy")
        out = self._probe(p, **{name: decoy for name in REMOVED_ENVS})
        self.assertEqual(Path(out["home"]).resolve(), self._appdata_default().resolve())

    def test_paths_py_is_stdlib_only(self):
        p = self._place("repo")
        out = self._probe(p)
        self.assertEqual(out["heavy"], [], "paths.py must not import pydantic/yaml")
        self.assertEqual(out["tb"], [], "paths.py must not import toolboxv2 modules")


if __name__ == "__main__":
    unittest.main()
