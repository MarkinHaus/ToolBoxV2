"""E6: a newly created manifest is strict, whoever creates it.

Found while writing docs/devdocs/tb_way: the first `tb` start creates the
manifest through the mini fail-safe (init_onboarding.build_manifest) before
get_manifest() would, and that path saved TBManifest() with the schema
default `open`. Real process boundary, temp TB_HOME and cwd (Regel 6).
"""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml


class OnboardingManifestStrictTest(unittest.TestCase):

    def test_first_tb_start_writes_strict_manifest(self):
        with tempfile.TemporaryDirectory() as td:
            home, cwd = Path(td) / "home", Path(td) / "cwd"
            home.mkdir()
            cwd.mkdir()
            env = dict(os.environ, TB_HOME=str(home))
            p = subprocess.run([sys.executable, "-m", "toolboxv2", "manifest", "validate"],
                               cwd=cwd, env=env, capture_output=True, text=True, timeout=180)
            self.assertEqual(0, p.returncode, p.stdout[-2000:] + p.stderr[-2000:])
            data = yaml.safe_load((home / "tb-manifest.yaml").read_text(encoding="utf-8"))
            self.assertEqual("strict", data["external_key_mode"])
            self.assertIsNone(data["app"].get("profile"))   # onboarding still runs later

    def test_every_profile_builder_is_strict(self):
        from toolboxv2.init_onboarding import _PROFILE_PRESETS, build_manifest
        from toolboxv2.tb_manifest.schema import ExternalKeyMode
        for profile in sorted(_PROFILE_PRESETS):
            with self.subTest(profile=profile):
                m = build_manifest(profile, save=False)
                self.assertEqual(ExternalKeyMode.STRICT, m.external_key_mode)


if __name__ == "__main__":
    unittest.main()
