"""Installer: one question "Use defaults?" instead of many (owner 2026-12-21).

Defaults: native (or --mode), all optional modules except exotic, environment
production (never asked; a config file's `environment:` still wins), default
path, an existing installation is updated. A `tb` from a dev venv (no
install.manifest) is not an installation. No list of Docker images.

installer.sh runs for real (--dry-run, curl stub for the two connectivity
probes, like test_installer_protocol). installer.ps1 is checked in its source
and, where pwsh exists, by a dry run with stubbed network.

Run: python -m unittest toolboxv2.tests.test_core.test_installer_defaults -v
"""
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from toolboxv2.tests.test_core.test_installer_protocol import BASH, _WSL, _subenv

ROOT = Path(__file__).resolve().parents[3]
SH = ROOT / "installer.sh"
PS1 = ROOT / "installer.ps1"
ANSI = re.compile(r"\x1b\[[0-9;]*m")
DEFAULT_MODULES = "Modules: mini core core cli web desktop isaa"


@unittest.skipUnless(BASH and shutil.which("curl") and not _WSL,
                     "bash/curl required (WSL bash cannot see Windows paths)")
class TestShDefaults(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="tb_defaults_"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        (self.tmp / "home").mkdir()
        stub = self.tmp / "bin" / "curl"
        stub.parent.mkdir()
        stub.write_text("#!/usr/bin/env bash\n"
                        'for a in "$@"; do case "$a" in https://1.1.1.1|https://github.com) exit 0;; esac; done\n'
                        f'exec {shutil.which("curl")} "$@"\n')
        stub.chmod(0o755)
        self.path = f"{stub.parent}{os.pathsep}/usr/bin{os.pathsep}/bin"

    def run_sh(self, stdin, *args, path=None, **env):
        e = _subenv(HOME=str(self.tmp / "home"), PATH=path or self.path, **env)
        e.pop("TB_HOME", None)
        e.update(env)
        p = subprocess.run([BASH, str(SH), "--dry-run", "--path", str(self.tmp / "tbhome"), *args],
                           cwd=self.tmp, env=e, input=stdin, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=120)
        out = ANSI.sub("", p.stdout + p.stderr)
        return p, out, out.count("[?]")

    def test_defaults_yes_is_the_only_question(self):
        p, out, asked = self.run_sh("\n")
        self.assertEqual(p.returncode, 0, out[-2000:])
        self.assertEqual(asked, 1, out)
        self.assertIn("Use defaults?", out)
        self.assertIn("Env:  production", out)
        self.assertIn(DEFAULT_MODULES + "\n", out)
        self.assertNotIn("exotic", out.split("Use defaults?")[1])

    def test_defaults_no_asks_modules_with_new_defaults_but_not_environment(self):
        p, out, _ = self.run_sh("n\n" + "\n" * 12)
        self.assertEqual(p.returncode, 0, out[-2000:])
        self.assertIn("Enable isaa? [currently: yes]", out)
        self.assertIn("Enable exotic? [currently: no]", out)
        self.assertNotIn("Environment", out)
        self.assertIn("Env:  production", out)
        self.assertIn(DEFAULT_MODULES + "\n", out)

    def test_yes_without_config_does_not_crash(self):
        # F52: `--yes` without a config file died on `tb_features_cfg: unbound variable`
        p, out, asked = self.run_sh("", "--yes")
        self.assertEqual(p.returncode, 0, out[-2000:])
        self.assertNotIn("unbound variable", out)
        self.assertEqual(asked, 0, out)
        self.assertIn(DEFAULT_MODULES + "\n", out)

    def test_config_environment_still_wins_and_no_defaults_question(self):
        (self.tmp / "tb-install.yaml").write_text(
            "install_mode: native\nenvironment: development\nassume: yes\nui: none\n")
        p, out, asked = self.run_sh("")
        self.assertEqual(p.returncode, 0, out[-2000:])
        self.assertEqual(asked, 0, out)
        self.assertIn("Env:  development", out)

    def test_dev_tb_on_path_is_not_an_installation(self):
        dev = self.tmp / "devvenv" / "bin"
        dev.mkdir(parents=True)
        (dev / "tb").write_text("#!/bin/sh\n")
        (dev / "tb").chmod(0o755)
        p, out, _ = self.run_sh("\n", path=f"{dev}{os.pathsep}{self.path}")
        self.assertEqual(p.returncode, 0, out[-2000:])
        self.assertIn("Existing 'tb' binary found", out)
        self.assertIn("fresh install", out)
        self.assertNotIn("updating existing installation", out)

    def test_real_installation_is_updated_with_defaults(self):
        real = self.tmp / "real"
        real.mkdir()
        (real / "install.manifest").write_text("install_mode: native\ntb_version: 0.1.30\n")
        e = _subenv(HOME=str(self.tmp / "home"), PATH=self.path, TB_HOME=str(real))
        p = subprocess.run([BASH, str(SH), "--dry-run"], cwd=self.tmp, env=e, input="\n",
                           capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=120)
        out = ANSI.sub("", p.stdout + p.stderr)
        self.assertIn(f"updating existing installation at {real}", out)
        self.assertEqual(out.count("[?]"), 1, out)

    def test_explicit_path_wins_over_existing_installation(self):
        # R9-BUG2 parity with installer.ps1: --path + defaults must not
        # silently update a different, found installation
        real = self.tmp / "real"
        real.mkdir()
        (real / "install.manifest").write_text("install_mode: native\ntb_version: 0.1.30\n")
        p, out, _ = self.run_sh("\n", TB_HOME=str(real))
        self.assertEqual(p.returncode, 0, out[-2000:])
        self.assertIn(f"fresh install at {self.tmp / 'tbhome'}", out)
        self.assertNotIn("updating existing installation", out)


class TestPs1Defaults(unittest.TestCase):
    src = PS1.read_text(encoding="utf-8-sig")

    def test_no_docker_image_list(self):
        for f in (SH, PS1):
            self.assertNotIn("docker images", f.read_text(encoding="utf-8-sig"), f.name)

    def test_environment_not_asked_default_production(self):
        self.assertNotIn("Environment (development", self.src)
        self.assertIn('$ENVIRONMENT      = "production"', self.src)
        self.assertIn('Get-YamlField $Config "environment"   "production"', self.src)

    def test_default_modules_without_exotic(self):
        m = re.search(r'^\$FEATURES_DEFAULT\s*=\s*"([^"]+)"', self.src, re.M)
        self.assertIsNotNone(m)
        self.assertEqual(m.group(1).split(), ["core", "cli", "web", "desktop", "isaa"])

    def test_defaults_question_comes_before_discovery(self):
        main = self.src[self.src.index('switch ($ACTION) {\n    "install"'):]
        self.assertLess(main.index("Ask-UseDefaults"), main.index("Phase-Discovery"))


PWSH = shutil.which("pwsh")


@unittest.skipUnless(PWSH, "pwsh required")
class TestPs1DryRun(unittest.TestCase):
    def run_ps(self, stdin):
        tmp = Path(tempfile.mkdtemp(prefix="tb_defaults_ps_"))
        self.addCleanup(shutil.rmtree, tmp, True)
        runner = tmp / "run.ps1"
        runner.write_text(
            "function Invoke-WebRequest { }\n"
            'function Invoke-RestMethod { throw "offline" }\n'
            f'$env:LOCALAPPDATA = "{tmp / "lad"}"; $env:APPDATA = "{tmp / "ad"}"\n'
            "$env:TB_HOME = $null\n"
            f'& "{PS1}" -DryRun -Mode native\n', encoding="utf-8")
        p = subprocess.run([PWSH, "-NoProfile", "-File", str(runner)], cwd=tmp, input=stdin,
                           capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=180,
                           env=_subenv(PATH=os.pathsep.join(
                               [str(Path(PWSH).parent), "/usr/bin", "/bin"])))
        out = ANSI.sub("", p.stdout + p.stderr)
        # Linux only: "\" in Windows paths makes the write test ask for a path
        asked = [l for l in out.splitlines()
                 if "[?]" in l and "Path not writable" not in l]
        return out, asked

    def test_defaults_yes_is_the_only_question(self):
        out, asked = self.run_ps("\n" * 3)
        self.assertEqual(len(asked), 1, out)
        self.assertIn("Use defaults?", asked[0])
        self.assertIn("Env:  production", out)
        self.assertIn(DEFAULT_MODULES, out)


if __name__ == "__main__":
    unittest.main()
