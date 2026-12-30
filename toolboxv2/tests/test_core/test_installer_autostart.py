"""The installers and "start after login" (tb_core/tray/md/specs.md §3): preselected on a desktop, nowhere else.

installer.sh really runs, up to the call of `tb`; uv, curl and the installed `tb` are doubles (programs outside).
"""
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from toolboxv2.tests.test_core.test_installer_protocol import _WSL, BASH, INSTALLER, _subenv

UV = '''#!/usr/bin/env bash
echo "uv $*" >> "$CALLS"
if [ "$1 $2" = "tool list" ]; then echo "toolboxv2 v9.9.9"; fi
if [ "$1 $2 $3" = "tool dir --bin" ]; then echo "$UV_TOOL_BIN_DIR"; fi
if [ "$1 $2" = "tool install" ]; then
  printf '%s' "$TB" > "$UV_TOOL_BIN_DIR/tb"
  chmod +x "$UV_TOOL_BIN_DIR/tb"
fi
if [ "$1" = tool ]; then echo "folder ${UV_TOOL_DIR:-of the person}" >> "$CALLS.folders"; fi
exit 0
'''
TB = '''#!/usr/bin/env bash
echo "tb $*" >> "$CALLS"
if [ "$1 $2" = "tray status" ]; then echo '{"icon": {"running": '"${ICON:-false}"'}}'; else echo '{"ok": true}'; fi
'''


@unittest.skipUnless(BASH and not _WSL and os.name != "nt", "needs bash with native paths")
class ShellTest(unittest.TestCase):

    def install(self, *args, config="", answers=None, **env):
        """-> what the installer called: [("uv …" | "tb …")]"""
        tmp = Path(tempfile.mkdtemp(prefix="tb_autostart_"))
        self.addCleanup(shutil.rmtree, tmp, True)
        for d in ("bin", "home"):
            (tmp / d).mkdir()
        for name, text in (("curl", "#!/usr/bin/env bash\nexit 0\n"), ("uname", f"#!/usr/bin/env bash\n[ \"$1\" = -s ] && "
                           f"echo Linux || exec {shutil.which('uname')} \"$@\"\n"), ("uv", UV)):
            (tmp / "bin" / name).write_text(text)
            (tmp / "bin" / name).chmod(0o755)
        more = []
        if config:
            (tmp / "c.yaml").write_text(config)
            more = ["--config", str(tmp / "c.yaml")]
        self.tmp = tmp
        return self.run_it("--mode=uv", "--ui=none", *more, *args, answers=answers, **env)

    def run_it(self, *args, answers=None, **env):
        """The installer with the folder of this test. -> the calls of this run"""
        tmp = self.tmp
        (tmp / "calls").unlink(missing_ok=True)
        clean = {k: v for k, v in _subenv().items()
                 if k not in ("DISPLAY", "WAYLAND_DISPLAY", "SSH_CONNECTION", "SSH_TTY", "TB_HOME", "TB_WHEEL")}
        p = subprocess.run([BASH, str(INSTALLER), f"--path={tmp / 'tb'}", *args],
                           cwd=tmp, capture_output=True, text=True, timeout=60, input=answers or "",
                           env={**clean, "HOME": str(tmp / "home"), "CALLS": str(tmp / "calls"), "TB": TB,
                                "TB_UV_BIN": str(tmp / "bin" / "uv"), "PATH": f"{tmp / 'bin'}{os.pathsep}{os.environ['PATH']}", **env})
        self.assertEqual(0, p.returncode, (p.stdout + p.stderr)[-2500:])
        self.said = p.stdout + p.stderr
        return (tmp / "calls").read_text().splitlines() if (tmp / "calls").exists() else []

    def switched_on(self, *args, **kw):
        calls = self.install(*args, **kw)
        self.package = next(c for c in calls if c.startswith("uv tool install"))
        return "tb tray autostart on" in calls

    def test_preselected_on_a_desktop(self):
        self.assertTrue(self.switched_on("--yes", "--profile=local", DISPLAY=":0"))
        self.assertIn("desktop", self.package)

    def test_enter_takes_it_and_no_refuses_it(self):
        self.assertTrue(self.switched_on("--profile=local", answers="\n" * 12, DISPLAY=":0"))
        self.assertRegex(self.package, r"\btray\b")             # the desktop module is off by default; the icon needs it
        self.assertIn("Start the ToolBox and its tray icon after login?", self.said)
        self.assertFalse(self.switched_on("--profile=local", "--autostart=no", DISPLAY=":0"))

    def test_never_without_a_desktop(self):
        for name, args, env in (("no display", ["--profile=local"], {}), ("server", ["--profile=server"], {"DISPLAY": ":0"}),
                                ("ssh", ["--profile=local"], {"DISPLAY": ":0", "SSH_CONNECTION": "a 1 b 2"})):
            with self.subTest(name):
                self.assertFalse(self.switched_on("--yes", *args, **env))

    def test_the_window_of_the_app_decides_with_its_file(self):
        file = "profile: local\nassume: yes\ntb_features: cli,web\nautostart: {}\n"
        self.assertTrue(self.switched_on(config=file.format("yes"), DISPLAY=":0"))
        self.assertIn("[cli,web,tray]", self.package)
        self.assertFalse(self.switched_on(config=file.format("no"), DISPLAY=":0"))

    def test_an_exact_list_of_modules_stays(self):
        self.assertFalse(self.switched_on(config="profile: local\nassume: yes\ntb_features: cli,web\n", DISPLAY=":0"))
        self.assertIn("[cli,web]", self.package)

    def had_an_icon(self):
        self.install("--yes", "--profile=local", DISPLAY=":0")
        (self.tmp / "tb" / ".info").mkdir(exist_ok=True)
        (self.tmp / "tb" / ".info" / "tray.lock").touch()
        (self.tmp / "calls.folders").unlink()

    def test_an_update_starts_a_new_icon_only_if_one_ran(self):
        self.had_an_icon()
        self.assertEqual(["tb tray status --json", "tb tray stop", "uv tool upgrade ToolBoxV2", "tb tray start"],
                         self.run_it("--update", ICON="true"))
        self.assertEqual(["tb tray status --json", "uv tool upgrade ToolBoxV2"], self.run_it("--update"))
        self.assertEqual({f"folder {self.tmp / 'tb' / 'uv-tools'}"}, set((self.tmp / "calls.folders").read_text().splitlines()))

    def test_the_uninstaller_ends_the_icon_first(self):
        self.had_an_icon()
        self.assertEqual(["tb tray autostart off", "tb tray quit --yes", "uv tool uninstall ToolBoxV2"],
                         self.run_it("--uninstall", answers="y\ny\n"))
        self.assertEqual(f"folder {self.tmp / 'tb' / 'uv-tools'}\n", (self.tmp / "calls.folders").read_text())
        self.assertFalse((self.tmp / "tb").exists())

    def test_an_older_toolbox_is_not_asked_for_an_icon(self):
        """It has no `tb tray` and would take the words for something else."""
        self.install("--yes", "--profile=local", DISPLAY=":0")
        self.assertEqual(["uv tool upgrade ToolBoxV2"], self.run_it("--update", ICON="true"))
        self.assertEqual(["uv tool uninstall ToolBoxV2"], self.run_it("--uninstall", answers="y\ny\n"))


@unittest.skipUnless(shutil.which("pwsh") or shutil.which("powershell"), "needs PowerShell")
class PowerShellTest(unittest.TestCase):
    """installer.ps1 up to its questions; what comes after needs Windows."""

    def ask(self, before, answer="", **env):
        text = INSTALLER.with_suffix(".ps1").read_text(encoding="utf-8-sig")
        body = re.search(r"(?ms)^function Invoke-InteractiveConfig \{.*?^\}\n", text)[0]
        script = f"""Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$INSTALL_MODE='uv'; $SOURCE_FROM='git'; $INSTALL_PATH='x'; $ENVIRONMENT='production'; $FEATURES='core cli'; $AssumeYes='yes'
$MODULES_OPTIONAL=@('cli','web'); $FEATURES_IMMUTABLE='mini core'; $TbProfile='local'; $Autostart=''; $tbFeaturesCfg=''
function Log {{ param($m) }}
function Prompt-Default {{ param($a, $b) $b }}
function Confirm-User {{ param($Msg, $Default) if ($Msg -like '*after login*') {{ '{answer}' -ne 'n' }} else {{ $Default -eq 'y' }} }}
{body}
{before}
Invoke-InteractiveConfig
"RESULT $Autostart [$FEATURES]"
"""
        with tempfile.TemporaryDirectory() as d:
            file = Path(d) / "t.ps1"
            file.write_text(script, encoding="utf-8-sig")
            clean = {k: v for k, v in os.environ.items() if k != "SSH_CONNECTION"}
            p = subprocess.run([shutil.which("pwsh") or shutil.which("powershell"), "-NoProfile", "-File", str(file)],
                               capture_output=True, text=True, timeout=60, env={**clean, **env})
        self.assertIn("RESULT", p.stdout, p.stderr[-2000:])
        return p.stdout.split("RESULT ")[1].strip()

    def test_the_same_rules(self):
        self.assertEqual("yes [core cli web tray]", self.ask(""))
        self.assertEqual("yes [core cli tray]", self.ask("$AssumeYes=''"))
        self.assertEqual("no [core cli tray]", self.ask("$AssumeYes=''", answer="n"))
        self.assertEqual("no [core cli web]", self.ask("$TbProfile='server'"))
        self.assertEqual("no [core cli web]", self.ask("", SSH_CONNECTION="a 1 b 2"))
        self.assertEqual("no [cli]", self.ask("$tbFeaturesCfg='cli'; $FEATURES='cli'"))
        self.assertEqual("yes [cli tray]", self.ask("$tbFeaturesCfg='cli'; $FEATURES='cli'; $Autostart='yes'"))


if __name__ == "__main__":
    unittest.main()
