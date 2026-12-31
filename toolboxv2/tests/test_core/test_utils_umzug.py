"""Umzug utils -> tb_core, Paket A (docs/devdocs/tb_way/utils_umzug/specs.md): was weg ist, was umgezogen ist,
und dass Daemon und `tb --kill` tun, was sie sagen. Echte Prozesse, keine Mocks am eigenen Code."""
import builtins
import dis
import importlib.util
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch

PKG = Path(__file__).resolve().parents[2]            # .../toolboxv2
GONE = ("toolboxv2.utils.brodcast", "toolboxv2.utils.proxy", "toolboxv2.utils.system.ci", "toolboxv2.mods.EventManager")
WORDS = re.compile(r"brodcast|\bEventManager\b|\bEVENTMANAGER\b|ProxyApp|ProxyUtil|a_get_proxy_app|prox_util|proxy_app|"
                   r"live_application|live-application|utils[./]proxy|system[./]ci\b")
POSIX = unittest.skipIf(os.name == "nt", "Signale und /proc")


def sources(*suffixes):
    skip = {"node_modules", "tests", "dist", "__pycache__", ".git"}
    for root, dirs, files in os.walk(PKG):
        dirs[:] = [d for d in dirs if d not in skip]
        yield from (Path(root, f) for f in files if f.endswith(suffixes))


def wait_for(check, seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if check():
            return True
        time.sleep(0.2)
    return bool(check())


class GoneTest(unittest.TestCase):

    def test_packages_are_gone(self):
        for name in GONE:
            with self.subTest(name):
                try:
                    found = importlib.util.find_spec(name)
                except ModuleNotFoundError:
                    found = None
                self.assertTrue(found is None or found.origin is None, name)      # __pycache__ alone is no package

    def test_nothing_names_them_any_more(self):
        left = [f"{f.relative_to(PKG)}:{i}" for f in sources(".py", ".yaml", ".toml", ".js", ".json", ".rs")
                for i, line in enumerate(f.read_text(encoding="utf-8", errors="replace").splitlines(), 1)
                if WORDS.search(line)]
        self.assertEqual([], left)

    def test_whatsapp_needs_no_event_manager(self):
        from toolboxv2.mods.WhatsAppTb.server import AppManager
        with patch("signal.signal"):
            self.assertEqual({}, AppManager(start_port=8050).instances)

    def test_security_stays_in_utils(self):
        from toolboxv2.utils.security.cryp import Code
        self.assertEqual("toolboxv2.utils.security.cryp", Code.__module__)


class ListsTest(unittest.TestCase):

    BUILT = {"dist/*", "flows/web/*", "tb_web/tbjs/dist/*"}         # there only after a build

    def test_every_file_of_a_feature_exists(self):
        import yaml
        for y in sorted(PKG.glob("features/*/feature.yaml")):
            files = yaml.safe_load(y.read_text(encoding="utf-8")).get("files") or []
            with self.subTest(y.parent.name):
                self.assertEqual([], [g for g in files if g not in self.BUILT and not any(PKG.glob(g))])

    def test_no_function_uses_an_unknown_name(self):
        """`ags.target` crashed `tb registry admin verify` only when somebody called it."""
        def names(code, ops):
            for i in dis.get_instructions(code):
                if i.opname in ops:
                    yield i.argval
            for c in code.co_consts:
                if isinstance(c, types.CodeType):
                    yield from names(c, ops)
        checked = 0
        for f in sorted((PKG / "utils").rglob("*.py")):
            text = f.read_text(encoding="utf-8")
            if re.search(r"^\s*from .+ import \*", text, re.M):
                continue
            code = compile(text, str(f), "exec", dont_inherit=True)
            known = set(dir(builtins)) | {"__file__", "__annotations__", "__conditional_annotations__", "__compiled__"}
            known |= set(names(code, {"STORE_NAME", "STORE_GLOBAL"}))
            with self.subTest(f.name):
                self.assertEqual(set(), set(names(code, {"LOAD_GLOBAL"})) - known)
            checked += 1
        self.assertGreater(checked, 50)


class CiTest(unittest.TestCase):

    def test_version_comes_from_pyproject(self):
        from toolboxv2.tb_core.ci import ci_version
        text = (PKG.parent / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn(f'version = "{ci_version.read_version()}"', text)

    def test_the_report_names_the_version(self):
        from toolboxv2.tb_core.ci import ci_build, ci_version
        with tempfile.TemporaryDirectory() as d, patch.object(ci_build, "REPORT_DIR", Path(d)):
            html = ci_build.cmd_report([], []).read_text(encoding="utf-8")
        self.assertIn(ci_version.read_version(), html)

    def test_the_paths_point_to_the_checkout(self):
        from toolboxv2.tb_core.ci import ci_build
        self.assertEqual(PKG, ci_build.TOOLBOXV2_DIR)
        self.assertIn("core", ci_build.discover_features())

    def test_features_go_to_the_registry_it_is_given(self):
        from toolboxv2.tb_core.ci import ci_build
        sent = []
        registry = types.SimpleNamespace(
            upload_feature_to_registry=lambda feature_name, version, zip_path: sent.append(feature_name) or True)
        with tempfile.TemporaryDirectory() as d, patch.object(ci_build, "PACKED_DIR", Path(d)):
            version = ci_build.discover_features()["web"]["version"]
            Path(d, f"tbv2-feature-web-{version}.zip").write_bytes(b"x")
            self.assertTrue(ci_build._upload_features_to_registry(registry, only_feature="web"))
            self.assertEqual(["web"], sent)
            self.assertFalse(ci_build._upload_features_to_registry(None, only_feature="web"), "without one: said, not sent")
        self.assertEqual(["web"], sent)

    def test_a_binary_goes_to_the_registry_it_is_given(self):
        from toolboxv2.tb_core.ci import ci_standalone
        sent = []
        registry = types.SimpleNamespace(upload_artifact_to_registry=lambda **kw: sent.append(kw) or True)
        self.assertTrue(ci_standalone.upload_standalone(Path("tb"), "1.2.3", "linux-x64", registry=registry))
        self.assertEqual(("linux", "x64", "1.2.3"), tuple(sent[0][k] for k in ("platform", "architecture", "version")))
        self.assertFalse(ci_standalone.upload_standalone(Path("tb"), "1.2.3", "linux-x64", registry=None))

    def test_the_real_registry_has_what_ci_calls(self):
        from toolboxv2 import feature_loader_registry
        self.assertTrue(callable(feature_loader_registry.upload_feature_to_registry))
        self.assertTrue(callable(feature_loader_registry.upload_artifact_to_registry))


class Tb(unittest.TestCase):
    """`tb` as its own process in its own TB_HOME."""

    def setUp(self):
        d = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(d.cleanup)
        self.home = Path(d.name)
        self.env = {**os.environ, "HOME": d.name, "TB_HOME": str(self.home / "tb"), "PYTHONPATH": str(PKG.parent)}
        for k in ("TB_R_KEY", "TB_TRAY_URL"):
            self.env.pop(k, None)
        (self.home / "tb").mkdir()
        # The daemon would open an icon here; the switch is part of the manifest.
        self.tb("manifest", "set", "tray.enabled", "false")

    def tb(self, *args, timeout=60):
        return subprocess.run([sys.executable, "-m", "toolboxv2", *args], cwd=self.home, env=self.env, text=True,
                              stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout)

    def daemon(self, *args):
        log = open(self.home / "log", "wb")
        self.addCleanup(log.close)
        p = subprocess.Popen([sys.executable, "-m", "toolboxv2", *args], cwd=self.home, env=self.env,
                             stdin=subprocess.DEVNULL, stdout=log, stderr=log)
        self.addCleanup(p.wait)
        self.addCleanup(p.kill)
        self.addCleanup(lambda: p.poll() is None and p.terminate())
        return p

    def said(self):
        return (self.home / "log").read_text(encoding="utf-8", errors="replace")


@POSIX
class DaemonTest(Tb):

    def test_it_stays_opens_no_port_and_ends_when_asked(self):
        import psutil
        for args in (("-bgr",), ("-bgr", "-m", "bg")):          # the service, and what the tray knows
            with self.subTest(args):
                p = self.daemon(*args)
                self.assertTrue(wait_for(lambda: "Starting Demon" in self.said(), 30), self.said()[-1500:])
                time.sleep(3)
                self.assertIsNone(p.poll(), self.said()[-1500:])
                ports = [c.laddr.port for c in psutil.Process(p.pid).net_connections() if c.status == "LISTEN"]
                self.assertNotIn(6587, ports)
                p.send_signal(signal.SIGTERM)
                self.assertEqual(0, p.wait(15), self.said()[-1500:])

    def test_bg_and_its_kill(self):
        self.assertEqual(0, self.tb("-bg").returncode)
        pid = int((self.home / "tb/.info/pids/bg-main.pid").read_text())
        self.addCleanup(lambda: self.alive(pid) and os.kill(pid, signal.SIGKILL))
        time.sleep(6)
        self.assertTrue(self.alive(pid))
        p = self.tb("-bg", "--kill")
        self.assertEqual(0, p.returncode, p.stderr[-1500:])
        self.assertTrue(wait_for(lambda: not self.alive(pid), 15))

    @staticmethod
    def alive(pid):
        import psutil
        try:
            return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
        except psutil.Error:
            return False


@POSIX
class KillTest(Tb):

    def pid_file(self, pid):
        f = self.home / "tb/.info/pids/local-cli-main.pid"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(str(pid))
        return f

    def test_it_ends_the_running_one_and_not_itself(self):
        other = self.daemon("-bgr")                             # any `tb` will do
        self.assertTrue(wait_for(lambda: "Starting Demon" in self.said(), 30), self.said()[-1500:])
        self.pid_file(other.pid)
        p = self.tb("--kill")
        self.assertEqual(0, p.returncode, (p.stdout + p.stderr)[-1500:])
        self.assertTrue(wait_for(lambda: other.poll() is not None, 10))

    def test_a_number_that_belongs_to_somebody_else(self):
        p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
        self.addCleanup(p.wait)
        self.addCleanup(p.kill)
        f = self.pid_file(p.pid)
        self.assertEqual(0, self.tb("--kill").returncode)
        self.assertIsNone(p.poll())
        self.assertFalse(f.exists())

    def test_the_proxy_switch_is_gone(self):
        p = self.tb("-fg")
        self.assertEqual(2, p.returncode)
        self.assertIn("-fg", p.stderr)


if __name__ == "__main__":
    unittest.main()
