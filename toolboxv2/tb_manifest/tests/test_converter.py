"""specs.md §7 converter targets (fixes F3/F4 from OODA 1)."""
import json
import os
import unittest
from pathlib import Path

import yaml

import toolboxv2.tb_manifest as tm
from toolboxv2.tb_manifest.converter import ConfigConverter

from ._helpers import HomeCase

MANIFEST = """
    app: {instance_id: conv-test}
    workers:
      http: [{name: http_main, port: 8111}]
      websocket: [{name: ws_main, port: 8222}]
    isaa:
      enabled: true
"""


class TargetsTest(HomeCase):

    def setUp(self):
        super().setUp()
        self.write_manifest(MANIFEST)
        self.m = tm.get_manifest(reload=True)

    def test_config_yaml_in_home(self):
        files = ConfigConverter(self.m).apply_all()
        target = self.home / "config.yaml"
        self.assertIn(target, [Path(f) for f in files])
        data = yaml.safe_load(target.read_text(encoding="utf-8"))
        self.assertEqual(data["http_worker"]["port"], 8111)
        self.assertEqual(data["ws_worker"]["port"], 8222)

    def test_services_json_in_info_dir(self):
        files = ConfigConverter(self.m).apply_all()
        target = self.home / ".info" / "services.json"
        self.assertIn(target, [Path(f) for f in files])
        data = json.loads(target.read_text(encoding="utf-8"))
        self.assertEqual(data["workers"]["http"][0]["port"], 8111)

    def test_nothing_written_to_cwd(self):
        cwd = self.tmp / "cwd"
        cwd.mkdir()
        old = os.getcwd()
        os.chdir(cwd)
        self.addCleanup(os.chdir, old)
        ConfigConverter(self.m).apply_all()
        self.assertEqual(list(cwd.iterdir()), [])

    def test_no_agent_without_app_data_dir(self):
        files = ConfigConverter(self.m).apply_all()
        self.assertEqual(list(self.tmp.rglob("agent.json")), [])
        self.assertFalse([f for f in files if str(f).endswith("agent.json")])

    def test_agent_with_app_data_dir(self):
        app_data = self.tmp / "appdata"
        files = ConfigConverter(self.m).apply_all(app_data_dir=app_data)
        target = app_data / "Agents" / self.m.isaa.self_agent.name / "agent.json"
        self.assertTrue(target.is_file())
        self.assertIn(target, [Path(f) for f in files])

    def test_no_rust_config(self):
        ConfigConverter(self.m).apply_all()
        self.assertEqual(list(self.tmp.rglob("config.toml")), [])


class EnvFileTest(HomeCase):

    def test_existing_env_is_never_overwritten(self):
        self.write_manifest("database: {mode: CB}\n")
        env_path = self.home / ".env"
        original = "TB_COOKIE_SECRET=keep\nMINIO_ENDPOINT=mine:9000\n"
        env_path.write_text(original, encoding="utf-8")
        ConfigConverter(tm.get_manifest(reload=True)).apply_all()
        after = env_path.read_text(encoding="utf-8")
        self.assertTrue(after.startswith(original), after)
        keys = [l.split("=", 1)[0] for l in after.splitlines() if "=" in l and not l.startswith("#")]
        self.assertEqual(len(keys), len(set(keys)), f"duplicate keys in .env: {keys}")


if __name__ == "__main__":
    unittest.main()
