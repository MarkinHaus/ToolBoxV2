"""Engine settings routes against a real manifest in a temp TB_HOME."""
from __future__ import annotations

import asyncio
import os
import unittest
from types import SimpleNamespace
from unittest import mock

from toolboxv2 import tb_manifest
from toolboxv2.mods.isaa.base.Agent import execution_engine
from toolboxv2.mods.isaa.ui.routes import settings
from toolboxv2.tb_manifest.schema import IsaaEngineConfig
from toolboxv2.tb_manifest.tests._helpers import HomeCase

from .test_job_routes import FakeApp

PATH = "/api/settings/engine"


class SettingsCase(HomeCase):
    def setUp(self):
        super().setUp()
        for env in settings._ENV.values():
            os.environ.pop(env, None)  # HomeCase restores the environment
        self.tb_app = SimpleNamespace(manifest=None)
        for target, value in ((settings, "get_app"), (execution_engine, "get_app")):
            patcher = mock.patch.object(target, value, lambda *a, **k: self.tb_app)
            patcher.start()
            self.addCleanup(patcher.stop)
        saved = execution_engine._ENGINE_CFG
        self.addCleanup(setattr, execution_engine, "_ENGINE_CFG", saved)
        execution_engine._ENGINE_CFG = None
        self.tb_app.manifest = tb_manifest.get_manifest()  # as at start-up
        self.app = FakeApp()
        settings.register(self.app, {})

    def get(self):
        return asyncio.run(self.app.routes[("get", PATH)]())

    def put(self, body):
        return asyncio.run(self.app.routes[("put", PATH)](SimpleNamespace(json_data=body)))

    def field(self, name, response=None):
        return {f["name"]: f for f in (response or self.get())["fields"]}[name]


class GetTest(SettingsCase):
    def test_every_schema_field_with_shape(self):
        fields = self.get()["fields"]
        self.assertEqual([f["name"] for f in fields], list(IsaaEngineConfig.model_fields))
        for f in fields:
            self.assertEqual(set(f), {"name", "type", "value", "default", "choices", "env",
                                      "env_value", "takes_effect"})
            self.assertIn(f["type"], ("bool", "int", "str"))
            self.assertEqual(f["value"], f["default"])

    def test_types_choices_env_effect(self):
        self.assertEqual(self.field("notes_gate")["type"], "bool")
        self.assertEqual(self.field("max_dynamic_tools")["type"], "int")
        self.assertEqual(self.field("sub_agent_engine")["choices"], ["v3", "page"])
        self.assertEqual(self.field("adviser_mode")["choices"], ["default", "allways", "of"])
        self.assertEqual(self.field("sub_agent_engine")["env"], "ISAA_SUB_AGENT_ENGINE")
        self.assertEqual(self.field("max_dynamic_tools")["env"], "MAX_DYNAMIC_TOOLS")
        self.assertIsNone(self.field("adviser_mode")["env"])
        self.assertEqual(self.field("notes_gate")["takes_effect"], "restart")
        self.assertEqual(self.field("taskmap_preinject")["takes_effect"], "restart")
        self.assertEqual(self.field("sub_agent_engine")["takes_effect"], "now")

    def test_env_value_and_manifest_value_are_separate(self):
        os.environ["MAX_DYNAMIC_TOOLS"] = "3"
        os.environ["ISAA_NOTES_GATE"] = ""
        self.assertEqual((self.field("max_dynamic_tools")["value"],
                          self.field("max_dynamic_tools")["env_value"]), (10, "3"))
        self.assertIsNone(self.field("notes_gate")["env_value"])


class PutTest(SettingsCase):
    def engine_in_file(self):
        return (self.raw().get("isaa") or {}).get("engine") or {}

    def test_writes_and_the_engine_sees_it(self):
        self.assertEqual(execution_engine.get_engine_config().max_dynamic_tools, 10)
        response = self.put({"max_dynamic_tools": 4, "notes_gate": False, "sub_agent_engine": "page"})
        self.assertEqual(self.field("max_dynamic_tools", response)["value"], 4)
        self.assertEqual(self.engine_in_file(),
                         {"max_dynamic_tools": 4, "notes_gate": False, "sub_agent_engine": "page"})
        config = execution_engine.get_engine_config()
        self.assertEqual((config.max_dynamic_tools, config.notes_gate, config.sub_agent_engine),
                         (4, False, "page"))

    def test_env_wins_in_the_engine(self):
        os.environ["MAX_DYNAMIC_TOOLS"] = "3"
        self.put({"max_dynamic_tools": 4})
        self.assertEqual(execution_engine.get_engine_config().max_dynamic_tools, 3)

    def test_wrong_input_writes_nothing(self):
        before = self.raw_text()
        for body, error in (
            ({"nope": 1}, "unknown_field"),
            ({"notes_gate": "false"}, "invalid_value"),
            ({"notes_gate": 0}, "invalid_value"),
            ({"max_dynamic_tools": True}, "invalid_value"),
            ({"max_dynamic_tools": "5"}, "invalid_value"),
            ({"max_dynamic_tools": -1}, "invalid_value"),
            ({"sub_agent_engine": "v4"}, "invalid_value"),
            ({"adviser_mode": "always"}, "invalid_value"),
            ({"max_dynamic_tools": 5, "notes_gate": "abc"}, "invalid_value"),
            ({}, "invalid_body"),
            ([1], "invalid_body"),
        ):
            status, data = self.put(body)
            self.assertEqual((status, data["error"]), (400, error), body)
        self.assertEqual(self.raw_text(), before)

    def test_remote_manifest_is_refused(self):
        remote = SimpleNamespace(remote=SimpleNamespace(url="http://master/manifest"))
        before = self.raw_text()
        with mock.patch.object(tb_manifest, "get_manifest", lambda *a, **k: remote):
            self.assertEqual(self.put({"notes_gate": False}), (409, {"error": "remote_manifest"}))
        self.assertEqual(self.raw_text(), before)

    def test_broken_manifest(self):
        self.write_manifest("app: [")
        self.assertEqual(self.get(), (500, {"error": "manifest_invalid"}))
        self.assertEqual(self.put({"notes_gate": False}), (409, {"error": "manifest_invalid"}))


if __name__ == "__main__":
    unittest.main()
