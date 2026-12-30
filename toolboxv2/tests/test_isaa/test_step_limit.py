"""Wie viele Schritte ein Auftrag im Betrieb hat. 30 waren zu wenig: der Agent brach oft unfertig ab."""
import inspect
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from toolboxv2.flows.isaa.icli import ISAA_Host
from toolboxv2.mods.isaa.base.Agent.flow_agent import FlowAgent
from toolboxv2.tb_manifest.schema import IsaaSelfAgentConfig


class StepLimitTest(unittest.TestCase):

    @unittest.skipIf(os.getenv("DEFAULT_MAX_ITERATIONS"), "der eigene Wert gilt")
    def test_vorgabe_ist_ueberall_gleich(self):
        for f in (FlowAgent.a_run, FlowAgent.a_stream, FlowAgent.resume_execution):
            with self.subTest(f.__name__):
                self.assertEqual(100, inspect.signature(f).parameters["max_iterations"].default)
        self.assertEqual(100, IsaaSelfAgentConfig().max_iteration)

    def test_gespeicherte_alte_vorgabe_haelt_die_neue_nicht_auf(self):
        for gespeichert, gilt in ({}, 100), ({"max_iteration": 30}, 100), ({"max_iteration": 45}, 45), ({"max_iteration": 250}, 250):
            with self.subTest(gespeichert), tempfile.TemporaryDirectory() as t:
                host = mock.MagicMock(max_iteration=100, state_file=Path(t) / "state.json")
                host.state_file.write_text(json.dumps(gespeichert), encoding="utf-8")
                ISAA_Host._load_state(host)
                self.assertEqual(gilt, host.max_iteration)
