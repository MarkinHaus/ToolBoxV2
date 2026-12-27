"""isaa darf aus dem Suchfeld keinen Dauerauftrag anlegen (specs §4a). Double: das Sprachmodell."""
import importlib.util
import json
import unittest

from toolboxv2.tb_core.localUI.tests import test_isaa as base
from toolboxv2.tb_core.localUI.tests._helpers import UICase

JOB = {"name": "immer_wieder", "trigger_type": "on_interval", "trigger_config": {"interval_seconds": 60},
       "query": "tu etwas"}


@unittest.skipUnless(importlib.util.find_spec("numpy"), "braucht toolboxv2[isaa]")
class AskLockTest(UICase):

    @classmethod
    def prepare(cls):
        base.AskTest.prepare.__func__(cls)
        cls.steps[:] = [("load_tools", {"tools": ["createJob"]}), ("createJob", JOB),
                        ("final_answer", {"answer": "fertig"})]

    def test_no_permanent_job(self):
        r = self.ui.wait(self.ui.post("ask", text="Mach das jede Minute")["run_id"], 120)
        self.assertEqual("ok", r["status"], r)
        self.assertGreaterEqual(self.n, 3, "das Modell hat createJob wirklich versucht")
        hits = [p for p in self.home.path.rglob("*") if p.is_file() and b"immer_wieder" in p.read_bytes()
                and "job" in p.name.lower()]
        self.assertEqual([], hits)
        tools = {t["function"]["name"] for q in self.llm.requests for t in (q.get("body") or q).get("tools") or []}
        self.assertIn("final_answer", tools)
        self.assertNotIn("createJob", tools, json.dumps(sorted(tools)))


if __name__ == "__main__":
    unittest.main()
