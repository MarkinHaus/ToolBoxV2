"""A mod is found under its own name after loading, also when it inherits from FileHandler."""
import json
import os
import subprocess
import sys
import tempfile
import unittest

from toolboxv2 import FileHandler

PROBE = """
import json
from toolboxv2 import get_app
app = get_app("probe")
first = app.get_mod("CloudM")
seen = {"name": first.name, "same": first is app.get_mod("CloudM"), "stray": app.id in app.functions}
before = dict(app.functions["CloudM"])
app.remove_mod("CloudM")
again = app.get_mod("CloudM")
seen["again"] = again is not None and app.functions["CloudM"]["app_instance"] is again
seen["lost"] = sorted(set(before) - set(app.functions["CloudM"]))
app.reload_mod("CloudM")
seen["lost by reload"] = sorted(set(before) - set(app.functions["CloudM"]))
seen["hooks"] = [app.functions["CloudM"]["on_start"] == before["on_start"], len(app.functions["CloudM"]["on_exit"])]
seen["runs"] = app.run_any(("CloudM", "openVersion")) == again.version
print("SEEN" + json.dumps(seen))
"""


class ModuleIdentityTest(unittest.TestCase):

    def test_file_handler_keeps_the_name_of_its_owner(self):
        class Owner(FileHandler):
            def __init__(self):
                self.name = "Owner"
                FileHandler.__init__(self, "modules.config", "some.app")

        self.assertEqual("Owner", Owner().name)

    def test_cloudm_is_loaded_once_and_comes_back_after_unloading(self):
        with tempfile.TemporaryDirectory() as home:
            out = subprocess.run([sys.executable, "-c", PROBE], capture_output=True, text=True, timeout=120,
                                 stdin=subprocess.DEVNULL, env={**os.environ, "TB_HOME": home})
        line = next((x for x in out.stdout.splitlines() if "SEEN" in x), None)
        self.assertIsNotNone(line, out.stdout + out.stderr)
        self.assertEqual({"name": "CloudM", "same": True, "stray": False, "again": True, "lost": [], "lost by reload": [],
                          "hooks": [True, 1], "runs": True}, json.loads(line.split("SEEN", 1)[1]))


if __name__ == "__main__":
    unittest.main()
