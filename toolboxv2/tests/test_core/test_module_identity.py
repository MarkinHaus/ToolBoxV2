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

LATE = """
import io, sys, threading
from toolboxv2.utils import toolbox
from toolboxv2.utils.system import state_system
state_system.open = lambda *a, **k: io.StringIO()      # tbState.yaml would land in the checkout
closing, late = [], []
unload, load = toolbox.App.a_remove_all_modules, toolbox.App.load_mod

async def a_remove_all_modules(self, *a, **k):
    closing.append(1)
    return await unload(self, *a, **k)

def load_mod(self, name, *a, **k):
    if closing:
        late.append(name)
    return load(self, name, *a, **k)

toolbox.App.a_remove_all_modules, toolbox.App.load_mod = a_remove_all_modules, load_mod
threads = []
start = threading.Thread.start
threading.Thread.start = lambda self: (threads.append(self), start(self))[1]
sys.argv = ["tb", "-l", "-v"]
import toolboxv2.__main__ as tb
try:
    tb.main_runner()
except SystemExit:
    pass
scan = [t for t in threads if getattr(t, "_target", None) is state_system.get_state_from_app or t.name.endswith("(get_state_from_app)")]
for t in scan:
    t.join(60)
print("SEEN" + __import__("json").dumps({"scans": len(scan), "closed": bool(closing), "late": late}))
"""


def _run(code, *, timeout=120):
    with tempfile.TemporaryDirectory() as home:
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=timeout,
                             encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL,
                             env={**os.environ, "TB_HOME": home, "PYTHONIOENCODING": "utf-8"})
    line = next((x for x in out.stdout.splitlines() if "SEEN" in x), None)
    if line is None:
        raise AssertionError(out.stdout[-3000:] + out.stderr[-3000:])
    return json.loads(line.split("SEEN", 1)[1])


class ModuleIdentityTest(unittest.TestCase):

    def test_file_handler_keeps_the_name_of_its_owner(self):
        class Owner(FileHandler):
            def __init__(self):
                self.name = "Owner"
                FileHandler.__init__(self, "modules.config", "some.app")

        self.assertEqual("Owner", Owner().name)

    def test_cloudm_is_loaded_once_and_comes_back_after_unloading(self):
        self.assertEqual({"name": "CloudM", "same": True, "stray": False, "again": True, "lost": [], "lost by reload": [],
                          "hooks": [True, 1], "runs": True}, _run(PROBE))

    def test_nothing_is_loaded_any_more_while_closing(self):
        """`tb -l` notes the versions of the mods in the background; the main program may be done before that."""
        self.assertEqual({"scans": 1, "closed": True, "late": []}, _run(LATE))


if __name__ == "__main__":
    unittest.main()
