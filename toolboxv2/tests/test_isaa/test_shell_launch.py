"""Die isaa-Shell mit eigenem Startbefehl, z. B. in einem Container (isaa bench v2, G7)."""
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

from toolboxv2.mods.isaa import module as m


@unittest.skipIf(os.name == "nt", "braucht /bin/bash")
class ShellLaunchTest(unittest.TestCase):

    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.d, True)
        self.addCleanup(m.cleanup_sessions)

    def shell(self, command, **kw):
        return json.loads(m.shell_tool_function(command=command, **kw))

    def mit(self, launch, scope="t"):
        t = m.SHELL_CONTEXT.set({"scope": scope, "launch": launch})
        self.addCleanup(m.SHELL_CONTEXT.reset, t)

    def test_startbefehl_ordner_und_umgebung_gelten(self):
        work, skripte = self.d / "work", self.d / "skripte"
        work.mkdir(), skripte.mkdir()
        self.mit({"args": ["/bin/bash", "--noprofile"], "cwd": str(work), "env": {"NUR": "das", "PATH": os.environ["PATH"]},
                  "script_dir": str(skripte), "script_path": str(skripte)})
        r = self.shell("pwd; echo $NUR-$HOME; exit_code() { return 3; }; exit_code")
        self.assertEqual((f"{work}\ndas-", 3, "finished"), (r["stdout"], r["exit_code"], r["status"]))
        self.assertEqual(1, len(list(skripte.iterdir())), "Skripte liegen im angegebenen Ordner")

    def test_stop_befehl_laeuft_beim_zuruecksetzen_mit_der_id_der_sitzung(self):
        self.mit({"args": ["/bin/bash"], "script_dir": str(self.d), "script_path": str(self.d),
                  "stop": [sys.executable, "-c", f"import sys; open({str(self.d / 'stop')!r}, 'a').write(sys.argv[1])", "{id}"]})
        self.shell("true")
        sid = m._session_store["t/A"].id
        self.shell("reset-session A")
        self.assertEqual(sid, (self.d / "stop").read_text())

    def test_ohne_angabe_wie_bisher(self):
        r = self.shell("pwd")
        self.assertEqual((os.getcwd(), 0), (r["stdout"], r["exit_code"]))


if __name__ == "__main__":
    unittest.main()
