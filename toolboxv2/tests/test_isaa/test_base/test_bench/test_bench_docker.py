"""Die Docker-Sandbox und die fuenf mitgelieferten Aufgaben (Specs G3, G4, G6, G9, G19). Stufe online.

Braucht Docker; der erste Lauf baut das Image (Netz, einige Minuten).
"""
import json
import os
import shutil
import subprocess
import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from bench_betrieb import BENCH, REPO, Umgebung, arbeiter  # noqa: E402


def docker(*a) -> str:
    return subprocess.run(["docker", *a], capture_output=True, text=True).stdout


def container() -> list[str]:
    return docker("ps", "-aq", "--filter", "label=isaa-bench").split()


@unittest.skipUnless(shutil.which("docker") and docker("version", "--format", "{{.Server.Version}}").strip(),
                     "Docker laeuft nicht")
class DockerTest(unittest.TestCase):

    def setUp(self):
        self.u = Umgebung().use(self)
        self.assertEqual([], container(), "Container von einem frueheren Lauf")

    def lauf(self, *schritte, **kw):
        self.u.task(**kw)
        self.u.llm.models["gut"] = arbeiter(*schritte)
        out = self.u.root / "r.json"
        r = self.u.cli("run", "--task-dir", self.u.tasks, "--model", "openai/gut", "-o", out, timeout=1500)
        self.log = r.stdout + r.stderr
        self.assertEqual(0, r.returncode, self.log[-3000:])
        self.assertEqual([], container(), "Container bleiben liegen")
        return json.loads(out.read_text(encoding="utf-8"))

    def test_isoliert_kein_netz_nur_die_arbeitskopie_und_grenzen(self):
        d = self.lauf(
            "(python -c 'import urllib.request as u; u.urlopen(\"https://pypi.org\", timeout=5)' 2>&1 | tail -1; "
            f"ls {REPO} 2>&1; cat /sys/fs/cgroup/pids.max /sys/fs/cgroup/memory.max /sys/fs/cgroup/cpu.max; "
            "ls /sys/class/net | tr '\\n' ,; echo netz; env | grep -c OPENAI; tb --version >/dev/null 2>&1; echo tb=$?; "
            "ls toolboxv2/tb_web/tbjs/dist/tbjs.css) > extra.txt; echo 56 > antwort.txt")
        res = d["results"][0]
        self.assertEqual(("docker", True, 1.0), (d["metadata"]["sandbox"], res["passed"], res["score"]), self.log)
        self.assertNotIn("nicht isoliert", self.log)
        for wort in ("URLError", "+lo,netz", "No such file", "+toolboxv2/tb_web/tbjs/dist/tbjs.css"):
            self.assertIn(wort, res["diff"])
        zeilen = res["diff"].splitlines()
        self.assertIn("+0", zeilen, "Schluessel des Nutzers in der Sandbox")
        self.assertNotIn("+max", zeilen)
        self.assertNotIn("dist/tbjs.css b/", res["diff"], "das gebaute CSS gehoert nicht zur Arbeit des Agenten")
        self.assertEqual(os.getuid(), Path(self.u.home).stat().st_uid)

    def test_zeitlimit_raeumt_den_container_weg(self):
        d = self.lauf("echo 56 > antwort.txt; sleep 600", timeout=25)
        self.assertEqual(("timeout", True), (d["results"][0]["stop"], d["results"][0]["passed"]))

    def test_abbruch_raeumt_den_container_weg(self):
        import signal
        self.u.task()
        self.u.llm.models["gut"] = arbeiter("sleep 600")
        p = subprocess.Popen([sys.executable, "-m", BENCH, "run", "--task-dir", str(self.u.tasks), "--model",
                              "openai/gut"], cwd=self.u.root, env={**os.environ, **self.u.env()})
        self.addCleanup(p.kill)
        ende = time.time() + 900
        while not self.u.llm.asked("gut") and time.time() < ende:
            time.sleep(0.2)
        self.assertTrue(container())
        p.send_signal(signal.SIGINT)
        self.assertEqual(130, p.wait(30))
        self.assertEqual([], container())

    def test_aufraeumen_trifft_nur_die_eigene_aufgabe(self):
        """G50: eine Aufgabe stuerzt ab, die Container der anderen arbeiten weiter. Der Auftrag raeumt alle weg."""
        from toolboxv2.mods.isaa.base.bench import sandbox
        job = "20260101-000000-abcd-00"
        self.addCleanup(sandbox.sweep, f"{job}7", "docker")
        namen = []
        for key in (f"{job}.1", f"{job}.10", f"{job}7.1"):
            work = sandbox.new_work_dir(key) / "project"
            work.mkdir()
            namen.append(sandbox.DockerBox(key, work, 60).name)
        lebt = lambda: [n in docker("ps", "--format", "{{.Names}}").split() for n in namen]  # noqa: E731
        self.assertEqual([True] * 3, lebt())
        sandbox.sweep(f"{job}.1", "docker")
        self.assertEqual([False, True, True], lebt())
        sandbox.sweep(job, "docker")
        self.assertEqual([False, False, True], lebt())

    def test_haengende_shell_laesst_sich_zuruecksetzen(self):
        """`reset-session` beendet auch, was im Container laeuft, nicht nur die Verbindung dorthin."""
        self.lauf(("shell", {"command": "sleep 4321", "timeout": 2, "idle_timeout": 1}),
                  ("shell", {"command": "reset-session A"}),
                  "sleep 1; grep -l '432[1]' /proc/[0-9]*/cmdline 2>/dev/null | wc -l > antwort.txt")
        self.assertIn("+0", json.loads((self.u.root / "r.json").read_text())["results"][0]["diff"])

    def test_die_fuenf_aufgaben(self):
        r = self.u.cli("validate", timeout=3000)
        self.assertEqual(0, r.returncode, r.stdout + r.stderr)


if __name__ == "__main__":
    unittest.main()
