"""Aufgaben eines Laufs nebeneinander (Specs G48-G53)."""
import asyncio
import json
import os
import re
import subprocess
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent))
from bench_betrieb import Umgebung  # noqa: E402

from toolboxv2.mods.isaa.base.bench import runner, runs, sandbox  # noqa: E402
from toolboxv2.mods.isaa.base.bench.core import CheckSpec, Task, TaskResult  # noqa: E402

PLAN = [("load_tools", {"tools": ["shell"]}), ("shell", {"command": "echo 56 > antwort.txt"}),
        ("final_answer", {"answer": "fertig", "success": True})]


def wer(body) -> str:
    return re.search(r"AUFGABE (\w+)", json.dumps(body["messages"]))[1]


def schritt(body):
    """Der naechste Schritt nach dem Verlauf, nicht nach einem Zaehler: mehrere Aufgaben fragen dasselbe Modell."""
    return ("CALL", *PLAN[min(sum(len(m.get("tool_calls") or []) for m in body["messages"]), 2)])


class LaufTest(unittest.TestCase):
    def setUp(self):
        self.u = Umgebung().use(self)
        self.out = self.u.root / "r.json"
        for t in "abc":
            self.u.task(t, prompt=f"AUFGABE {t}: schreibe antwort.txt")

    def lauf(self, *extra, **env):
        r = self.u.cli("run", "--task-dir", self.u.tasks, "--sandbox", "local", "--model", "openai/gut", "-o", self.out, *extra, env=env)
        self.log = r.stdout + r.stderr
        self.assertEqual(0, r.returncode, self.log[-3000:])
        return json.loads(self.out.read_text(encoding="utf-8"))

    def test_alle_zugleich_und_im_bericht_in_ihrer_reihenfolge(self):
        """Die erste Antwort bekommt nur, wer mit den beiden anderen zusammen fragt. Fertig wird a zuletzt."""
        tor, drin = threading.Barrier(3), set()

        def modell(prompt, body):
            if not body.get("tools"):
                return "ok"
            t = wer(body)
            if t not in drin:
                drin.add(t)
                tor.wait(60)
            elif t == "a":
                time.sleep(1.5)
            return schritt(body)
        self.u.llm.models["gut"] = modell
        d = self.lauf()
        self.assertEqual([("a", True), ("b", True), ("c", True)], [(r["task_id"], r["passed"]) for r in d["results"]], self.log)
        self.assertGreaterEqual(d["metadata"]["parallel"], 3)
        self.assertRegex(self.log, r"Bis zu \d+ Aufgaben gleichzeitig")
        fertig = re.findall(r"\[(\d)/3\] ✓ (\w)", self.log)
        self.assertEqual((["1", "2", "3"], "a"), ([n for n, _ in fertig], fertig[-1][1]))
        self.assertAlmostEqual(sum(r["latency_ms"] for r in d["results"]) / 1000, d["cost"]["total_time_s"], 2)

    def test_abgeschaltet_eine_nach_der_anderen(self):
        self.u.llm.models["gut"] = lambda p, b: schritt(b) if b.get("tools") else "ok"
        d = self.lauf("--no-parallel")
        folge = [wer(q) for q in self.u.llm.asked("gut") if "AUFGABE" in json.dumps(q["messages"])]
        self.assertEqual(sorted(folge), folge)
        self.assertEqual((1, 3), (d["metadata"]["parallel"], d["tasks_passed"]), self.log)
        self.assertIn("nacheinander", self.log)

    def test_anbieter_erlaubt_nur_eine_anfrage(self):
        self.eine_anfrage(429)

    def test_zai_nennt_das_leeres_guthaben(self):
        self.eine_anfrage(("HTTP", 429, {"error": {"code": "1113", "message": "Insufficient balance or no resource package. Please recharge."}}))
        self.assertIn("wartet auf den Anbieter", "".join(self.schritte))

    def eine_anfrage(self, absage):
        """Der Rest wird abgelehnt und kommt nach dem Backoff dran. Nichts scheitert, die Wartezeit steht im Bericht."""
        dran, abgelehnt, self.schritte = threading.Semaphore(1), [], []

        def modell(prompt, body):
            if not dran.acquire(blocking=False):
                abgelehnt.append(1)
                return absage
            try:
                self.schritte += [f.read_text(encoding="utf-8") for f in self.u.home.rglob("step_*.json")]
                time.sleep(0.6)
                return schritt(body) if body.get("tools") else "ok"
            finally:
                dran.release()
        self.u.llm.models["gut"] = modell
        d = self.lauf(ISAA_LLM_PATIENCE_LONG="120")
        self.assertEqual([("", True)] * 3, [(r["error"], r["passed"]) for r in d["results"]], self.log)
        self.assertGreater(len(abgelehnt), 2)
        self.assertGreater(sum(r["waited_ms"] for r in d["results"]), 500)

    def test_abbruch_beendet_alle(self):
        import psutil
        self.u.llm.models["gut"] = lambda p, b: time.sleep(30) or "x"
        m = runs.RunManager(self.u.home / "runs")
        rid = m.create({"m": "openai/gut"}, ["stream"], self.u.tasks, kind="local")
        m.tick()
        ende = time.time() + 60
        while len({wer(q) for q in self.u.llm.asked("gut") if "AUFGABE" in json.dumps(q["messages"])}) < 3 and time.time() < ende:
            time.sleep(0.2)
        job = m.status(rid)["jobs"][0]
        self.assertEqual(["a", "b", "c"], [s.split(":")[0] for s in job["steps"]])
        kinder = psutil.Process(job["pid"]).children(recursive=True)
        self.assertGreaterEqual(len(kinder), 3)
        m.cancel(rid)
        self.assertEqual("abgebrochen", m.status(rid)["status"])
        self.assertEqual([], [p for p in kinder if p.is_running() and p.status() != psutil.STATUS_ZOMBIE])
        self.assertEqual([], sandbox.left_over(rid))


class PlaetzeTest(unittest.TestCase):
    def test_wie_viele_zugleich(self):
        from types import SimpleNamespace
        with patch("os.cpu_count", return_value=8), patch("psutil.virtual_memory", return_value=SimpleNamespace(available=24e9)):
            for (parallel, modelle, aufgaben, auftraege), n in {
                (None, "openrouter/x/y", 8, 1): 8, (None, "openrouter/x/y", 40, 1): 16, (None, "openrouter/x/y", 8, 3): 5,
                (False, "openrouter/x/y", 8, 1): 1, (None, "ollama/qwen3:8b", 8, 1): 1, (True, "ollama/qwen3:8b", 8, 1): 8,
                (None, "openrouter/x/y,ollama/qwen3:8b", 8, 1): 1, (None, "ollama/gpt-oss:120b-cloud", 8, 1): 8,
            }.items():
                self.assertEqual(n, runs.task_slots(parallel, modelle, aufgaben, auftraege), (parallel, modelle, aufgaben, auftraege))
        with patch("psutil.virtual_memory", return_value=SimpleNamespace(available=1e9)):
            self.assertEqual(1, runs.task_slots(True, "openrouter/x/y", 8, 1), "wenig Speicher: eine geht immer")


class RunnerTest(unittest.TestCase):
    def aufgaben(self, n):
        return [Task(id=f"t{i}", level="fast", title="", prompt="x", timeout=60, steps=5, path=Path(), checks=[CheckSpec("c", "c")]) for i in range(n)]

    def test_fehler_in_folge_beenden_den_lauf_auch_nebeneinander(self):
        for slots, gelaufen in ((1, {5}), (3, {5, 6, 7})):
            dran = []

            def one(i):
                dran.append(i)
                time.sleep(0.01)
                return TaskResult(f"t{i}", "fast", error="401")
            rep = runner.run_tasks(self.aufgaben(20), "m", one, slots=slots)
            with self.subTest(slots):
                self.assertTrue(rep.metadata["aborted"])
                self.assertIn(len(dran), gelaufen)
                self.assertEqual(sorted(dran), [int(r.task_id[1:]) for r in rep.results])

    def test_leeres_guthaben_beendet_den_lauf_sofort(self):
        dran = []

        def one(i):
            dran.append(i)
            return TaskResult(f"t{i}", "fast", error="" if i == 0 else 'Agent crashed: ProviderError: HTTP 429: {"error":{"code":"1113"}}')
        rep = runner.run_tasks(self.aufgaben(8), "m", one)
        self.assertEqual([0, 1], dran)
        self.assertTrue(rep.metadata["aborted"])
        self.assertIn("Guthaben", rep.metadata["abort_reason"])

    def test_leeres_guthaben_waehrend_andere_durchkommen_ist_keines(self):
        def one(i):
            if i == 0:
                time.sleep(0.4)
                return TaskResult("t0", "fast", waited_ms=400, error='HTTP 429: {"error":{"code":"1113"}}')
            time.sleep(0.2)
            return TaskResult(f"t{i}", "fast")
        rep = runner.run_tasks(self.aufgaben(8), "m", one, slots=2)
        self.assertEqual((8, None), (len(rep.results), rep.metadata.get("aborted")))

    def test_ein_absturz_reisst_die_anderen_nicht_mit(self):
        def one(i):
            if i == 1:
                raise OSError("Platte voll")
            return TaskResult(f"t{i}", "fast")
        rep = runner.run_tasks(self.aufgaben(4), "m", one, slots=4)
        self.assertEqual(["", "OSError: Platte voll", "", ""], [r.error for r in rep.results])

    def test_warten_auf_den_anbieter_kostet_keine_arbeitszeit(self):
        class Adapter:
            def __init__(self, wartet, arbeitet):
                self.wartet, self.arbeitet, self.zeit = wartet, arbeitet, 0.0

            def waited(self):
                return self.zeit

            async def work(self, task, box, trace):
                for _ in range(int(self.wartet * 10)):
                    await asyncio.sleep(0.1)
                    self.zeit += 0.1
                await asyncio.sleep(self.arbeitet)
                trace.response = "fertig"

        class Box:
            def close(self):
                pass
        for wartet, arbeitet, stop in ((1.5, 0.2, ""), (0, 3, "timeout"), (1, 3, "timeout")):
            trace = runner.Trace()
            t0 = time.monotonic()
            asyncio.run(runner._work(Adapter(wartet, arbeitet), None, Box(), trace, 1.0))
            with self.subTest(wartet=wartet, arbeitet=arbeitet):
                self.assertEqual(stop, trace.stop)
                self.assertAlmostEqual(wartet, trace.waited, 1)
                self.assertLess(time.monotonic() - t0, 1 + wartet + 1)


    def test_zeitlimit_nur_durch_warten_ist_ein_technischer_fehler(self):
        class Adapter:
            waited = staticmethod(lambda t0=time.monotonic(): time.monotonic() - t0)

            async def work(self, task, box, trace):
                await asyncio.sleep(30)

        class Box:
            close = staticmethod(lambda: None)
        trace, gezeigt = runner.Trace(on_tool=lambda n, text: gezeigt.append(text)), []
        with patch.object(runner, "MAX_WAITED", 1):
            self.assertIn("auf den Anbieter gewartet", asyncio.run(runner._work(Adapter(), None, Box(), trace, 1.0)))
        self.assertEqual("", trace.stop)
        self.assertIn("wartet auf den Anbieter", gezeigt[0])


class AufraeumenTest(unittest.TestCase):
    def box(self, key):
        parent = sandbox.new_work_dir(key)
        (parent / "project").mkdir()
        b = sandbox.LocalBox(key, parent / "project", 60)
        p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], env=b.env())
        self.addCleanup(p.wait)
        self.addCleanup(p.kill)
        return b, p

    def test_nur_die_eigene_aufgabe(self):
        """Stuerzt eine Aufgabe ab, arbeiten die anderen weiter. Der Auftrag raeumt alle weg, fremde nie."""
        job = f"20260101-000000-{os.getpid():04x}-00"
        k1, k10, fremd = (sandbox.task_key(job, 1), sandbox.task_key(job, 10), f"{job}7.1")
        (b1, p1), (b10, p10), (b_fremd, p_fremd) = self.box(k1), self.box(k10), self.box(fremd)
        self.addCleanup(sandbox.sweep, f"{job}7", "local")
        lebt = lambda: [p.poll() is None for p in (p1, p10, p_fremd)] + [b.dir.exists() for b in (b1, b10, b_fremd)]  # noqa: E731
        time.sleep(0.5)
        self.assertEqual([True] * 6, lebt())
        sandbox.sweep(k1, "local")
        self.assertEqual([False, True, True] * 2, lebt())
        sandbox.sweep(job, "local")
        self.assertEqual([False, False, True] * 2, lebt())


if __name__ == "__main__":
    unittest.main()
