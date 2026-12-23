"""Laeufe ueber den Befehl aus dem Readme: Row, Multirun, externe Programme, Agenten (Specs S1-S6, §6)."""
import json
import os
import signal
import stat
import subprocess
import sys
import textwrap
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from bench_betrieb import BENCH, Umgebung, ist_judge, judge_kann  # noqa: E402

PARIS = [{"type": "contains", "value": "Paris"}, {"type": "judge", "question": "Richtig?"}]


def lies(p) -> dict:
    return json.loads(Path(p).read_text(encoding="utf-8"))


class _Lauf(unittest.TestCase):

    def setUp(self):
        self.u = Umgebung().use(self)
        self.u.llm.models.update(speed=judge_kann, gut=lambda p, b: "Paris", tot=lambda p, b: 401)
        self.out = self.u.root / "r.json"

    def run_cli(self, model, *extra, env=None):
        r = self.u.cli("run", "--task-dir", self.u.tasks, "--model", model, "--model-id", "m", "-o", self.out,
                       *extra, env=env)
        self.log = r.stdout + r.stderr
        return r


class RowTest(_Lauf):

    def test_row_laeuft_ohne_litellm_mit_judge_tokens_und_kosten(self):
        """Handpruefung: Readme-Befehl ausfuehren. Vorher: No module named litellm / kein __main__."""
        self.u.task("a", "Hauptstadt?", PARIS)
        r = self.run_cli("openai/gut")
        self.assertEqual(0, r.returncode, self.log)
        d = lies(self.out)
        self.assertEqual(100.0, d["total"])
        self.assertFalse(d["provisional"])
        self.assertTrue(d["judge"]["ok"])
        self.assertEqual((11, 7, 0.25), (d["cost"]["tokens_in"], d["cost"]["tokens_out"], d["cost"]["total_cost"]))
        self.assertEqual("Hauptstadt?", self.u.llm.asked("gut")[0]["messages"][-1]["content"])

    @unittest.skipIf(os.name == "nt", "ein einzelnes Strg+C laesst sich unter Windows nicht gezielt senden")
    def test_ein_strg_c_bricht_den_lauf_ab(self):
        self.u.task("a", "p", PARIS)
        self.u.llm.models["gut"] = lambda p, b: time.sleep(30) or "Paris"
        p = subprocess.Popen([sys.executable, "-m", BENCH, "run", "--task-dir", str(self.u.tasks), "--model",
                              "openai/gut"], cwd=self.u.root, env={**os.environ, **self.u.env()},
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.addCleanup(p.kill)
        ende = time.time() + 40
        while not self.u.llm.asked("gut") and time.time() < ende:
            time.sleep(0.1)
        p.send_signal(signal.SIGINT)
        self.assertEqual(130, p.wait(8))
        self.assertEqual(1, len(list(self.u.home.rglob("runs/*/cancelled"))))

    def test_befehl_judge_holt_offene_checks_nach(self):
        self.u.task("a", "Hauptstadt?", PARIS)
        for m in ("speed", "fast", "complex"):
            self.u.llm.models[m] = lambda p, b: (429, "Please retry in 3600s")
        self.run_cli("openai/gut")
        self.assertTrue(lies(self.out)["provisional"])
        r = self.u.cli("judge", self.out)
        self.assertEqual(1, r.returncode, r.stdout + r.stderr)
        self.assertIn("429", r.stdout)
        self.u.llm.models["complex"] = judge_kann
        r = self.u.cli("judge", self.out)
        self.assertEqual(0, r.returncode, r.stdout + r.stderr)
        d = lies(self.out)
        self.assertEqual((100.0, False, True), (d["total"], d["provisional"], d["judge"]["ok"]))

    def test_totes_modell_null_punkte_und_kein_modellwechsel(self):
        self.u.task("a", "p", [{"type": "not_contains", "value": "Banane"}])
        self.run_cli("openai/tot")
        d = lies(self.out)
        self.assertEqual(0.0, d["total"])
        self.assertIn("401", d["results"][0]["error"])
        self.assertEqual({"tot"}, {q["model"] for q in self.u.llm.requests})

    def test_unbekannter_anbieter_klare_meldung(self):
        self.u.task("a", "p", PARIS)
        r = self.run_cli("gibtsnicht/modell")
        self.assertNotEqual(0, r.returncode)
        self.assertIn("gibtsnicht/modell", self.log)
        self.assertNotIn("Traceback", self.log)

    def test_tool_aufgaben_laufen_nicht_auf_row(self):
        self.u.task("a", "p", PARIS)
        self.u.task("b", "p", [{"type": "tool_called", "name": "x"}])
        self.run_cli("openai/gut")
        self.assertEqual(["a"], [r["probe_id"] for r in lies(self.out)["results"]])

    def test_bild_kommt_beim_modell_an(self):
        bild = self.u.root / "b.png"
        bild.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 32)
        self.u.task("a", "Was?", [{"type": "contains", "value": "Paris"}], modality=["text", "image"],
                    attachments=[{"type": "image", "path": str(bild)}])
        self.run_cli("openai/gut", "--modalities", "text,image")
        teile = self.u.llm.asked("gut")[0]["messages"][-1]["content"]
        self.assertTrue(any(t.get("type") == "image_url" for t in teile), teile)

    def test_multirun_schreibt_berichte_und_dashboard(self):
        self.u.task("a", "p", PARIS)
        r = self.u.cli("multirun", "eins=openai/gut", "zwei=openai/tot", "--task-dir", self.u.tasks,
                       "--output-dir", self.u.root / "out", "-d", self.u.root / "d.html")
        self.assertEqual(0, r.returncode, r.stdout + r.stderr)
        self.assertEqual(100.0, lies(self.u.root / "out" / "eins.json")["total"])
        self.assertEqual(0.0, lies(self.u.root / "out" / "zwei.json")["total"])
        self.assertIn("eins", (self.u.root / "d.html").read_text(encoding="utf-8"))


@unittest.skipIf(os.name == "nt", "Schein-Programme sind Shell-Skripte; Windows: nicht geprueft (OODA4_bericht)")
class HarnessTest(_Lauf):
    """`pi`/`hermes` als Schein-Programm im PATH (Regel 2: Betriebssystem-Programme)."""

    def programm(self, name, body):
        d = self.u.root / "bin"
        d.mkdir(exist_ok=True)
        p = d / name
        p.write_text(f"#!{sys.executable}\nimport sys, os, json, time, subprocess\n" + textwrap.dedent(body))
        p.chmod(p.stat().st_mode | stat.S_IXUSR)
        self.env = {"PATH": f"{d}{os.pathsep}{os.environ['PATH']}"}

    def test_pi_text_tools_tokens_und_leerer_arbeitsordner(self):
        self.u.task("a", "Hauptstadt? $(touch BOESE)", PARIS + [{"type": "tool_called", "name": "bash"}])
        self.programm("pi", """
            assert "Hauptstadt? $(touch BOESE)" in sys.argv and "openai/gut" in sys.argv, sys.argv
            assert os.listdir(".") == [], os.listdir(".")
            def ev(**k): print(json.dumps(k), flush=True)
            ev(type="session", id="1")
            ev(type="tool_execution_start", toolCallId="1", toolName="bash", args={"command": "ls"})
            ev(type="tool_execution_end", toolCallId="1", toolName="bash",
               result={"content": [{"type": "text", "text": "datei"}]}, isError=False)
            ev(type="message_end", message={"role": "assistant", "content": [{"type": "text", "text": "Es ist Paris"}],
               "usage": {"input": 5, "output": 6, "cost": {"total": 0.5}}, "stopReason": "stop"})
            """)
        self.run_cli("openai/gut", "--adapter", "pi", env=self.env)
        d = lies(self.out)
        self.assertEqual(100.0, d["total"], self.log)
        res = d["results"][0]
        self.assertEqual("Es ist Paris", res["response"])
        self.assertEqual("datei", res["tool_calls"][0]["result"])
        self.assertEqual((5, 6, 0.5), (res["tokens_in"], res["tokens_out"], res["cost"]))

    def test_hermes_text(self):
        self.u.task("a", "Hauptstadt?", PARIS)
        self.programm("hermes", 'assert "gut" in sys.argv and "openai" in sys.argv\nprint("Paris")\n')
        self.run_cli("openai/gut", "--adapter", "hermes", env=self.env)
        self.assertEqual("Paris", lies(self.out)["results"][0]["response"], self.log)

    def test_exit_code_ist_technischer_fehler(self):
        self.u.task("a", "p", [{"type": "not_contains", "value": "x"}])
        self.programm("hermes", 'print("kein Schluessel", file=sys.stderr); sys.exit(3)\n')
        self.run_cli("openai/gut", "--adapter", "hermes", env=self.env)
        d = lies(self.out)
        self.assertEqual(0.0, d["total"])
        self.assertIn("kein Schluessel", d["results"][0]["error"])

    def test_programm_fehlt(self):
        self.u.task("a", "p", PARIS)
        r = self.run_cli("openai/gut", "--adapter", "pi", env={"PATH": "/usr/bin:/bin"})
        self.assertNotEqual(0, r.returncode)
        self.assertIn("pi", self.log)
        self.assertIn("nicht gefunden", self.log)

    def test_timeout_toetet_den_ganzen_prozessbaum(self):
        self.u.task("a", "p", PARIS)
        pidf = self.u.root / "pid"
        self.programm("hermes", f"""
            k = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
            open({str(pidf)!r}, "w").write(str(k.pid)); time.sleep(60)
            """)
        t0 = time.time()
        self.run_cli("openai/gut", "--adapter", "hermes", "--timeout", "2", env=self.env)
        self.assertLess(time.time() - t0, 40, "der Bench wartet auf den Kindprozess statt ihn zu beenden")
        self.assertIn("timeout", lies(self.out)["results"][0]["error"].lower())
        import psutil
        pid = int(pidf.read_text())
        ende = time.time() + 5
        while time.time() < ende and psutil.pid_exists(pid) and \
                psutil.Process(pid).status() != psutil.STATUS_ZOMBIE:
            time.sleep(0.1)
        self.assertFalse(psutil.pid_exists(pid) and psutil.Process(pid).status() != psutil.STATUS_ZOMBIE)

    def test_eigenes_programm_aus_harness_yaml(self):
        self.u.task("a", "Hauptstadt?", PARIS)
        self.programm("mein_tool", 'print("Paris von", sys.argv[1])\n')
        d = self.u.home / ".data" / "isaa_bench"
        d.mkdir(parents=True)
        (d / "harness.yaml").write_text('mein: {command: ["mein_tool", "{model_name}", "{prompt}"], output: text}\n')
        self.run_cli("openai/gut", "--adapter", "mein", env=self.env)
        self.assertEqual("Paris von gut", lies(self.out)["results"][0]["response"], self.log)


class AgentTest(_Lauf):
    """Echter FlowAgent im eigenen Prozess; das Modell ruft erst ein Tool, dann final_answer."""

    def setUp(self):
        super().setUp()
        self.u.task("a", "Hauptstadt?", PARIS + [{"type": "tool_called", "name": self.TOOL}])

        def agent(prompt, body):
            if ist_judge(prompt):
                return judge_kann(prompt, body)
            namen = [t["function"]["name"] for t in body.get("tools") or []]
            schon = any(m.get("role") == "tool" or "VON-TOOL" in str(m.get("content")) for m in body["messages"])
            if "final_answer" not in namen:
                return "Paris"
            if not schon and self.TOOL in namen:
                return ("CALL", self.TOOL, self.ARGS)
            return ("CALL", "final_answer", {"answer": "Paris", "success": True})
        self.u.llm.models["agent"] = agent

    TOOL, ARGS = "think", {"thought": "VON-TOOL"}

    def pruefe(self, adapter):
        r = self.run_cli("openai/agent", "--adapter", adapter, "--timeout", "60")
        self.assertEqual(0, r.returncode, self.log[-3000:])
        d = lies(self.out)
        res = d["results"][0]
        self.assertIn("Paris", res["response"])
        self.assertIn(self.TOOL, [t["name"] for t in res["tool_calls"]])
        self.assertEqual(100.0, d["total"], res["checks"])
        self.assertGreater(res["tokens_in"], 0)
        self.assertEqual([], [p for p in self.u.home.rglob("Agents/*") if p.name == "self"],
                         "der Agent des Nutzers darf nicht angefasst werden")

    def test_agent(self):
        self.pruefe("agent")

    def test_stream(self):
        self.pruefe("stream")


class PageEngineTest(AgentTest):
    TOOL, ARGS = "code_run", {"code": "print('VON-TOOL')"}

    test_agent = test_stream = None

    def test_page(self):
        self.pruefe("page")


class NpmStartdateiTest(unittest.TestCase):
    """Windows: `pi` ist dort `pi.cmd`. Vorlage mit npms eigenem cmd-shim erzeugt."""

    def test_js_programm_wird_direkt_gestartet(self):
        import tempfile
        from unittest.mock import patch
        from toolboxv2.mods.isaa.base.bench.harness import unwrap_npm_cmd
        d = Path(self.enterContext(tempfile.TemporaryDirectory()))
        shim = d / "pi.cmd"
        zeile = '"%_prog%"  "%dp0%\\node_modules\\@x\\pi\\dist\\cli.js" %*'
        shim.write_text('@ECHO off\r\nSET "_prog=%dp0%\\node.exe"\r\n' + zeile)
        node = d / "node"
        node.write_text("")
        node.chmod(0o755)
        with patch.dict(os.environ, {"PATH": str(d)}):
            if os.name != "nt":
                self.assertEqual([str(node), str(d / "node_modules/@x/pi/dist/cli.js")], unwrap_npm_cmd(str(shim)))
            shim.write_text("@echo off\r\nmein.exe %*")
            with self.assertRaisesRegex(ValueError, "Batch-Datei"):
                unwrap_npm_cmd(str(shim))


if __name__ == "__main__":
    unittest.main()
