"""Das Python der Page-Engine laeuft in der Sandbox (Specs v2 G70)."""
import asyncio
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from bench_betrieb import REPO, Umgebung  # noqa: E402

from toolboxv2.mods.isaa.base.Agent.page.core import KERNEL_ACTIONS  # noqa: E402
from toolboxv2.mods.isaa.base.Agent.page.kernel import InProcessKernel  # noqa: E402
from toolboxv2.mods.isaa.base.bench import sandbox  # noqa: E402
from toolboxv2.mods.isaa.base.bench.kernel import BoxKernel  # noqa: E402

DOCKER = bool(shutil.which("docker")) and not subprocess.run(["docker", "version"], capture_output=True).returncode


class KernelTest(unittest.IsolatedAsyncioTestCase):

    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.work = Path(d.name) / "project"
        self.work.mkdir()
        self.gerufen = []

    def neu(self, kernel):
        async def gateway(name, args):
            self.gerufen.append((name, args))
            if name == "kaputt":
                raise PermissionError("nein")
            await asyncio.sleep(0)
            return {"success": True, "args": args}

        async def action(name, args):
            return f"{name}:{sorted(args)}"
        docs = {"lesen": "Liest etwas.", "kaputt": "Geht nie."}
        kernel.bind(gateway, lambda: list(docs), lambda b, m, c: {"ref": f"bild-{len(b)}", "mime": m, "caption": c}, cap_check=lambda c: False,
                    get_tool_docs=lambda: docs, action_dispatch=action, actions_schema=KERNEL_ACTIONS, search_tools=lambda q, k=8: [(q, "gefunden")])
        return kernel

    def box(self, kind="local"):
        box = sandbox.open_box(kind, "kerneltest", self.work, 120)
        self.addCleanup(box.close)
        return self.neu(BoxKernel(box))

    async def test_arbeitet_wie_der_kernel_im_betrieb(self):
        zellen = ["x = 41\nx + 1", "x", "print('a'); None", "def f(a, b=1):\n    return a", "[][1]", "import nichtda", "(",
                  "await tools('lesen', a=1)", "await tools.lesen(a='ü')", "tools.lesen.sync(b=2)", "repr(tools.lesen)", "dir(tools)", "tools",
                  "await tools.kaputt()", "await tools('gibtsnicht')", "await tools.search('q')", "await recall(query='x')", "await actions.recall(ref='y')",
                  "await tools('recall', query='z')", "show(b'123', caption='c')", "import asyncio\nawait asyncio.gather(*(tools.lesen(i=i) for i in range(5)))",
                  "0", "''", "import os\nos.environ.get('GIBTSNICHT')"]
        a, b = self.neu(InProcessKernel()), self.box()
        for z in zellen:
            with self.subTest(z):
                erwartet, ist = await a.run(z, 20), await b.run(z, 20)
                kurz = lambda e: (e.ok, e.truthy, e.media, e.text if e.ok else e.text.splitlines()[-1])  # noqa: E731
                self.assertEqual(kurz(erwartet), kurz(ist))
                self.assertEqual(a.digest(4000), b.digest(4000))
        self.assertEqual(50, len(b.digest(50)))
        await b.close()

    async def test_haenger_abbruch_und_ende(self):
        k = self.box()
        await k.run("x = 1", 20)
        r = await k.run("while True: pass", 1)
        self.assertFalse(r.ok)
        self.assertRegex(r.text, "exceeded 1s.*variables are gone")
        self.assertIn("NameError", (await k.run("x", 20)).text, "danach geht es mit einem frischen weiter")
        self.assertRegex((await k.run("import os; os._exit(3)", 20)).text, "ended")
        self.assertIn("SystemExit", (await k.run("import sys; sys.exit()", 20)).text)
        self.assertEqual("ok\nresult: 5", (await k.run("import subprocess\nsubprocess.run(['echo', '{\"done\": 1}'])\ninput if False else 5", 20)).text)
        self.assertIn("EOFError", (await k.run("input()", 20)).text)
        t = asyncio.create_task(k.run("import time; time.sleep(60)", 60))
        await asyncio.sleep(0.5)
        t.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await t
        self.assertEqual("ok\nresult: 7", (await k.run("7", 20)).text)
        await k.close()
        self.assertFalse(k.running)

    async def test_startet_im_projekt_und_laedt_dessen_code(self):
        (self.work / "mein.py").write_text("WERT = 9")
        (self.work / "toolboxv2").mkdir()
        (self.work / "toolboxv2" / "__init__.py").write_text("WO = 'projekt'")
        k = self.box()
        self.assertEqual("ok\nresult: (9, 'projekt')", (await k.run("import mein, toolboxv2\nopen('neu.txt', 'w').write('x')\nmein.WERT, toolboxv2.WO", 20)).text)
        self.assertTrue((self.work / "neu.txt").exists())
        for p in (k.box.dir / "kernel").iterdir():
            if p.is_file():         # der Agent kann sie lesen (G39)
                self.assertNotRegex(p.read_text(encoding="utf-8"), r"(?i)bench|grader|specs v2", p.name)

    @unittest.skipUnless(DOCKER, "Docker laeuft nicht")
    async def test_docker_ohne_netz_ohne_schluessel_ohne_rechner(self):
        os.environ["OPENAI_API_KEY"] = "geheim"
        self.addCleanup(os.environ.pop, "OPENAI_API_KEY", None)
        k = self.box("docker")
        r = await k.run("import os, socket\n(os.getcwd(), sorted(os.listdir('/sys/class/net')), 'OPENAI_API_KEY' in os.environ, "
                        f"os.path.exists({str(REPO)!r}))", 20)
        self.assertEqual("ok\nresult: ('/project', ['lo'], False, False)", r.text)
        self.assertEqual("ok\nresult: {'success': True, 'args': {'a': 1}}", (await k.run("await tools.lesen(a=1)", 20)).text)
        r = await k.run("import subprocess\nsubprocess.Popen(['sleep', '4321'])\nwhile True: pass", 2)
        self.assertIn("exceeded", r.text)
        r = await k.run("import glob\n[p for p in glob.glob('/proc/[0-9]*/cmdline') if '43' + '21' in open(p).read()]", 20)
        self.assertEqual("ok\nresult: []", r.text, "im Container laeuft noch etwas")
        await k.close()


class LaufTest(unittest.TestCase):

    def lauf(self, sandbox_):
        u = Umgebung().use(self)
        u.task()
        code = ("import os\nopen('antwort.txt', 'w').write('56')\nopen('extra.txt', 'w').write(' '.join(sorted(os.listdir('/sys/class/net'))) + "
                f"str(os.path.exists({str(REPO)!r})) + str(any('OPENAI' in k for k in os.environ)))\nprint(await tools('shell', command='echo SHELL'))")
        plan = [("code_run", {"code": code}), ("plan", {"op": "add", "title": "a", "check": "open('antwort.txt').read() == '56'"}),
                ("mark_done", {"box_id": "B1"})]

        def modell(prompt, body):
            if not body.get("tools"):
                return "ok"
            return ("CALL", *(plan.pop(0) if plan else ("final_answer", {"answer": "fertig"})))
        u.llm.models["gut"] = modell
        out = u.root / "r.json"
        r = u.cli("run", "--task-dir", u.tasks, "--model", "openai/gut", "-o", out, "--sandbox", sandbox_, "--adapter", "page")
        self.assertEqual(0, r.returncode, r.stdout + r.stderr)
        res = json.loads(out.read_text(encoding="utf-8"))["results"][0]
        self.assertEqual((True, 1.0), (res["passed"], res["score"]), res)
        self.assertIn("SHELL", res["tool_calls"][0]["result"])
        self.assertFalse((u.root / "antwort.txt").exists())
        return res

    def test_lokal(self):
        self.lauf("local")

    @unittest.skipUnless(DOCKER, "Docker laeuft nicht")
    def test_docker(self):
        self.assertIn("+loFalseFalse", self.lauf("docker")["diff"])


if __name__ == "__main__":
    unittest.main()
