"""Betriebsumgebung fuer die Bench-Tests.

Einziges Double: der LLM-Anbieter, als OpenAI-kompatibler HTTP-Server (Prozessgrenze, testing_guide Regel 2).
Agent, Shell, Sandbox, Grader, CLI und Web-UI laufen echt, die Arbeitskopie ist ein echter Stand der ToolBox (HEAD).

Je Modellname ein Verhalten: `llm.models["gut"] = lambda prompt, body: "Antwort"`.
Rueckgabe: str = Text, int = HTTP-Fehlercode, ("CALL", name, args) = Tool-Aufruf, ("DENKT", text, rueckgabe) = Gedanken davor,
("HTTP", code, body) = Fehler mit diesem Wortlaut, ("ABRISS", text) = der Stream bricht nach diesem Text mit einem Fehler ab.
"""
from __future__ import annotations

import functools
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO = Path(__file__).resolve().parents[5]
BENCH = "toolboxv2.mods.isaa.base.bench"
ALTER_BERICHT = Path(__file__).parent / "alter_bericht.json"


@functools.cache
def head() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True,
                          check=True).stdout.strip()


class FakeAnbieter:
    def __init__(self):
        self.models: dict = {}
        self.requests: list[dict] = []
        self.denkfeld = "reasoning"         # Ollama, OpenRouter; "reasoning_content": vLLM, llama.cpp, DeepSeek
        owner = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                owner.requests.append(body)
                content = body["messages"][-1].get("content")
                if isinstance(content, list):
                    content = " ".join(p.get("text", "") for p in content if isinstance(p, dict))
                fn = owner.models.get(body["model"])
                out = fn(content or "", body) if fn else 404
                try:
                    self._antwort(body, out)
                except (BrokenPipeError, ConnectionResetError):      # der Bench hat abgebrochen
                    pass

            def _antwort(self, body, out):
                if isinstance(out, int):
                    return self._json(out, {"error": {"message": f"fake {out}"}})
                if out[:1] == ("HTTP",):
                    return self._json(*out[1:])
                if out[:1] == ("ABRISS",):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    for ev in ({"choices": [{"index": 0, "delta": {"content": out[1]}, "finish_reason": None}]},
                               {"error": {"message": "Provider returned error", "code": 502}}):
                        self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode())
                    return
                gedacht = ""
                if isinstance(out, tuple) and out[0] == "DENKT":
                    _, gedacht, out = out
                msg = {"role": "assistant", "content": out if isinstance(out, str) else None}
                fin = "stop"
                if not isinstance(out, str):
                    fin = "tool_calls"
                    msg["tool_calls"] = [{"index": 0, "id": f"c{len(owner.requests)}", "type": "function",
                                          "function": {"name": out[1], "arguments": json.dumps(out[2])}}]
                if gedacht:
                    msg[owner.denkfeld] = gedacht
                usage = {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}
                if not body.get("stream"):
                    return self._json(200, {"model": body["model"], "usage": usage,
                                            "choices": [{"index": 0, "message": msg, "finish_reason": fin}]})
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for ev in ({"choices": [{"index": 0, "delta": msg, "finish_reason": None}]},
                           {"choices": [{"index": 0, "delta": {}, "finish_reason": fin}], "usage": usage}):
                    self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")

            def _json(self, code, obj):
                data = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self._srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.base = f"http://127.0.0.1:{self._srv.server_address[1]}/v1"
        threading.Thread(target=self._srv.serve_forever, daemon=True).start()

    def stop(self):
        self._srv.shutdown()
        self._srv.server_close()

    def asked(self, model: str) -> list[dict]:
        return [r for r in self.requests if r["model"] == model]


def arbeiter(*schritte, schluss="fertig"):
    """Ein Modell, das der Reihe nach Werkzeuge benutzt. Schritt: Shell-Befehl oder (werkzeug, argumente)."""
    schritte = [("shell", {"command": s, "timeout": 60, "idle_timeout": 30}) if isinstance(s, str) else s
                for s in schritte]
    plan = [("load_tools", {"tools": sorted({n for n, _ in schritte})}), *schritte] if schritte else []

    def modell(prompt, body):
        if not body.get("tools"):                                    # Nebenaufrufe des Agenten, z. B. Zusammenfassen
            return "ok"
        n = modell.schritt
        modell.schritt += 1
        if n < len(plan):
            return ("CALL", *plan[n])
        return ("CALL", "final_answer", {"answer": schluss, "success": True})
    modell.schritt = 0
    return modell


CHECKS = '''
from pathlib import Path
from bench_grade import check, equal

@check("inhalt")
def inhalt():
    p = Path("antwort.txt")
    equal("56", p.read_text().strip() if p.exists() else None)

@check("extra")
def extra():
    equal(True, Path("extra.txt").exists())
'''
CHECKLISTE = [{"id": "inhalt", "title": "Antwort stimmt", "title_en": "Answer is right", "points": 80, "required": True},
              {"id": "extra", "title": "Zugabe", "title_en": "Extra", "points": 20}]
LOESUNG = """diff --git a/antwort.txt b/antwort.txt
new file mode 100644
--- /dev/null
+++ b/antwort.txt
@@ -0,0 +1 @@
+56
diff --git a/extra.txt b/extra.txt
new file mode 100644
--- /dev/null
+++ b/extra.txt
@@ -0,0 +1 @@
+x
"""
FALSCH = LOESUNG.replace("+56", "+57")


class Umgebung:
    """Temp-TB_HOME + Umgebungsvariablen. `use(testcase)` raeumt per addCleanup auf."""

    def __init__(self):
        self.root = Path(tempfile.mkdtemp(prefix="bench_test_"))
        self.home = self.root / "home"
        self.home.mkdir()
        self.tasks = self.root / "tasks"
        self.tasks.mkdir()
        self.llm = FakeAnbieter()
        # litellm unimportierbar machen, auch wenn es auf dem Rechner installiert ist
        self.block = self.root / "block"
        self.block.mkdir()
        (self.block / "litellm.py").write_text("raise ImportError('litellm ist im Test gesperrt')\n")

    def env(self) -> dict:
        return dict(OPENAI_API_BASE=self.llm.base, OPENAI_API_KEY="x",
                    NO_PROXY="127.0.0.1,localhost", no_proxy="127.0.0.1,localhost",
                    XDG_CONFIG_HOME=str(self.root / "appdata"), APPDATA=str(self.root / "appdata"),
                    TB_HOME=str(self.home), BLITZMODEL="openai/speed", FASTMODEL="openai/fast",
                    COMPLEXMODEL="openai/complex", SUMMARYMODEL="openai/fast", ISAA_AUTO_PACK="0",
                    TB_EMBED_LOCAL="0", TB_EMBED_AUTOINSTALL="0", ISAA_LLM_RETRIES="1", ISAA_LLM_PATIENCE="0",
                    ISAA_LLM_PATIENCE_LONG="1",
                    PYTHONPATH=os.pathsep.join([str(self.block), str(REPO)]), PYTHONIOENCODING="utf-8")

    def use(self, case):
        from unittest.mock import patch
        p = patch.dict(os.environ, self.env())
        p.start()
        case.addCleanup(p.stop)
        case.addCleanup(lambda: shutil.rmtree(self.root, ignore_errors=True))
        case.addCleanup(self.llm.stop)
        return self

    def task(self, tid="rechnen", ordner=None, checks_py=CHECKS, solution=LOESUNG, wrong=None, **kw) -> Path:
        """Eine Aufgabe im echten Format. Vorgabe: `antwort.txt` mit 56 anlegen."""
        import yaml
        d = (ordner or self.tasks) / tid
        (d / "wrong").mkdir(parents=True)
        (d / "task.yaml").write_text(yaml.safe_dump({
            "id": tid, "level": "fast", "title": "Rechnen", "title_en": "Maths", "start": head(), "timeout": 90,
            "steps": 12, "prompt": "Schreibe das Ergebnis von 7*8 in antwort.txt.", "checks": CHECKLISTE, **kw},
            allow_unicode=True), encoding="utf-8")
        (d / "checks.py").write_text(checks_py, encoding="utf-8")
        (d / "solution.patch").write_text(solution, encoding="utf-8", newline="\n")
        for name, text in (wrong or {"zahl": FALSCH}).items():
            (d / "wrong" / f"{name}.patch").write_text(text, encoding="utf-8", newline="\n")
        return d

    def cli(self, *args, timeout=170, env=None) -> subprocess.CompletedProcess:
        """Der Befehl aus dem Readme, als eigener Prozess, aus einem fremden Ordner."""
        return subprocess.run([sys.executable, "-m", BENCH, *map(str, args)], cwd=self.root, timeout=timeout,
                              env={**os.environ, **self.env(), **(env or {})}, capture_output=True, text=True,
                              encoding="utf-8", errors="replace")


def bericht(name="alpha", sandbox="docker", antwort="fertig", punkte=(True, True), **kw):
    """Ein neuer Bericht ohne Lauf, fuer Anzeige und Rechnung."""
    from toolboxv2.mods.isaa.base.bench.core import CheckResult, Report, TaskResult
    a, b = punkte
    return Report(model_id=name, metadata={"adapter": "stream", "model": "openai/x", "sandbox": sandbox}, results=[
        TaskResult("rechnen", "fast", title="Rechnen", title_en="Maths", prompt="Rechne", response=antwort,
                   diff="+56\n", checks=[
                       CheckResult("inhalt", a, points=80, required=True, title="Antwort stimmt",
                                   title_en="Answer is right", expected="" if a else "'56'", got="" if a else "'57'"),
                       CheckResult("extra", b, points=20, title="Zugabe", title_en="Extra")], **kw)])


def wiederholt(name, *durchgaenge):
    """Bericht mit mehreren Durchgaengen: je Durchgang die Punkte der Aufgaben a, b, … (100, 80, 20 oder 0)."""
    from toolboxv2.mods.isaa.base.bench.core import Report
    rep = Report(name, metadata={"adapter": "stream", "model": "openai/x", "sandbox": "docker", "repeat": len(durchgaenge)})
    for n, punkte in enumerate(durchgaenge, 1):
        for tid, p in zip("abc", punkte):
            r = bericht(punkte=(p >= 80, p in (20, 100)), antwort=f"Antwort {tid}{n}").results[0]
            r.task_id = r.title = r.title_en = tid
            r.round = n
            rep.results.append(r)
    return rep
