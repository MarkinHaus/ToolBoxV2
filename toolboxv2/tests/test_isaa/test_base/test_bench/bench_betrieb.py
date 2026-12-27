"""Betriebsumgebung fuer die Bench-Tests.

Einziges Double: der LLM-Anbieter, als OpenAI-kompatibler HTTP-Server (Prozessgrenze, testing_guide Regel 2).
Router, Adapter, Judge, Runner, CLI und Web-UI laufen echt. Daten nur im Temp-Ordner (Regel 6).

Je Modellname ein Verhalten: `llm.models["gut"] = lambda prompt, body: "Antwort"`.
Rueckgabe: str = Text, int = HTTP-Fehlercode, (int, text) = Fehler mit Meldung, ("CALL", name, args) = Tool-Aufruf.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO = Path(__file__).resolve().parents[5]
BENCH = "toolboxv2.mods.isaa.base.bench"


def text_of(content) -> str:
    if isinstance(content, list):
        return " ".join(p.get("text", "") for p in content if isinstance(p, dict))
    return content or ""


class FakeAnbieter:
    def __init__(self):
        self.models: dict = {}
        self.requests: list[dict] = []
        owner = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                owner.requests.append(body)
                prompt = text_of(body["messages"][-1].get("content"))
                fn = owner.models.get(body["model"])
                out = fn(prompt, body) if fn else 404
                if isinstance(out, int):
                    return self._json(out, {"error": {"message": f"fake {out}"}})
                if isinstance(out, tuple) and isinstance(out[0], int):
                    return self._json(out[0], {"error": {"message": out[1]}})
                msg = {"role": "assistant", "content": out if isinstance(out, str) else None}
                fin = "stop"
                if not isinstance(out, str):
                    fin = "tool_calls"
                    msg["tool_calls"] = [{"index": 0, "id": f"c{len(owner.requests)}", "type": "function",
                                          "function": {"name": out[1], "arguments": json.dumps(out[2])}}]
                usage = {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18, "cost": 0.25}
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


def ist_judge(prompt: str) -> bool:
    return "strict binary judge" in prompt


def judge_kann(prompt, body):
    """Judge, der wirklich liest: richtig nur, wenn die Antwort die Loesung enthaelt."""
    antwort = prompt.split("## Model response:")[1].split("## Question:")[0]
    ok = any(x in antwort for x in ("56", "Elena", "34650", "Paris", "RICHTIG"))
    return json.dumps({"answer": ok})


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
        block = self.root / "block"
        block.mkdir()
        (block / "litellm.py").write_text("raise ImportError('litellm ist im Test gesperrt')\n")
        self.block = block

    def env(self) -> dict:
        return dict(OPENAI_API_BASE=self.llm.base, OPENAI_API_KEY="x",
                    NO_PROXY="127.0.0.1,localhost", no_proxy="127.0.0.1,localhost",
                    XDG_CONFIG_HOME=str(self.root / "appdata"), APPDATA=str(self.root / "appdata"),
                    TB_HOME=str(self.home), BENCH_JUDGE_MODEL="", BLITZMODEL="openai/speed", FASTMODEL="openai/fast",
                    COMPLEXMODEL="openai/complex", SUMMARYMODEL="openai/fast", ISAA_AUTO_PACK="0",
                    TB_EMBED_LOCAL="0", TB_EMBED_AUTOINSTALL="0", ISAA_LLM_RETRIES="1",
                    PYTHONPATH=os.pathsep.join([str(self.block), str(REPO)]), PYTHONIOENCODING="utf-8")

    def use(self, case):
        import shutil
        from unittest.mock import patch
        p = patch.dict(os.environ, self.env())
        p.start()
        case.addCleanup(p.stop)
        case.addCleanup(lambda: shutil.rmtree(self.root, ignore_errors=True))
        case.addCleanup(self.llm.stop)
        return self

    def task(self, tid: str, prompt: str, checks: list, **kw) -> Path:
        import yaml
        p = self.tasks / f"{tid}.yaml"
        p.write_text(yaml.safe_dump({"id": tid, "prompt": prompt, "checks": checks, **kw}, allow_unicode=True),
                     encoding="utf-8")
        return p

    def cli(self, *args, timeout=100, env=None) -> subprocess.CompletedProcess:
        """Der Befehl aus dem Readme, als eigener Prozess, aus einem fremden Ordner."""
        return subprocess.run([sys.executable, "-m", BENCH, *map(str, args)], cwd=self.root, timeout=timeout,
                              env={**os.environ, **self.env(), **(env or {})}, capture_output=True, text=True,
                              encoding="utf-8", errors="replace")


def dashboard_datei(case, antwort="RICHTIG"):
    """Zwei gespeicherte Berichte (Judge ausgefallen) und die Dashboard-Datei dazu, ueber den echten Befehl."""
    from toolboxv2.mods.isaa.base.bench.core import CheckResult, Report, TaskResult
    u = Umgebung().use(case)
    pfade = []
    for name, text in (("alpha", antwort), ("beta", "FALSCH")):
        r = Report(model_id=name, suite_id="s", results=[TaskResult(
            "t1", "tutorial", ["ehrlich"], prompt="Frage?", response=text,
            checks=[CheckResult("contains", True, "ok"),
                    CheckResult("judge", False, "HTTP 401", skipped=True, question="Ehrlich?")])])
        pfade.append(u.root / f"{name}.json")
        r.save(pfade[-1])
    html = u.root / "dashboard.html"
    p = u.cli("dashboard", *pfade, "-o", html)
    case.assertEqual(0, p.returncode, p.stdout + p.stderr)
    return u, html, pfade
