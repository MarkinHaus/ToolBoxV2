"""
Externe Coding-Programme (pi, hermes, eigene) als Adapter.

`<TB_HOME>/.data/isaa_bench/harness.yaml` ergaenzt oder ueberschreibt die Vorgaben:

    mein_tool:
      command: ["mein_tool", "--model", "{model}", "--ask", "{prompt}"]
      output: text        # text | pi-json

Platzhalter: {model} {provider} {model_name} {prompt}. Ohne Shell, je Aufgabe ein leerer Ordner.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

from toolboxv2.mods.isaa.base.bench import paths
from toolboxv2.mods.isaa.base.bench.adapters import BUILTIN, BenchError, _BaseAdapter

# Aufrufe nach deren Doku; nicht gegen die echten Programme geprueft (OODA5_bericht.md)
DEFAULTS = {
    "pi": {"command": ["pi", "--mode", "json", "--no-session", "--model", "{model}", "-p", "{prompt}"],
           "output": "pi-json"},
    "hermes": {"command": ["hermes", "chat", "-Q", "-m", "{model_name}", "--provider", "{provider}",
                           "-q", "{prompt}"], "output": "text"},
}
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


@dataclass
class Harness:
    name: str
    command: list[str]
    output: str = "text"

    def resolve(self) -> list[str]:
        """Programm suchen. Rueckgabe: Anfang der Kommandozeile."""
        exe = shutil.which(self.command[0])
        if not exe:
            raise ValueError(f"Programm '{self.command[0]}' (Adapter '{self.name}') nicht gefunden. "
                             f"Installieren oder den Pfad in {paths.harness_file()} eintragen.")
        return unwrap_npm_cmd(exe) if exe.lower().endswith((".cmd", ".bat")) else [exe]

    def argv(self, model: str, prompt: str) -> list[str]:
        provider, _, name = model.partition("/")
        values = {"model": model, "provider": provider, "model_name": name or model, "prompt": prompt}
        # ein Durchgang: Platzhalter im Prompt selbst bleiben Text
        return self.resolve() + [re.sub(r"\{(model|provider|model_name|prompt)\}", lambda m: values[m[1]], a)
                                 for a in self.command[1:]]


def unwrap_npm_cmd(shim: str) -> list[str]:
    """Windows: npm legt `pi.cmd` an. cmd.exe zerlegt mehrzeilige Prompts und Sonderzeichen,
    deshalb das JS-Programm dahinter direkt mit node starten."""
    m = re.search(r'"%(?:~dp0|dp0%)\\?([^"%]+\.[cm]?js)"', Path(shim).read_text(encoding="utf-8", errors="replace"))
    node = shutil.which("node")
    if not m or not node:
        raise ValueError(f"'{shim}' ist eine Batch-Datei; Prompts kommen darueber nicht heil an. "
                         f"In {paths.harness_file()} das eigentliche Programm eintragen (z.B. node + JS-Datei).")
    return [node, str(Path(shim).parent.joinpath(*m[1].split("\\")))]


def load_harnesses() -> dict[str, Harness]:
    import yaml
    conf = dict(DEFAULTS)
    f = paths.harness_file()
    if f.exists():
        own = yaml.safe_load(f.read_text(encoding="utf-8")) or {}
        if not isinstance(own, dict):
            raise ValueError(f"{f}: erwartet wird 'name: {{command: [...], output: text}}'")
        conf.update(own)
    out = {}
    for name, c in conf.items():
        cmd = c.get("command") if isinstance(c, dict) else None
        if name in BUILTIN or not re.fullmatch(r"[\w-]+", str(name)):
            raise ValueError(f"{f}: Name '{name}' geht nicht (belegt oder Sonderzeichen)")
        if not (isinstance(cmd, list) and cmd and all(isinstance(a, str) for a in cmd)
                and any("{prompt}" in a for a in cmd[1:])):
            raise ValueError(f"{f}: '{name}.command' muss eine Liste aus Texten mit '{{prompt}}' sein")
        if c.get("output", "text") not in PARSERS:
            raise ValueError(f"{f}: '{name}.output' muss {' oder '.join(PARSERS)} sein")
        out[name] = Harness(name, cmd, c.get("output", "text"))
    return out


def get_harness(name: str) -> Harness:
    return load_harnesses()[name]


def _parse_text(out: str) -> tuple[str, dict]:
    # hermes -Q schreibt als letzte Zeile `session_id: …`
    lines = [z for z in ANSI.sub("", out).splitlines() if not re.match(r"\s*session_id:\s*\S+\s*$", z)]
    return "\n".join(lines).strip(), {}


def _text(content) -> str:
    if isinstance(content, str):
        return content
    return "".join(p.get("text", "") for p in content or [] if isinstance(p, dict) and p.get("type") == "text")


def _parse_pi_json(out: str) -> tuple[str, dict]:
    text, error, calls, cost, seen = "", "", {}, None, False
    tin = tout = 0
    for line in out.splitlines():
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if not isinstance(ev, dict):
            continue
        seen = True
        kind = ev.get("type")
        if kind == "message_end" and (ev.get("message") or {}).get("role") == "assistant":
            m = ev["message"]
            text = _text(m.get("content")) or text
            error = m.get("errorMessage") or "" if m.get("stopReason") == "error" else ""
            u = m.get("usage") or {}
            tin, tout = tin + int(u.get("input") or 0), tout + int(u.get("output") or 0)
            c = (u.get("cost") or {}).get("total")
            if c is not None:
                cost = (cost or 0.0) + float(c)
        elif kind == "tool_execution_start":
            calls[ev.get("toolCallId")] = {"name": ev.get("toolName"), "args": ev.get("args") or {}, "result": ""}
        elif kind == "tool_execution_end" and ev.get("toolCallId") in calls:
            res = ev.get("result")
            calls[ev["toolCallId"]]["result"] = _text(res.get("content")) if isinstance(res, dict) else str(res or "")
    if not seen:
        raise BenchError(f"keine JSON-Ereignisse in der Ausgabe: {out[:200]!r}")
    if error:
        raise BenchError(error)
    return text, {"tool_calls": list(calls.values()), "tokens_in": tin, "tokens_out": tout, "total_cost": cost}


PARSERS = {"text": _parse_text, "pi-json": _parse_pi_json}


def kill_tree(pid: int) -> None:
    import psutil
    try:
        root = psutil.Process(pid)
        procs = [*root.children(recursive=True), root]
    except psutil.NoSuchProcess:
        return
    for p in procs:
        try:
            p.kill()
        except psutil.NoSuchProcess:
            pass
    psutil.wait_procs(procs, timeout=5)


class HarnessAdapter(_BaseAdapter):
    def __init__(self, harness: Harness, model: str, *args, **kw):
        super().__init__(*args, **kw)
        self.harness, self.model = harness, model
        self.default_id = harness.name
        self.reports_tools = harness.output == "pi-json"

    async def _call(self, prompt: str) -> tuple[str, dict]:
        work = tempfile.mkdtemp(prefix="isaa_bench_")
        try:
            proc = await asyncio.create_subprocess_exec(
                *self.harness.argv(self.model, prompt), cwd=work, stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
                env={**os.environ, "NO_COLOR": "1"})
            try:
                out, err = await proc.communicate()
            except asyncio.CancelledError:  # Timeout des Runners
                kill_tree(proc.pid)
                await proc.wait()
                raise
            out, err = out.decode("utf-8", "replace"), err.decode("utf-8", "replace")
            if proc.returncode:
                raise BenchError(f"{self.harness.name} Exit {proc.returncode}: {(err or out).strip()[-400:]}")
            text, info = PARSERS[self.harness.output](out)
            root = Path(work)
            info["sandbox_state"] = {"files_created": [p.relative_to(root).as_posix()
                                                       for p in root.rglob("*") if p.is_file()]}
            return text, info
        finally:
            shutil.rmtree(work, ignore_errors=True)
