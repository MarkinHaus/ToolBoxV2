"""
Externe Coding-Programme (pi, hermes, eigene) als Adapter, nur im lokalen Modus (Specs v2 G2).

`<TB_HOME>/.data/isaa_bench/harness.yaml` ergaenzt oder ueberschreibt die Vorgaben:

    mein_tool:
      command: ["mein_tool", "--model", "{model}", "--ask", "{prompt}"]
      output: text        # text | pi-json

Platzhalter: {model} {provider} {model_name} {prompt}. Ohne Shell, gestartet in der Arbeitskopie.
"""
from __future__ import annotations

import asyncio
import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

from toolboxv2.mods.isaa.base.bench import paths
from toolboxv2.mods.isaa.base.bench.adapters import BUILTIN, GONE, assignment
from toolboxv2.mods.isaa.base.bench.runner import BenchError, Trace
from toolboxv2.tb_core.lang import T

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
            raise ValueError(T("Programm {0} (Adapter {1}) nicht gefunden. Installieren oder den Pfad in {2} eintragen.",
                               self.command[0], self.name, paths.harness_file()))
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
        raise ValueError(T("{0} ist eine Batch-Datei; Prompts kommen darüber nicht heil an. In {1} das eigentliche "
                           "Programm eintragen (z.B. node + JS-Datei).", shim, paths.harness_file()))
    return [node, str(Path(shim).parent.joinpath(*m[1].split("\\")))]


def load_harnesses() -> dict[str, Harness]:
    import yaml
    conf = dict(DEFAULTS)
    f = paths.harness_file()
    if f.exists():
        own = yaml.safe_load(f.read_text(encoding="utf-8")) or {}
        if not isinstance(own, dict):
            raise ValueError(T("{0}: erwartet wird name: command: […], output: text", f))
        conf.update(own)
    out = {}
    for name, c in conf.items():
        cmd = c.get("command") if isinstance(c, dict) else None
        if name in BUILTIN + GONE or not re.fullmatch(r"[\w-]+", str(name)):
            raise ValueError(T("{0}: Name {1} geht nicht (belegt oder Sonderzeichen)", f, name))
        if not (isinstance(cmd, list) and cmd and all(isinstance(a, str) for a in cmd)
                and any("{prompt}" in a for a in cmd[1:])):
            raise ValueError(T("{0}: {1}.command muss eine Liste aus Texten mit dem Platzhalter prompt sein", f, name))
        if c.get("output", "text") not in PARSERS:
            raise ValueError(T("{0}: {1}.output muss eins davon sein: {2}", f, name, ", ".join(PARSERS)))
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
    text, error, calls, cost, seen, said, thinking = "", "", {}, None, False, [], False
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
            for part in m.get("content") if isinstance(m.get("content"), list) else []:
                thinking |= part.get("type") == "thinking"
                said.append(part.get("thinking") or part.get("text") or "")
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
        raise BenchError(T("keine JSON-Ereignisse in der Ausgabe: {0}", out[:200]))
    if error:
        raise BenchError(error)
    return text, {"tool_calls": list(calls.values()), "tokens_in": tin, "tokens_out": tout, "cost": cost,
                  "_said": ["\n\n".join(filter(None, said))], "thinking": thinking}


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


class HarnessAdapter:
    def __init__(self, harness: Harness, model: str):
        self.harness, self.model, self.name = harness, model, harness.name

    async def work(self, task, box, trace: Trace) -> None:
        proc = await asyncio.create_subprocess_exec(
            *self.harness.argv(self.model, assignment(task, box, False)), cwd=box.work, stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE, env=box.env())
        try:
            out, err = await proc.communicate()
        except asyncio.CancelledError:          # Zeitlimit
            kill_tree(proc.pid)
            await proc.wait()
            raise
        out, err = out.decode("utf-8", "replace"), err.decode("utf-8", "replace")
        if proc.returncode:
            raise BenchError(f"{self.harness.name} Exit {proc.returncode}: {(err or out).strip()[-400:]}")
        trace.response, info = PARSERS[self.harness.output](out)
        for k, v in info.items():
            setattr(trace, k, v)
