"""Das Python der Page-Engine (`code_run` und Checks) in der Sandbox statt im Prozess des Bench (Specs v2 G70).

Drinnen laeuft derselbe Kernel wie im Betrieb (`page/kernel.py`), gestartet von `kernel_worker.py`. Werkzeuge, Seiten-Aktionen
und Bilder ruft er ueber eine Leitung hier draussen auf, dort gilt weiter die Freigabe der Engine.
"""
from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import shutil
import sys
import uuid
from pathlib import Path

from toolboxv2.mods.isaa.base.bench import paths

GRACE = 3               # Sekunden nach dem Zeitlimit der Zelle: Wartet sie, meldet sich der Kernel selbst. Rechnet sie, wird er beendet
MAX_LINE = 256 * 1024 * 1024


def _files(folder: Path) -> Path:
    from toolboxv2.mods.isaa.base import Agent
    agent, target = Path(Agent.__file__).parent, folder / "kernel"
    if not target.exists():
        target.mkdir()
        shutil.copyfile(paths.PKG / "kernel_worker.py", target / "start.py")
        shutil.copyfile(agent / "page" / "kernel.py", target / "kernel.py")
        shutil.copyfile(agent / "live_harness.py", target / "live_harness.py")
        (target / "__init__.py").write_text("", encoding="utf-8")
        (target / "core.py").write_text("from dataclasses import dataclass, field\n\n\n@dataclass\nclass Exec:\n    ok: bool\n    text: str\n"
                                        "    truthy: bool | None = None\n    media: list = field(default_factory=list)\n", encoding="utf-8")
    return target


class BoxKernel:
    trusted = False

    def __init__(self, box):
        self.box, self.process, self._digest = box, None, ""

    def bind(self, gateway, get_tool_names, show, cap_check=None, action_dispatch=None, actions_schema=None, get_tool_docs=None,
             search_tools=None) -> None:
        self._gateway, self._names, self._show, self._action = gateway, get_tool_names, show, action_dispatch
        self._actions, self._docs, self._search = actions_schema or [], get_tool_docs or dict, search_tools or (lambda q, k=8: [])

    @property
    def running(self) -> bool:
        return self.process is not None and self.process.returncode is None

    async def _start(self) -> None:
        launch, folder = self.box.launch(), await asyncio.to_thread(_files, self.box.dir)
        self._id = f"k{uuid.uuid4().hex}"
        pipes = {"stdin": asyncio.subprocess.PIPE, "stdout": asyncio.subprocess.PIPE, "stderr": asyncio.subprocess.DEVNULL, "limit": MAX_LINE}
        if args := launch.get("args"):          # docker exec … /bin/bash: statt der Shell der Kernel
            self.process = await asyncio.create_subprocess_exec(*(a.replace("{id}", self._id) for a in args[:-1]), "python",
                                                                f"{launch['script_path']}/{folder.name}/start.py", **pipes)
        else:
            self.process = await asyncio.create_subprocess_exec(sys.executable, str(folder / "start.py"), cwd=launch["cwd"], env=launch["env"], **pipes)

    async def _send(self, message: dict) -> None:
        self.process.stdin.write((json.dumps(message, default=str) + "\n").encode())
        await self.process.stdin.drain()

    async def _answer(self, m: dict) -> None:
        try:
            if m["kind"] == "tool":
                value = await self._gateway(m["name"], m["args"])
            elif m["kind"] == "action":
                value = await self._action(m["name"], m["args"])
            elif m["kind"] == "search":
                value = list(self._search(m["query"], m["k"]))
            else:
                value = self._show(base64.b64decode(m["data"]), m["mime"], m["caption"])
            reply = {"reply": m["call"], "value": value}
        except Exception as e:
            reply = {"reply": m["call"], "error": type(e).__name__, "text": str(e.args[0]) if len(e.args) == 1 else str(e)}
        with contextlib.suppress(ConnectionError):
            await self._send(reply)

    async def _until_done(self, message: dict) -> dict | None:
        calls: set[asyncio.Task] = set()
        try:
            with contextlib.suppress(ConnectionError):
                await self._send(message)
            while line := await self.process.stdout.readline():
                m = json.loads(line)
                if "done" in m:
                    return m
                # hier gestartet, nicht in einem Dauerlaeufer: Die Aufrufe brauchen den Kontext (Session) dieses Schritts
                task = asyncio.create_task(self._answer(m))
                calls.add(task)
                task.add_done_callback(calls.discard)
            return None
        finally:
            for task in calls:
                task.cancel()

    async def run(self, code: str, timeout: float):
        from toolboxv2.mods.isaa.base.Agent.page.core import Exec
        if not self.running:
            await self._start()
        try:
            m = await asyncio.wait_for(self._until_done({"run": code, "timeout": timeout, "names": list(self._names()), "docs": self._docs(),
                                                         "actions": self._actions}), timeout + GRACE)
        except asyncio.TimeoutError:
            await self._kill()
            return Exec(False, f"error: cell exceeded {timeout}s, python was restarted, all variables are gone")
        except asyncio.CancelledError:
            await self._kill()
            raise
        if m is None:
            await self._kill()
            return Exec(False, "error: the python process ended, all variables are gone")
        self._digest = m["digest"]
        return Exec(m["ok"], m["text"], m["truthy"], m["media"])

    def digest(self, max_chars: int) -> str:
        return self._digest[:max_chars]

    async def _kill(self) -> None:
        """Mit allem, was der Code gestartet hat. Das Beenden von `docker exec` allein liesse es im Container weiterlaufen."""
        self._digest, process = "", self.process
        if process is None:
            return
        if stop := self.box.launch().get("stop"):
            killer = await asyncio.create_subprocess_exec(*(a.replace("{id}", self._id) for a in stop), stdout=asyncio.subprocess.DEVNULL,
                                                          stderr=asyncio.subprocess.DEVNULL)
            await killer.wait()
        from toolboxv2.mods.isaa.base.bench.harness import kill_tree
        await asyncio.to_thread(kill_tree, process.pid)
        await process.wait()

    async def close(self) -> None:
        await self._kill()
