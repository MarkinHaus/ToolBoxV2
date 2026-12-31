"""Python-Kernel des Agenten, in einem eigenen Prozess. Gestartet als Skript neben `kernel.py`, `core.py` und `live_harness.py`.

Eine Zeile JSON je Nachricht, ueber die urspruengliche Ein- und Ausgabe:

    ->  {"run": code, "timeout": s, "names": [...], "docs": {...}, "actions": [...]}
    <-  {"call": id, "kind": "tool" | "action" | "search" | "show", ...}
    ->  {"reply": id, "value": ...} oder {"reply": id, "error": Art, "text": ...}
    <-  {"done": true, "ok", "text", "truthy", "media", "digest"}
"""
import asyncio
import base64
import builtins
import concurrent.futures
import importlib.util
import itertools
import json
import os
import sys
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, HERE / file, submodule_search_locations=[str(HERE)] if file == "__init__.py" else None)
    module = sys.modules[name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Line:
    """Code des Agenten und seine Programme sehen nur eine leere Eingabe und eine Ausgabe, die niemand liest."""

    def __init__(self):
        self.inp, self.out = os.fdopen(os.dup(0), "r", encoding="utf-8"), os.fdopen(os.dup(1), "w", encoding="utf-8")
        null = os.open(os.devnull, os.O_RDWR)
        os.dup2(null, 0)
        os.dup2(null, 1)
        self.lock, self.ids, self.waiting = threading.Lock(), itertools.count(1), {}

    def send(self, message: dict) -> None:
        with self.lock:
            self.out.write(json.dumps(message, default=str) + "\n")
            self.out.flush()

    def ask(self, kind: str, **fields) -> concurrent.futures.Future:
        n, future = next(self.ids), concurrent.futures.Future()
        self.waiting[n] = future
        self.send({"call": n, "kind": kind, **fields})
        return future

    def read(self, on_run) -> None:
        for line in self.inp:
            message = json.loads(line)
            if "run" in message:
                on_run(message)
            elif future := self.waiting.pop(message["reply"], None):
                if "error" in message:
                    kind = getattr(builtins, message["error"], None)
                    ok = isinstance(kind, type) and issubclass(kind, Exception)
                    future.set_exception(kind(message["text"]) if ok else RuntimeError(f"{message['error']}: {message['text']}"))
                else:
                    future.set_result(message["value"])
        os._exit(0)


async def main() -> None:
    line, runs, loop = Line(), asyncio.Queue(), asyncio.get_running_loop()
    load("page_kernel", "__init__.py")
    # der Kernel holt sich das selbst, unter diesem Namen. Danach weg damit: Der Name gehoert dem Projekt des Agenten
    harness = "toolboxv2.mods.isaa.base.Agent.live_harness"
    load(harness, "live_harness.py")
    kernel = load("page_kernel.kernel", "kernel.py").InProcessKernel()
    known: dict = {"names": [], "docs": {}}

    async def tool(name, args):
        return await asyncio.wrap_future(line.ask("tool", name=name, args=args))

    async def action(name, args):
        return await asyncio.wrap_future(line.ask("action", name=name, args=args))

    def bind(actions) -> None:
        kernel.bind(tool, lambda: known["names"], lambda data, mime, caption: line.ask(
            "show", data=base64.b64encode(data).decode(), mime=mime, caption=caption).result(),
            get_tool_docs=lambda: known["docs"], action_dispatch=action, actions_schema=actions,
            search_tools=lambda query, k=8: [tuple(x) for x in line.ask("search", query=query, k=k).result()])
        del sys.modules[harness]

    if str(HERE) in sys.path:
        sys.path.remove(str(HERE))
    sys.path.insert(0, "")
    threading.Thread(target=line.read, args=(lambda m: loop.call_soon_threadsafe(runs.put_nowait, m),), daemon=True).start()
    bound = False
    while True:
        message = await runs.get()
        known.update(names=message["names"], docs=message["docs"])
        if not bound:
            bind(message["actions"])
            bound = True
        try:
            r = await kernel.run(message["run"], message["timeout"])
            done = {"ok": r.ok, "text": r.text, "truthy": r.truthy, "media": r.media}
        except (SystemExit, KeyboardInterrupt) as e:
            done = {"ok": False, "text": f"error\n{type(e).__name__}: {e}", "truthy": None, "media": []}
        line.send({"done": True, **done, "digest": kernel.digest(100_000)})


if __name__ == "__main__":
    asyncio.run(main())
