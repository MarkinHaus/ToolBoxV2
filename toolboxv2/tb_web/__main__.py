"""python -m toolboxv2.tb_web web|bg <module>:<app> (specs.md §8)."""
import argparse
import importlib
import os
import sys
import threading

from . import bg

NOTHING_TO_DO = 3       # bg: the app has neither background() nor service()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="tb_web")
    p.add_argument("kind", choices=("web", "bg"))
    p.add_argument("app", help="<module>:<name of the FastTB app>")
    p.add_argument("--host")
    p.add_argument("--port", type=int)
    p.add_argument("--with-parent", action="store_true", help="end when stdin closes (tb workers)")
    a = p.parse_args(argv)
    sys.path.insert(0, os.getcwd())
    module, _, attr = a.app.partition(":")
    app = getattr(importlib.import_module(module), attr or "app")
    if a.kind == "bg":
        from . import _wire, runs, ws
        if not runs._registry:
            print(f"[tb_web] {a.app} has no background tasks", flush=True)
            return NOTHING_TO_DO
        ws.hub().install(_wire.app(app.app_instance))
        end = threading.Event()
        if a.with_parent:
            bg.end_with_parent(end.set)
        bg.serve(end)
        sys.stdout.flush()
        os._exit(0)             # a thread that still blocks (asyncio.to_thread) must not hold up the end
    from .settings import load
    http = load().http_worker
    if a.with_parent:
        bg.end_with_parent(app.close)
    app.serve(host=a.host or http.host, port=a.port or http.port, background=False, allow_specialist=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
