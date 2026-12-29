# file: toolboxv2/mods/llama_lab/webapp/__init__.py
"""llama_lab web app (FastTB).

Behind nginx:
    tb workers start --app toolboxv2.mods.llama_lab.webapp:app

Standalone (local):
    from toolboxv2.mods.llama_lab.webapp import run
    run(host="0.0.0.0", port=8000)
"""

from .app import app                     # FastTB instance

__all__ = ["app", "run"]


def run(host: str = "0.0.0.0", port: int = 8000):
    app.serve(host=host, port=port)
