# file: toolboxv2/mods/Kurse/__init__.py
"""Kurse — Open-Mod: Aufgaben-Seiten für Coach & Teilnehmer.

Production (behind nginx):
    tb workers start --app toolboxv2.mods.Kurse:app

Standalone / dev:
    tb -c Kurse web --port 8080
"""

from toolboxv2 import get_app, Style

from .app import app                      # FastTB instance

Name = "Kurse"
version = "1.0.0"
tb = get_app(Name).tb

__all__ = ["app", "run", "web"]


def run(host: str = "0.0.0.0", port: int = 5010):
    app.serve(host=host, port=port, blocking=True)


@tb(name="web", mod_name=Name, version=version, helper="Run the Kurse web app")
async def web(app, host: str = "0.0.0.0", port: int = 5010):
    import asyncio
    print(Style.GREEN(f"  Kurse on http://{host}:{port}  (coach: /  ·  learner: /l/<cohort>)"))
    await asyncio.to_thread(run, host, port)
    return {"served": f"http://{host}:{port}"}
