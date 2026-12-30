"""python -m toolboxv2.mods.isaa.base.bench [run|multirun|ui|…]"""
import os
import sys

if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="replace")  # Windows-Konsole kann ✓ evtl. nicht darstellen
    if sys.argv[1:2] == ["_job"]:  # _job <ordner> = der Auftrag, _job <ordner> <n> = eine Aufgabe daraus
        from toolboxv2.mods.isaa.base.bench.runs import run_job, run_one
        code = run_one(sys.argv[2], int(sys.argv[3])) if sys.argv[3:] else run_job(sys.argv[2])
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)  # Hintergrund-Threads des Agenten halten den Prozess sonst offen
    import asyncio

    from toolboxv2.mods.isaa.base.bench.main import main
    sys.exit(asyncio.run(main(sys.argv[1:])))
