"""
Befehle des Bench. Ohne Unterbefehl: Menue.

    python -m toolboxv2.mods.isaa.base.bench run|multirun|ui|calibrate|dashboard|review|judge|validate|prompt|list
"""

from __future__ import annotations

import argparse
import glob
import json
import shlex
from pathlib import Path

from toolboxv2.mods.isaa.base.bench import paths


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bench", description="LLM-Benchmark: nur bestanden / nicht bestanden")
    sub = parser.add_subparsers(dest="command")

    def add(name, fn, help_):
        p = sub.add_parser(name, help=help_)
        p.set_defaults(fn=fn)
        return p

    def common(p):
        p.add_argument("--task-dir", default=str(paths.PKG_TASKS))
        p.add_argument("--suite", default="", help="Suite-YAML")
        p.add_argument("--mode", default="standard")
        p.add_argument("--modalities", default="text", help="z.B. text,image")
        p.add_argument("--timeout", type=float, default=120.0, help="Sekunden je Aufgabe")

    p = add("run", cmd_run, "Ein Modell messen")
    common(p)
    p.add_argument("--model", required=True, help="Modell wie im Router, z.B. openrouter/google/gemini-2.5-flash")
    p.add_argument("--model-id", help="Name im Bericht")
    p.add_argument("--adapter", default="row", help="row, agent, stream, page, pi, hermes oder aus harness.yaml")
    p.add_argument("--output", "-o")

    p = add("multirun", cmd_multirun, "Mehrere Modelle vergleichen")
    p.add_argument("models", nargs="+", help="name=modell")
    common(p)
    p.add_argument("--adapter", default="row", help="einer oder mehrere, mit Komma")
    p.add_argument("--output-dir", default="reports")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--no-skip", action="store_true", help="vorhandene Berichte neu messen")
    p.add_argument("--dashboard", "-d", default="dashboard.html")
    p.add_argument("--title", default="Benchmark-Vergleich")

    p = add("ui", cmd_ui, "Web-UI, nur auf diesem Rechner erreichbar")
    p.add_argument("--port", type=int, default=8791)

    p = add("calibrate", cmd_calibrate, "Judge-Modell pruefen (Speed-Modell, wenn nichts angegeben)")
    p.add_argument("--task-dir", default=str(paths.PKG_TASKS / "calibration"))
    p.add_argument("--model", default=None)
    p.add_argument("--threshold", type=float, default=0.95)
    p.add_argument("--output", "-o", default=None)

    p = add("dashboard", cmd_dashboard, "HTML-Bericht aus JSON-Berichten")
    p.add_argument("files", nargs="+")
    p.add_argument("--output", "-o", default="dashboard.html")
    p.add_argument("--title", "-t", default="Benchmark-Vergleich")

    p = add("review", cmd_review, "Urteile aus dem Dashboard (reviews.json) in die Berichte uebernehmen")
    p.add_argument("reviews")
    p.add_argument("files", nargs="+")

    p = add("judge", cmd_judge, "Judge auf die offenen Checks in Berichten ansetzen, Exit 1 wenn etwas offen bleibt")
    p.add_argument("files", nargs="+")

    p = add("validate", cmd_validate, "Aufgaben pruefen, Exit 1 bei Fehlern")
    p.add_argument("--task-dir", required=True)

    p = add("prompt", cmd_prompt, "Prompt ausgeben: 1 = Task-Map (lokal), 2 = Fragen bauen (mit Websuche)")
    p.add_argument("nr", choices=["1", "2"])

    p = add("list", cmd_list, "Aufgaben, Checks und Adapter")
    p.add_argument("--task-dir", default=str(paths.PKG_TASKS))
    return parser


# -- Befehle: async, Rueckgabe = Exit-Code -------------------------------------

async def cmd_run(a) -> int:
    from toolboxv2.mods.isaa.base.bench.multirun import print_event
    from toolboxv2.mods.isaa.base.bench.runs import DONE, RunManager, safe_name
    import shutil
    mid = a.model_id or a.model
    output = Path(a.output or f"report_{safe_name(mid)}.json")
    manager = RunManager()
    run_id = manager.create({mid: a.model}, [a.adapter], a.task_dir, a.suite, a.modalities.split(","),
                            a.timeout, a.mode)
    job = manager.wait(run_id, print_event)["jobs"][0]
    src = manager.run_dir(run_id) / "jobs" / job["job_id"] / "report.json"
    if job["status"] != DONE:
        raise ValueError(job["error"])
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, output)
    rep = json.loads(src.read_text(encoding="utf-8"))
    print(f"\n  Score: {rep['total']:.1f} %" + (f"  VORLÄUFIG: {rep['open_checks']} Checks offen, in der Web-UI "
                                                "oder im Dashboard von Hand bewerten" if rep["provisional"] else ""))
    if rep["metadata"].get("aborted"):
        print(f"  ABGEBROCHEN: {rep['metadata']['abort_reason']}")
    for tag, score in sorted(rep["dimensions"].items()):
        print(f"    {tag}: {score:.1f} %")
    if rep["metadata"].get("skipped_tasks"):
        print(f"  Ausgelassen, vom Adapter nicht messbar: {', '.join(rep['metadata']['skipped_tasks'])}")
    print(f"  Bericht: {output}")
    return 0


async def cmd_multirun(a) -> int:
    from toolboxv2.mods.isaa.base.bench.multirun import aggregate_dashboard, multi_benchmark
    models = {}
    for m in a.models:
        name, _, model = m.partition("=")
        if not model:
            raise ValueError(f"'{m}': erwartet wird name=modell")
        models[name] = model
    reports = multi_benchmark(models, a.task_dir, a.output_dir, a.suite, a.mode, a.modalities.split(","), a.timeout,
                              [x.strip() for x in a.adapter.split(",")], a.workers, not a.no_skip)
    aggregate_dashboard(reports, a.dashboard, a.title)
    return 0 if reports else 1


async def cmd_ui(a) -> int:
    from toolboxv2.mods.isaa.base.bench.webapp.app import serve
    serve(a.port)
    return 0


async def cmd_calibrate(a) -> int:
    from toolboxv2.mods.isaa.base.bench.calibrator import calibrate
    from toolboxv2.mods.isaa.base.bench.loader import load_tasks_checked
    profile = await calibrate(load_tasks_checked(a.task_dir), a.model, a.threshold)
    if profile.unreachable:
        raise ValueError(f"Judge '{profile.model}' nicht erreichbar, nichts gespeichert: {profile.detail}")
    print(f"  Judge: {profile.model}")
    for level, acc in profile.accuracy.items():
        print(f"    {level}: {acc:.0%}")
    print("  DISQUALIFIZIERT: wird übersprungen, es urteilt das nächste Modell der Kette"
          if profile.disqualified else "  geeignet")
    print(f"  Profil: {paths.save_judge_profile(profile, a.output)}")
    return 0


async def cmd_dashboard(a) -> int:
    from toolboxv2.mods.isaa.base.bench.multirun import aggregate_dashboard
    files = [f for pattern in a.files for f in (sorted(glob.glob(pattern)) or [pattern])]
    aggregate_dashboard(files, a.output, a.title)
    return 0


async def cmd_review(a) -> int:
    from toolboxv2.mods.isaa.base.bench.review import apply_verdicts
    verdicts = json.loads(Path(a.reviews).read_text(encoding="utf-8"))
    print(f"  {apply_verdicts(a.files, verdicts)} Urteile übernommen")
    return 0


async def cmd_judge(a) -> int:
    from toolboxv2.mods.isaa.base.bench.review import judge_open
    s = await judge_open(a.files)
    print(f"  {s['done']} von {s['total']} offenen Checks entschieden" + (f" ({s['model']})" if s["model"] else ""))
    if s["error"]:
        print(f"  ✗ {s['error']}")
    return int(s["done"] < s["total"])


async def cmd_validate(a) -> int:
    import asyncio

    from toolboxv2.mods.isaa.base.bench.validate import validate_dir
    errors = await asyncio.to_thread(validate_dir, a.task_dir)
    print("\n".join(f"  ✗ {e}" for e in errors) or "  ✓ alle Aufgaben sind gültig")
    return 1 if errors else 0


async def cmd_prompt(a) -> int:
    name = {"1": "01_task_map.md", "2": "02_fragen_bauen.md"}[a.nr]
    print((paths.PKG / "prompts" / name).read_text(encoding="utf-8"))
    return 0


async def cmd_list(a) -> int:
    from toolboxv2.mods.isaa.base.bench.adapters import adapter_names
    from toolboxv2.mods.isaa.base.bench.loader import load_tasks_checked
    from toolboxv2.mods.isaa.base.bench.validators import list_validators
    print(f"  Adapter: {', '.join(adapter_names())}")
    print(f"  Checks: {', '.join(sorted(list_validators()))}")
    tasks = load_tasks_checked(a.task_dir)
    print(f"  Aufgaben ({len(tasks)}):")
    for t in tasks:
        print(f"    [{t.complexity:8s}] {t.id:30s} [{','.join(t.modality)}] {','.join(t.tags)}")
    return 0


# -- Menue ---------------------------------------------------------------------

def _ask(text: str, default: str = "") -> str:
    return input(f"  {text}{f' [{default}]' if default else ''}: ").strip() or default


def _menu() -> list[str] | None:
    print("\n  bench\n  1. Web-UI öffnen\n  2. Ein Modell messen\n  3. Modelle vergleichen\n  4. Judge kalibrieren"
          "\n  5. Dashboard aus Berichten\n  6. Aufgaben anzeigen\n  7. Ende")
    c = _ask("Auswahl", "1")
    tasks = str(paths.PKG_TASKS)
    if c == "1":
        return ["ui", "--port", _ask("Port", "8791")]
    if c == "2":
        return ["run", "--model", _ask("Modell (z.B. openrouter/google/gemini-2.5-flash)"),
                "--adapter", _ask("Adapter", "row"), "--task-dir", _ask("Aufgaben-Ordner", tasks)]
    if c == "3":
        return ["multirun", *shlex.split(_ask("name=modell, mit Leerzeichen getrennt")),
                "--adapter", _ask("Adapter, mit Komma", "row"), "--task-dir", _ask("Aufgaben-Ordner", tasks)]
    if c == "4":
        return ["calibrate"]
    if c == "5":
        return ["dashboard", *shlex.split(_ask("Berichte", "reports/*.json"))]
    if c == "6":
        return ["list"]
    return None


async def _dispatch(argv: list[str]) -> int:
    args = build_parser().parse_args(argv)
    try:
        return await args.fn(args)
    except (ValueError, OSError, KeyError) as e:  # Eingabe- und Dateifehler: Grund statt Traceback
        print(f"  ✗ {e.args[0] if isinstance(e, KeyError) else e}")
        return 1
    except KeyboardInterrupt:
        print("\n  Abgebrochen.")
        return 130


async def main(argv: list[str] | None = None) -> int:
    if argv:
        return await _dispatch(argv)
    try:
        while (choice := _menu()) is not None:
            try:
                await _dispatch(choice)
            except SystemExit:  # argparse: falsche Eingabe, Menue bleibt offen
                pass
    except (KeyboardInterrupt, EOFError):
        pass
    print("\n  Ende.")
    return 0
