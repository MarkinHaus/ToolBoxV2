"""
Befehle des Bench. Ohne Unterbefehl: Menue.

    python -m toolboxv2.mods.isaa.base.bench run|multirun|retry|ui|dashboard|validate|new|list
"""
from __future__ import annotations

import argparse
import asyncio
import glob
import os
import re
import shlex
import shutil
import uuid
from pathlib import Path

from toolboxv2.mods.isaa.base.bench import paths, sandbox
from toolboxv2.mods.isaa.base.bench.core import PROMPTS
from toolboxv2.tb_core.lang import T


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bench", description=T("Agenten lösen echte Entwicklungsschritte der ToolBox"))
    sub = parser.add_subparsers(dest="command")

    def add(name, fn, help_):
        p = sub.add_parser(name, help=help_)
        p.set_defaults(fn=fn)
        return p

    def common(p):
        p.add_argument("--task-dir", default=str(paths.PKG_TASKS), help=T("Ordner mit Aufgaben, sonst die mitgelieferten"))
        p.add_argument("--task", action="append", metavar="ID", help=T("nur diese Aufgabe, mehrfach möglich"))
        p.add_argument("--sandbox", choices=sandbox.KINDS, default="docker",
                       help=T("docker: isoliert. local: ohne Schutz, der Agent hat deine Rechte"))

    def prompt(p, *more):
        p.add_argument("--prompt", choices=(*PROMPTS, *more), default="good",
                       help=T("good: ausführlicher Auftrag. poor: hastig hingeschrieben, dieselben Checks"))

    p = add("run", cmd_run, T("Ein Modell messen"))
    common(p)
    p.add_argument("--timeout", type=float, help=T("Sekunden je Aufgabe, statt des Zeitlimits der Aufgabe"))
    prompt(p)
    p.add_argument("--model", required=True, help=T("Modell wie im Router, z.B. {0}", "openrouter/google/gemini-2.5-flash"))
    p.add_argument("--model-id", help=T("Name im Bericht"))
    p.add_argument("--adapter", default="stream", help=T("stream, page, pi, hermes oder aus harness.yaml"))
    p.add_argument("--output", "-o")

    p = add("multirun", cmd_multirun, T("Mehrere Modelle vergleichen"))
    p.add_argument("models", nargs="+", help=T("name=modell"))
    common(p)
    p.add_argument("--timeout", type=float, help=T("Sekunden je Aufgabe, statt des Zeitlimits der Aufgabe"))
    prompt(p, "both")
    p.add_argument("--adapter", default="stream", help=T("einer oder mehrere, mit Komma"))
    p.add_argument("--output-dir", default="reports")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--no-skip", action="store_true", help=T("vorhandene Berichte neu messen"))
    p.add_argument("--dashboard", "-d", default="dashboard.html")
    p.add_argument("--title", default="")

    p = add("retry", cmd_retry, T("Fehlende Aufgaben eines Laufs nachholen, Fertiges bleibt"))
    p.add_argument("run", nargs="?", help=T("Name des Laufs, sonst der letzte, in dem etwas fehlt"))

    p = add("ui", cmd_ui, T("Web-UI, nur auf diesem Rechner erreichbar"))
    p.add_argument("--port", type=int, default=8791)

    p = add("dashboard", cmd_dashboard, T("HTML-Bericht aus JSON-Berichten"))
    p.add_argument("files", nargs="+")
    p.add_argument("--output", "-o", default="dashboard.html")
    p.add_argument("--title", "-t", default="")

    common(add("validate", cmd_validate, T("Aufgaben ohne Modell prüfen, Exit 1 bei Fehlern")))

    p = add("new", cmd_new, T("Eigene Aufgabe aus einer lauffähigen Vorlage anlegen"))
    p.add_argument("id", help=T("Name der Aufgabe, zugleich ihr Ordner"))
    p.add_argument("--task-dir", help=T("Ordner mit Aufgaben, sonst deine eigenen"))
    p.add_argument("--vfs", action="store_true", help=T("ohne Shell, der Agent hat nur die VFS-Werkzeuge"))
    p.add_argument("--commit", help=T("auf einem Stand der ToolBox arbeiten statt im Ordner files/, z.B. {0}", "HEAD"))

    p = add("list", cmd_list, T("Aufgaben, Checks und Adapter"))
    p.add_argument("--task-dir", default=str(paths.PKG_TASKS))
    return parser


# -- Befehle: async, Rueckgabe = Exit-Code -------------------------------------

async def cmd_run(a) -> int:
    from toolboxv2.mods.isaa.base.bench.multirun import deliver, print_event
    from toolboxv2.mods.isaa.base.bench.runs import DONE, RunManager, safe_name
    mid = a.model_id or a.model
    output = Path(a.output or f"report_{safe_name(mid)}.json")
    manager = RunManager()
    run_id = manager.create({mid: a.model}, [a.adapter], a.task_dir, a.task, a.timeout, a.sandbox, [a.prompt],
                            lambda label: output)
    print(f"  Sandbox: {a.sandbox} ({T(sandbox.LABELS[a.sandbox])})", flush=True)
    run = manager.wait(run_id, print_event)
    if run["jobs"][0]["status"] == DONE:
        _summary(manager, run)
    deliver(manager, run)
    return 0 if run["jobs"][0]["status"] == DONE else 1


async def cmd_retry(a) -> int:
    from toolboxv2.mods.isaa.base.bench.multirun import deliver, print_event
    from toolboxv2.mods.isaa.base.bench.runs import RUNNING, WAITING, RunManager
    manager = RunManager()
    run_id = a.run or next((r["id"] for r in manager.list() if r["missing"] and r["status"] not in (WAITING, RUNNING)), None)
    if run_id is None:
        raise ValueError(T("Kein Lauf, in dem etwas fehlt"))
    print("  " + T("Lauf {0}, wird nachgeholt: {1}", run_id, manager.retry(run_id)), flush=True)
    run = manager.wait(run_id, print_event)
    _summary(manager, run)
    deliver(manager, run)
    return 1 if run["missing"] else 0


def _summary(manager, run: dict) -> None:
    from toolboxv2.mods.isaa.base.bench.core import Report
    for j in run["jobs"]:
        src = manager.run_dir(run["id"]) / "jobs" / j["job_id"] / "report.json"
        if src.exists():
            _print_report(Report.load(src), j)


def _print_report(rep, job: dict) -> None:
    print(f"\n  [{job['model_id']}] " + T("{0} von {1} bestanden, Score {2}", rep.tasks_passed, len(rep.graded), f"{rep.total:.0f}"))
    for r in rep.results:
        for c in r.checks:
            if not c.passed:
                print(f"    ✗ {r.task_id} · {c.title}: " + T("erwartet {0}, war {1}", c.expected[:150] or "–", c.got[:300]))
        if r.grader_error:
            print("    ? " + T("{0} nicht bewertet, zählt nicht: {1}", r.task_id, r.grader_error[:400]))
    if rep.metadata.get("aborted"):
        print("  " + T("ABGEBROCHEN: {0}", rep.metadata["abort_reason"]))
    if job.get("out"):
        print("  " + T("Bericht: {0}", job["out"]))


async def cmd_multirun(a) -> int:
    from toolboxv2.mods.isaa.base.bench.multirun import aggregate_dashboard, multi_benchmark
    models = {}
    for m in a.models:
        name, _, model = m.partition("=")
        if not model:
            raise ValueError(T("{0}: erwartet wird name=modell", m))
        models[name] = model
    reports = multi_benchmark(models, a.task_dir, a.output_dir, a.task, a.timeout,
                              [x.strip() for x in a.adapter.split(",")], a.sandbox, a.workers, not a.no_skip,
                              PROMPTS if a.prompt == "both" else [a.prompt])
    aggregate_dashboard(reports, a.dashboard, a.title)
    return 0 if reports else 1


async def cmd_ui(a) -> int:
    from toolboxv2.mods.isaa.base.bench.webapp.app import serve
    serve(a.port)
    return 0


async def cmd_dashboard(a) -> int:
    from toolboxv2.mods.isaa.base.bench.multirun import aggregate_dashboard
    files = [f for pattern in a.files for f in (sorted(glob.glob(pattern)) or [pattern])]
    aggregate_dashboard(files, a.output, a.title)
    return 0


async def cmd_validate(a) -> int:
    from toolboxv2.mods.isaa.base.bench.loader import load_tasks
    from toolboxv2.mods.isaa.base.bench.validate import validate_task
    tasks = load_tasks(a.task_dir, a.task)
    sandbox.check(a.sandbox, tasks)
    if a.sandbox == "docker":
        await asyncio.to_thread(sandbox.ensure_image)
    key, bad = f"validate-{uuid.uuid4().hex[:8]}", 0
    slots = asyncio.Semaphore(max(1, min(3, (os.cpu_count() or 2) // 2)))

    async def one(task):
        async with slots:
            return await asyncio.to_thread(validate_task, task, a.sandbox, key)
    try:
        for job in [asyncio.ensure_future(one(t)) for t in tasks]:
            for ok, line in await job:
                bad += not ok
                print(f"  {'✓' if ok else '✗'} {line}", flush=True)
    finally:
        sandbox.sweep(key, a.sandbox)
    print("  " + (T("{0} Prüfungen mit falschem Ergebnis", bad) if bad else T("alle Aufgaben sind in Ordnung")))
    return 1 if bad else 0


async def cmd_new(a) -> int:
    from toolboxv2.mods.isaa.base.bench import start
    from toolboxv2.mods.isaa.base.bench.loader import load_task
    if not re.fullmatch(r"[\w-]+", a.id):
        raise ValueError(T("id {0} hat Sonderzeichen", a.id))
    folder = Path(a.task_dir or paths.own_tasks_dir()) / a.id
    if folder.exists():
        raise ValueError(T("{0} gibt es schon", folder))
    origin = [f"start: {start.resolve(a.commit)}"] if a.commit else []
    shutil.copytree(paths.PKG / "vorlage", folder, ignore=shutil.ignore_patterns("__pycache__"))
    if a.commit:
        shutil.rmtree(folder / "files")
    f = folder / "task.yaml"
    text = f.read_text(encoding="utf-8").replace("{id}", a.id)
    f.write_text(text.replace("{origin}", "\n".join([*origin, *(["tools: vfs"] if a.vfs else [])])), encoding="utf-8")
    load_task(folder)
    print("  " + T("Angelegt: {0}", folder) + "\n  " + T("Anpassen: task.yaml, checks.py, solution.py, wrong/") +
          "\n  " + T("Prüfen: {0}", f"python -m toolboxv2.mods.isaa.base.bench validate --task-dir \"{folder.parent}\" --task {a.id}"))
    return 0


async def cmd_list(a) -> int:
    from toolboxv2.mods.isaa.base.bench.adapters import adapter_names
    from toolboxv2.mods.isaa.base.bench.loader import load_tasks
    from toolboxv2.tb_core.lang import language
    en = language() == "en"
    print(f"  Adapter: {', '.join(adapter_names())}")
    for t in load_tasks(a.task_dir):
        print(f"\n  {t.id} [{t.level}, {t.timeout / 60:.0f} min]  {en and t.title_en or t.title}")
        for c in t.checks:
            print(f"    {c.points:3d}  {en and c.title_en or c.title}" + (f"  ({T('Pflicht')})" if c.required else ""))
    return 0


# -- Menue ---------------------------------------------------------------------

def _ask(text: str, default: str = "") -> str:
    return input(f"  {text}{f' [{default}]' if default else ''}: ").strip() or default


def _menu() -> list[str] | None:
    entries = (T("Web-UI öffnen"), T("Ein Modell messen"), T("Modelle vergleichen"), T("Dashboard aus Berichten"),
               T("Aufgaben anzeigen"), T("Ende"))
    print("\n  bench\n" + "\n".join(f"  {i}. {x}" for i, x in enumerate(entries, 1)))
    c = _ask(T("Auswahl"), "1")
    if c == "1":
        return ["ui", "--port", _ask("Port", "8791")]
    if c == "2":
        return ["run", "--model", _ask(T("Modell wie im Router, z.B. {0}", "openrouter/google/gemini-2.5-flash")),
                "--adapter", _ask("Adapter", "stream"), "--sandbox", _ask("Sandbox (docker, local)", "docker")]
    if c == "3":
        return ["multirun", *shlex.split(_ask(T("name=modell, mit Leerzeichen getrennt"))),
                "--adapter", _ask(T("Adapter, mit Komma"), "stream"), "--sandbox", _ask("Sandbox (docker, local)", "docker")]
    if c == "4":
        return ["dashboard", *shlex.split(_ask(T("Berichte"), "reports/*.json"))]
    if c == "5":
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
        print("\n  " + T("Abgebrochen."))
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
    print("\n  " + T("Ende"))
    return 0
