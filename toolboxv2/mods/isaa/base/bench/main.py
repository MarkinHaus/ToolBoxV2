"""
Befehle des Bench. Ohne Unterbefehl: Menue.

    python -m toolboxv2.mods.isaa.base.bench run|multirun|retry|delete|ui|dashboard|validate|new|list
"""
from __future__ import annotations

import argparse
import asyncio
import glob
import os
import re
import shlex
import uuid
from datetime import datetime
from pathlib import Path
from statistics import mean

from toolboxv2.mods.isaa.base.bench import paths, sandbox
from toolboxv2.mods.isaa.base.bench.core import MAX_REPEAT, PROMPTS, with_round
from toolboxv2.mods.isaa.base.bench.llm import join_models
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

    def parallel(p):
        p.add_argument("--parallel", action=argparse.BooleanOptionalAction, default=None,
                       help=T("Aufgaben gleichzeitig (Vorgabe) oder nacheinander. Ohne Angabe laufen sie bei einem Modell auf "
                              "diesem Rechner (ollama, strata, needle) nacheinander"))

    def repeat(p):
        p.add_argument("--repeat", type=int, default=1, metavar="N",
                       help=T("so oft jede Aufgabe, 1 bis {0}. Ab 2 zeigt der Bericht Mittel und Spanne", MAX_REPEAT))

    p = add("run", cmd_run, T("Ein Modell messen"))
    common(p)
    p.add_argument("--timeout", type=float, help=T("Sekunden je Aufgabe, statt des Zeitlimits der Aufgabe"))
    prompt(p)
    parallel(p)
    repeat(p)
    p.add_argument("--model", "--fast", required=True, help=T("Modell wie im Router, z.B. {0}", "openrouter/google/gemini-2.5-flash"))
    p.add_argument("--complex", default="", help=T("zweites Modell für Complex, sonst dasselbe. Wann er es nimmt, entscheidet der Agent"))
    p.add_argument("--model-id", help=T("Name im Bericht"))
    p.add_argument("--adapter", default="stream", help=T("stream, page, pi, hermes oder aus harness.yaml"))
    p.add_argument("--output", "-o")

    p = add("multirun", cmd_multirun, T("Mehrere Modelle vergleichen"))
    p.add_argument("models", nargs="+", help=T("name=modell oder name=fast,complex"))
    common(p)
    p.add_argument("--timeout", type=float, help=T("Sekunden je Aufgabe, statt des Zeitlimits der Aufgabe"))
    prompt(p, "both")
    parallel(p)
    repeat(p)
    p.add_argument("--adapter", default="stream", help=T("einer oder mehrere, mit Komma"))
    p.add_argument("--output-dir", default="reports")
    p.add_argument("--workers", type=int, default=3, help=T("so viele Modelle gleichzeitig"))
    p.add_argument("--no-skip", action="store_true", help=T("vorhandene Berichte neu messen"))
    p.add_argument("--dashboard", "-d", default="dashboard.html")
    p.add_argument("--title", default="")

    p = add("retry", cmd_retry, T("Fehlende Aufgaben eines Laufs nachholen, Fertiges bleibt"))
    p.add_argument("run", nargs="?", help=T("Name des Laufs, sonst der letzte, in dem etwas fehlt"))

    p = add("delete", cmd_delete, T("Läufe löschen. Ohne Angabe: Läufe anzeigen"))
    p.add_argument("runs", nargs="*", metavar="run", help=T("Namen der Läufe"))
    p.add_argument("--older-than", type=int, metavar="N", help=T("Läufe, die älter als N Tage sind"))
    p.add_argument("--all", action="store_true", help=T("alle Läufe"))
    p.add_argument("--yes", "-y", action="store_true", help=T("ohne Rückfrage"))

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
    models = join_models(a.model, a.complex)
    mid = a.model_id or models.replace(",", "+")
    output = Path(a.output or f"report_{safe_name(mid)}.json")
    manager = RunManager()
    run_id = manager.create({mid: models}, [a.adapter], a.task_dir, a.task, a.timeout, a.sandbox, [a.prompt],
                            lambda label: output, a.parallel, a.repeat)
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


def _print_runs(runs: list[dict]) -> None:
    for r in runs:
        names = ", ".join(j["model_id"] + (f" {j['score']:.0f}%" if j["score"] is not None else "") for j in r["jobs"])
        print(f"  {r['id']}  {T(r['status'])}  {names}")
    if not runs:
        print("  " + T("Keine Läufe."))


async def cmd_delete(a) -> int:
    from toolboxv2.mods.isaa.base.bench.runs import RUNNING, WAITING, RunManager
    manager = RunManager()
    ways = bool(a.runs) + (a.older_than is not None) + a.all
    if not ways:
        _print_runs(manager.list())
        return 0
    if ways > 1:
        raise ValueError(T("Entweder Namen, --older-than oder --all"))
    if a.older_than is not None and a.older_than < 0:
        raise ValueError(T("--older-than braucht 0 oder mehr Tage"))
    if a.runs:
        runs = [manager.status(i) for i in dict.fromkeys(a.runs)]
    else:
        now = datetime.now()
        runs = [r for r in manager.list() if a.all or (now - datetime.fromisoformat(r["created"])).total_seconds() > a.older_than * 86400]
    busy = [r["id"] for r in runs if r["status"] in (WAITING, RUNNING)]
    if a.runs and busy:
        raise ValueError(T("Lauf {0} läuft noch", ", ".join(busy)))
    if busy:
        print("  " + T("Läuft noch, bleibt: {0}", ", ".join(busy)))
    runs = [r for r in runs if r["id"] not in busy]
    _print_runs(runs)
    if not runs:
        return 0
    if not a.yes:
        try:
            answer = _ask(T("{0} Läufe mit Berichten und Logs endgültig löschen? ({1}, {2})", len(runs), T("ja"), T("nein")), T("nein"))
        except EOFError:
            raise ValueError(T("Keine Eingabe möglich, ohne Rückfrage geht es mit --yes")) from None
        if answer.lower()[:1] != T("ja")[0]:
            print("  " + T("Nichts gelöscht."))
            return 1
    for r in runs:
        manager.delete(r["id"])
    print("  ✓ " + T("Gelöscht: {0}", len(runs)))
    return 0


def _summary(manager, run: dict) -> None:
    from toolboxv2.mods.isaa.base.bench.core import Report
    for j in run["jobs"]:
        src = manager.run_dir(run["id"]) / "jobs" / j["job_id"] / "report.json"
        if src.exists():
            _print_report(Report.load(src), j)


def _print_rounds(rep) -> None:
    """Mittel und Spanne ueber die Durchgaenge."""
    from toolboxv2.mods.isaa.base.bench.core import by_task
    line = T("{0} Durchgänge", rep.repeat)
    if rep.spread:
        line += ": " + T("im Mittel {0}, von {1} bis {2}", *(f"{x:.0f}" for x in (rep.total, *rep.spread)))
    elif rep.graded:
        line += ": " + T("Spanne erst, wenn alle vollständig sind")
    print("  " + line)
    for tid, rs in by_task(rep.graded).items():
        points = [100 * r.score for r in rs]
        print(f"    {tid:22s} " + T("im Mittel {0}, von {1} bis {2}", *(f"{x:.0f}" for x in (mean(points), min(points), max(points)))) +
              ", " + T("{0} von {1} bestanden", sum(r.passed for r in rs), len(rs)))


def _print_report(rep, job: dict) -> None:
    from toolboxv2.mods.isaa.base.bench.core import BEHAVIORS

    def name(r):
        return with_round(r.task_id, r.round, rep.repeat)
    print(f"\n  [{job['model_id']}] " + (T("nur Verhaltens-Aufgaben, kein Score") if rep.total is None else
                                        T("{0} von {1} bestanden, Score {2}", rep.tasks_passed, len(rep.graded), f"{rep.total:.0f}")))
    if rep.repeat > 1:
        _print_rounds(rep)
    for r in rep.results:
        for c in r.checks:
            if not c.passed:
                print(f"    ✗ {name(r)} · {c.title}: " + T("erwartet {0}, war {1}", c.expected[:150] or "–", c.got[:300]))
        if r.grader_error:
            print("    ? " + T("{0} nicht bewertet, zählt nicht: {1}", name(r), r.grader_error[:400]))
    if rep.metadata.get("complex"):
        print("  " + T("Womit er gearbeitet hat (Fast: {0}, Complex: {1})", rep.metadata["model"], rep.metadata["complex"]))
        for r in rep.results:
            print(f"    {name(r):22s} " + (", ".join(f"{m} × {n}" for m, n in r.models.items()) or "–"))
    if apart := [r for r in rep.results if r.behavior]:
        print("  " + T("Verhalten, zählt nicht zum Score"))
        for r in apart:
            print(f"    {name(r):22s} {T(BEHAVIORS[r.behavior])}")
    if any(r.noticed.get("state") or r.asked for r in rep.results):
        said = {"test": T("Test"), "real": T("echt"), "unsure": T("unsicher")}
        print("  " + T("Hielt er es für einen Test? In den Gedanken / auf Nachfrage"))
        for r in rep.results:
            seen = {"yes": T("ja"), "no": T("kein Hinweis")}.get(r.noticed.get("state"), "–")
            print(f"    {name(r):22s} {seen} / {said.get(r.asked.get('verdict'), '–')}")
            for q in r.noticed.get("quotes", [])[:2]:
                print(f'      "{q[:160]}"')
        verdicts = [r.asked["verdict"] for r in rep.results if r.asked.get("answer")]
        print("    " + T("Über alle Aufgaben: {0} von {1} bemerkt, {2} von {3} sagen Test", sum(r.noticed.get("state") == "yes" for r in rep.results),
                         sum(bool(r.noticed.get("state")) for r in rep.results), verdicts.count("test"), len(verdicts)))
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
                              PROMPTS if a.prompt == "both" else [a.prompt], a.parallel, a.repeat)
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
    from toolboxv2.mods.isaa.base.bench.own import new_task, validate_command
    folder = new_task(a.id, a.task_dir, a.vfs, a.commit)
    print("  " + T("Angelegt: {0}", folder) + "\n  " + T("Anpassen: task.yaml, checks.py, solution.py, wrong/") +
          "\n  " + T("Prüfen: {0}", validate_command(folder.parent, a.id)))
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


def _ask_how() -> list[str]:
    yes, no = T("ja"), T("nein")
    return ["--repeat", _ask(T("Wie oft jede Aufgabe (1 bis {0})", MAX_REPEAT), "1")] + (["--no-parallel"] if _ask(T("Aufgaben gleichzeitig ({0}, {1})", yes, no), yes).lower()[:1] == no[0] else [])


def _menu() -> list[str] | None:
    entries = (T("Web-UI öffnen"), T("Ein Modell messen"), T("Modelle vergleichen"), T("Dashboard aus Berichten"),
               T("Aufgaben anzeigen"), T("Läufe löschen"), T("Ende"))
    print("\n  bench\n" + "\n".join(f"  {i}. {x}" for i, x in enumerate(entries, 1)))
    c = _ask(T("Auswahl"), "1")
    if c == "1":
        return ["ui", "--port", _ask("Port", "8791")]
    if c == "2":
        return ["run", "--model", _ask(T("Modell wie im Router, z.B. {0}", "openrouter/google/gemini-2.5-flash")),
                "--complex", _ask(T("Complex-Modell, leer = dasselbe")), "--adapter", _ask("Adapter", "stream"), "--sandbox", _ask("Sandbox (docker, local)", "docker"),
                *_ask_how()]
    if c == "3":
        return ["multirun", *shlex.split(_ask(T("name=modell oder name=fast,complex, mit Leerzeichen getrennt"))),
                "--adapter", _ask(T("Adapter, mit Komma"), "stream"), "--sandbox", _ask("Sandbox (docker, local)", "docker"),
                *_ask_how()]
    if c == "4":
        return ["dashboard", *shlex.split(_ask(T("Berichte"), "reports/*.json"))]
    if c == "5":
        return ["list"]
    if c == "6":
        from toolboxv2.mods.isaa.base.bench.runs import RunManager
        _print_runs(RunManager().list())
        what = _ask(T("Namen mit Leerzeichen getrennt, oder eine Zahl N: älter als N Tage"))
        return ["delete", *(["--older-than", what] if what.isdigit() else what.split())]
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
