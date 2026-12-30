"""`bench validate`: Aufgaben ohne Modell durchspielen, bevor sie Geld kosten (Specs v2 G19)."""
from __future__ import annotations

import json
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from toolboxv2.mods.isaa.base.bench import sandbox, start
from toolboxv2.mods.isaa.base.bench.core import Task, TaskResult
from toolboxv2.mods.isaa.base.bench.grader import GraderError, grade
from toolboxv2.tb_core.lang import T


def _run_script(script: Path, work: Path, kind: str, key: str) -> None:
    """solution.py oder wrong/*.py: tut in der Sandbox, was der Agent tun soll."""
    tools = sandbox.new_work_dir(key)
    try:
        tools.chmod(0o755)
        shutil.copyfile(script, tools / "script.py")
        box = sandbox.open_box(kind, key, work, 120, tools)
        try:
            r = box.run(["{grader}/script.py"], 120)
        finally:
            box.close()
    except subprocess.TimeoutExpired as e:
        raise ValueError(f"{script.name}: timeout 120 s") from e
    finally:
        shutil.rmtree(tools, ignore_errors=True)
    if r.returncode:
        raise ValueError(f"{script.name}: {r.stdout.strip()[-800:]}")


def _play(task: Task, patch: Path | None, kind: str, key: str) -> TaskResult:
    parent = sandbox.new_work_dir(key)
    r = TaskResult(task.id, task.level)
    try:
        start.checkout(task.origin, parent / "project")
        if patch and patch.suffix == ".py":
            _run_script(patch, parent / "project", kind, key)
        elif patch:
            start.apply(patch, parent / "project")
        said = patch.with_suffix(".json") if patch else None        # tools: web: was der Agent dabei gesendet und geantwortet haette
        r.checks = grade(task, parent / "project", kind, key, json.loads(said.read_text(encoding="utf-8")) if said and said.exists() else None)
    except (GraderError, ValueError) as e:
        r.grader_error = str(e)
    finally:
        shutil.rmtree(parent, ignore_errors=True)
    return r


def validate_task(task: Task, kind: str, key: str, workers: int = 3) -> list[tuple[bool, str]]:
    """[(ok, Zeile)]: Startzustand 0 Punkte, Musterloesung 100, jeder typische Fehler nicht bestanden."""
    cases = [(T("Startzustand"), None, lambda r: r.passed is False and r.score == 0),
             (T("Musterlösung"), next(p for x in ("patch", "py") if (p := task.path / f"solution.{x}").exists()), lambda r: r.passed and r.score == 1),
             *((f"wrong/{p.name}", p, lambda r: r.passed is False) for p in sorted((task.path / "wrong").iterdir() if (task.path / "wrong").is_dir() else ())
                if p.suffix in (".patch", ".py"))]
    start.prepare(task.origin)
    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(lambda c: _play(task, c[1], kind, key), cases))
    lines = []
    for (name, _, good), r in zip(cases, results):
        state = (T("nicht bewertet") if r.passed is None else T("bestanden") if r.passed else T("nicht bestanden"))
        line = f"{task.id} · {name}: {state}, {r.score * 100:.0f}"
        ok = not r.grader_error and bool(good(r))
        red = [f"{c.name}: {c.expected} → {c.got}" for c in r.checks if not c.passed]
        lines.append((ok, line if ok else "\n      ".join([line, r.grader_error or "", *red]).rstrip()))
    return lines
