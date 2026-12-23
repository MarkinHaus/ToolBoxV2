"""`bench validate`: Aufgaben pruefen, bevor sie Geld kosten (Specs S26)."""
from __future__ import annotations

import asyncio
from pathlib import Path

from toolboxv2.mods.isaa.base.bench.core import TaskContext
from toolboxv2.mods.isaa.base.bench.loader import _load_yaml, is_suite, load_task, task_files
from toolboxv2.mods.isaa.base.bench.validators import _REGISTRY, create_validator

COMPLEXITY = ("tutorial", "extended", "phd")
# haengen nicht nur an der Antwort: an der Musterloesung nicht pruefbar
NOT_ON_TRUTH = ("judge", "judge_compare", "latency_lte", "file_exists")


def validate_dir(task_dir: str | Path) -> list[str]:
    """Liste der Fehler, leer = sauber."""
    errors, seen, suites = [], {}, []
    task_dir = Path(task_dir)
    for path in task_files(task_dir):
        try:
            d = _load_yaml(path)
        except Exception as e:
            errors.append(f"{path}: kein gueltiges YAML: {str(e).splitlines()[0]}")
            continue
        if is_suite(d):
            suites.append((path, d))
            continue
        if not isinstance(d, dict) or not d.get("id") or not d.get("prompt"):
            errors.append(f"{path}: 'id' und 'prompt' sind Pflicht")
            continue
        if d["id"] in seen:
            errors.append(f"{path}: ID '{d['id']}' gibt es schon in {seen[d['id']]}")
        seen[d["id"]] = path
        errors += [f"{path}: {e}" for e in _check_task(path, d)]
    for path, d in suites:
        errors += [f"{path}: Aufgabe '{t}' gibt es nicht" for t in d.get("tasks") or [] if t not in seen]
    if not seen and not errors:
        errors.append(f"{task_dir}: keine Aufgaben gefunden")
    return errors


def _check_task(path: Path, d: dict) -> list[str]:
    if d.get("complexity", "tutorial") not in COMPLEXITY:
        return [f"complexity '{d['complexity']}' gibt es nicht ({', '.join(COMPLEXITY)})"]
    checks = d.get("checks")
    if not isinstance(checks, list) or not checks:
        return ["keine Checks: die Aufgabe waere nicht bewertbar"]
    errors = []
    for c in checks:
        kind = c.get("type") if isinstance(c, dict) else None
        if kind not in _REGISTRY:
            errors.append(f"Check '{kind}' gibt es nicht")
            continue
        errors += [f"Check '{kind}' braucht '{p}'" for p in _REGISTRY[kind].required if c.get(p) is None]
    if errors:
        return errors
    task = load_task(path)
    errors += [f"Anhang fehlt: {a.path}" for a in task.attachments if "://" not in a.path and not Path(a.path).exists()]
    if task.ground_truth is not None:
        errors += asyncio.run(_check_truth(task))
    return errors


async def _check_truth(task) -> list[str]:
    ctx = TaskContext(task=task, prompt=task.prompt, response=str(task.ground_truth))
    errors = []
    for c in task.checks:
        if c.type in NOT_ON_TRUTH or _REGISTRY[c.type].needs_tools:
            continue
        r = await create_validator({"type": c.type, **c.params}).validate(ctx)
        if not r.passed:
            errors.append(f"ground_truth besteht den eigenen Check '{c.type}' nicht: {r.detail}")
    return errors
