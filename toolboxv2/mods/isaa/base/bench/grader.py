"""Prueft den Endzustand einer Arbeitskopie in einer frischen Sandbox. Kein LLM (Specs v2 §4)."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

from toolboxv2.mods.isaa.base.bench import paths, sandbox, start
from toolboxv2.mods.isaa.base.bench.bench_grade import RESULT
from toolboxv2.mods.isaa.base.bench.core import CheckResult, Task
from toolboxv2.tb_core.lang import T

LIMIT = 1800        # Sekunden fuer alle Checks zusammen; jeder Check hat dazu sein eigenes Limit


class GraderError(RuntimeError):
    """Der Grader selbst ist ausgefallen: nicht bewertet, das sagt nichts ueber den Agenten (G16)."""


def grade(task: Task, work: Path, kind: str, key: str, session: dict | None = None) -> list[CheckResult]:
    """session: Antwort und Anfragen des Agenten. Nur Checks von Aufgaben mit `tools: web` bekommen sie (G68)."""
    tools = sandbox.new_work_dir(key)
    try:
        tools.chmod(0o755)
        for f in (paths.PKG / "bench_grade.py", task.path / "checks.py"):
            shutil.copyfile(f, tools / f.name)
        if task.tools == "web":
            (tools / "session.json").write_text(json.dumps(session or {"answer": "", "requests": []}), encoding="utf-8")
        start.restore(task.origin, work, task.restore)
        start.add_git(task.origin, work)
        box = sandbox.open_box(kind, key, work, LIMIT, tools)
        try:
            r = box.run(["{grader}/bench_grade.py"], LIMIT)
        finally:
            box.close()
    except (OSError, ValueError, subprocess.TimeoutExpired) as e:
        raise GraderError(f"{type(e).__name__}: {e}") from e
    finally:
        shutil.rmtree(tools, ignore_errors=True)
    line = next((z for z in reversed(r.stdout.splitlines()) if z.startswith(RESULT)), None)
    if line is None:
        raise GraderError(T("Der Grader brach ab (Exit {0}): {1}", r.returncode, r.stdout.strip()[-1200:]))
    found = json.loads(line[len(RESULT):])
    if differ := sorted(set(found) ^ {c.id for c in task.checks}):
        raise GraderError(T("Diese Checks stehen nicht in beiden, task.yaml und checks.py: {0}", ", ".join(differ)))
    return [CheckResult(c.id, points=c.points, required=c.required, title=c.title, title_en=c.title_en, **found[c.id])
            for c in task.checks]
