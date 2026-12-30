"""Eigene Aufgaben: aus der Vorlage anlegen und die Anleitung dafuer, fuer Entwickler oder ein LLM (Specs v2 G32, G36)."""
from __future__ import annotations

import re
import shutil
from pathlib import Path

from toolboxv2.mods.isaa.base.bench import paths, start
from toolboxv2.mods.isaa.base.bench.loader import load_task
from toolboxv2.tb_core.lang import T, language

EXAMPLE = "meine-vfs-aufgabe"
TEMPLATE = paths.PKG / "vorlage"


def _task_yaml(task_id: str, origin: list[str]) -> str:
    text = (TEMPLATE / "task.yaml").read_text(encoding="utf-8").replace("{id}", task_id)
    return text.replace("{origin}\n", "".join(f"{x}\n" for x in origin))


def new_task(task_id: str, task_dir: str | Path | None = None, vfs: bool = False, commit: str | None = None) -> Path:
    """Legt eine Aufgabe an, die `validate` sofort besteht. Rueckgabe: ihr Ordner."""
    if not re.fullmatch(r"[\w-]+", task_id):
        raise ValueError(T("id {0} hat Sonderzeichen", task_id))
    folder = Path(task_dir or paths.own_tasks_dir()) / task_id
    if folder.exists():
        raise ValueError(T("{0} gibt es schon", folder))
    origin = [f"start: {start.resolve(commit)}"] if commit else []
    shutil.copytree(TEMPLATE, folder, ignore=shutil.ignore_patterns("__pycache__", *(["files"] if commit else [])))
    (folder / "task.yaml").write_text(_task_yaml(task_id, origin + (["tools: vfs"] if vfs else [])), encoding="utf-8")
    load_task(folder)
    return folder


def validate_command(task_dir: Path, task_id: str) -> str:
    return f'python -m toolboxv2.mods.isaa.base.bench validate --task-dir "{task_dir}" --task {task_id}'


def guide() -> str:
    """Alles, was man fuer eine neue Aufgabe wissen muss, ohne das Repo zu kennen. Das Beispiel ist die echte Vorlage."""
    d = paths.own_tasks_dir()
    text = (paths.PKG / f"aufgabe.{'en' if language() == 'en' else 'de'}.md").read_text(encoding="utf-8")
    out = [text.replace("{task_dir}", d.as_posix()).replace("{validate}", validate_command(d, "<id>"))]
    for f in sorted(p for p in TEMPLATE.rglob("*") if p.is_file() and "__pycache__" not in p.parts):
        body = _task_yaml(EXAMPLE, ["tools: vfs"]) if f.name == "task.yaml" else f.read_text(encoding="utf-8")
        out.append(f"`{EXAMPLE}/{f.relative_to(TEMPLATE).as_posix()}`\n\n```{ {'.py': 'python', '.yaml': 'yaml'}.get(f.suffix, '')}\n"
                   f"{body.rstrip()}\n```\n")
    return "\n".join(out)
