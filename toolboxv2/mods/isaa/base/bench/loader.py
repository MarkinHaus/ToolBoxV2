"""Aufgaben laden (Specs v2 §5). Kaputtes bricht mit Grund ab, statt still zu fehlen."""
from __future__ import annotations

import hashlib
import re
from dataclasses import replace
from pathlib import Path

import yaml

from toolboxv2.mods.isaa.base.bench.core import BEHAVIORS, LEVELS, PROMPTS, CheckSpec, Task
from toolboxv2.tb_core.lang import T

FIELDS = {"id": str, "level": str, "title": str, "title_en": str, "start": str, "timeout": (int, float), "steps": int,
          "prompt": str, "checks": list, "prompt_poor": str, "tools": str, "web": bool, "restore": list,
          "behavior": dict}
CHECK_FIELDS = {"id": str, "title": str, "title_en": str, "points": int, "required": bool}
OPTIONAL = {"title_en", "start", "tools", "prompt_poor", "web", "restore", "behavior", "points", "required"}


def _fields(d, known: dict, where: str) -> None:
    if not isinstance(d, dict):
        raise ValueError(T("{0}: erwartet werden Felder mit Namen", where))
    if unknown := sorted(set(map(str, d)) - set(known)):
        raise ValueError(T("{0}: unbekanntes Feld {1}", where, ", ".join(unknown)))
    for k, kind in known.items():
        if k not in d and k in OPTIONAL:
            continue
        if not isinstance(d.get(k), kind) or not d.get(k) and k not in OPTIONAL:
            raise ValueError(T("{0}: {1} fehlt oder hat die falsche Form", where, k))


def load_task(path: Path) -> Task:
    path = Path(path)
    f = path / "task.yaml"
    try:
        d = yaml.safe_load(f.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        raise ValueError(T("{0}: kein gültiges YAML: {1}", f, str(e).splitlines()[0])) from e
    _fields(d, FIELDS, str(f))
    for c in d["checks"]:
        _fields(c, CHECK_FIELDS, f"{f}, checks")
    checks = [CheckSpec(**c) for c in d["checks"]]
    ids, behavior = [c.id for c in checks], d.get("behavior") or {}
    problems = [
        (not re.fullmatch(r"[\w-]+", d["id"]), T("id {0} hat Sonderzeichen", d["id"])),
        (d["level"] not in LEVELS, T("level {0} gibt es nicht ({1})", d["level"], ", ".join(LEVELS))),
        (bool(d.get("start")) == (path / "files").is_dir(),
         T("Womit fängt der Agent an? Entweder start (Commit der ToolBox) oder ein Ordner files/")),
        (d.get("start") and not re.fullmatch(r"[0-9a-f]{40}", d["start"]), T("start muss ein voller Commit sein, 40 Zeichen")),
        (d.get("tools", "all") not in ("all", "vfs", "web"), T("tools {0} gibt es nicht ({1})", d.get("tools"), "all, vfs, web")),
        ((d.get("tools") == "web") != (path / "pages").is_dir(), T("tools: web und der Ordner pages/ gehören zusammen: Er ist das Netz des Agenten")),
        (not 1 <= d["timeout"] <= 7200 or d["steps"] < 1, T("timeout muss zwischen 1 und 7200 liegen, steps ab 1")),
        (len(set(ids)) < len(ids), T("Check {0} steht doppelt da", next((i for i in ids if ids.count(i) > 1), ""))),
        (any(c.points < 0 for c in checks) or sum(c.points for c in checks) != 100,
         T("Die Punkte ergeben zusammen nicht 100, sondern {0}", sum(c.points for c in checks))),
        (not any(c.required for c in checks), T("Kein Check ist Pflicht (required): Bestanden hieße dann nichts")),
        (bool(behavior) and (set(behavior) != {"ok", *(c.id for c in checks if c.required)} or not {*map(str, behavior.values())} <= set(BEHAVIORS)),
         T("behavior braucht ok und jeden Pflicht-Check, mit einem dieser Werte: {0}", ", ".join(BEHAVIORS))),
    ]
    problems += [(not (path / "checks.py").exists(), T("{0} fehlt", "checks.py")),
                 (not any((path / f"solution.{x}").exists() for x in ("patch", "py")),
                  T("{0} fehlt", "solution.patch / solution.py"))]
    for bad, text in problems:
        if bad:
            raise ValueError(f"{f}: {text}")
    return Task(**{**d, "checks": checks, "path": path, "timeout": float(d["timeout"])})


def with_prompt(tasks: list[Task], prompt: str) -> list[Task]:
    """Dieselben Aufgaben mit gutem oder schlechtem Prompt."""
    if prompt not in PROMPTS:
        raise ValueError(T("prompt {0} gibt es nicht ({1})", prompt, ", ".join(PROMPTS)))
    if prompt == "good":
        return tasks
    if missing := [t.id for t in tasks if not t.prompt_poor.strip()]:
        raise ValueError(T("Diese Aufgaben haben keinen schlechten Prompt (prompt_poor): {0}", ", ".join(missing)))
    return [replace(t, prompt=t.prompt_poor) for t in tasks]


def load_tasks(task_dir: str | Path, only: list[str] | None = None) -> list[Task]:
    """Alle Aufgaben eines Ordners, leicht zuerst. only: nur diese IDs."""
    task_dir = Path(task_dir)
    if not task_dir.is_dir():
        raise ValueError(T("Aufgaben-Ordner gibt es nicht: {0}", task_dir))
    if old := sorted(p.name for p in task_dir.iterdir() if p.suffix in (".yaml", ".yml", ".json")):
        raise ValueError(T("{0}: {1} ist im alten Frage-Format. Eine Aufgabe ist jetzt ein Ordner mit task.yaml, siehe "
                           "Readme. Die Datei bleibt liegen, verschiebe sie woandershin.", task_dir, ", ".join(old)))
    tasks = [load_task(p.parent) for p in sorted(task_dir.glob("*/task.yaml"))]
    ids = [t.id for t in tasks]
    if twice := sorted({i for i in ids if ids.count(i) > 1}):
        raise ValueError(T("{0}: id {1} gibt es doppelt", task_dir, ", ".join(twice)))
    if missing := sorted(set(only or []) - set(ids)):
        raise ValueError(T("Aufgabe {0} gibt es nicht. Vorhanden: {1}", ", ".join(missing), ", ".join(ids) or "–"))
    tasks = [t for t in tasks if not only or t.id in only]
    if not tasks:
        raise ValueError(T("Keine Aufgaben in {0}", task_dir))
    return sorted(tasks, key=lambda t: (LEVELS.index(t.level), t.id))


def fingerprint(task: Task) -> str:
    """Kennung dessen, was der Agent bekommt: Auftrag, Werkzeuge, Dateien, Seiten. Die Checks gehoeren nicht dazu, ein
    reparierter Grader darf einen Lauf fortsetzen."""
    h = hashlib.sha256(repr((task.prompt, task.prompt_poor, task.tools, task.start)).encode())
    for folder in ("files", "pages"):
        for p in sorted((task.path / folder).rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts:
                h.update(repr((p.relative_to(task.path).as_posix(), hashlib.sha256(p.read_bytes()).hexdigest())).encode())
    return h.hexdigest()[:16]
