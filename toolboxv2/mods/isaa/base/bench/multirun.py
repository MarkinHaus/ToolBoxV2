"""
Mehrere Modelle vergleichen, aus Python:

    from toolboxv2.mods.isaa.base.bench.multirun import aggregate_dashboard, multi_benchmark

    reports = multi_benchmark(
        models={"gemini-flash": "openrouter/google/gemini-2.5-flash", "haiku": "openrouter/anthropic/claude-haiku-4.5"},
        output_dir="reports/", adapters=["stream", "page"])
    aggregate_dashboard(reports, "comparison.html")

Jeder Auftrag laeuft im eigenen Prozess (runs.py) und erscheint auch in der Web-UI.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from toolboxv2.mods.isaa.base.bench import paths
from toolboxv2.mods.isaa.base.bench.core import BEHAVIORS, with_round
from toolboxv2.mods.isaa.base.bench.runs import DONE, RunManager, job_label, retry_command, safe_name
from toolboxv2.tb_core.lang import N_, T

STOPS = {"timeout": N_("Zeitlimit erreicht"), "steps": N_("Schritt-Grenze erreicht"), "empty": N_("leere Schlussantwort")}


def print_event(job: dict, ev: dict) -> None:
    who = f"[{job['model_id']}]"
    if ev["type"] == "prepare":
        print(f"  {who} {ev['text']}", flush=True)
    elif ev["type"] == "task":
        icon = {True: "✓", False: "✗", None: "?"}[ev["passed"]] if not ev["error"] or ev["passed"] is None else "!"
        note = "  ".join(filter(None, [T("schon fertig") if ev.get("kept") else "", T(STOPS[ev["stop"]]) if ev["stop"] else "",
                                       T(BEHAVIORS[b]) if (b := ev.get("behavior")) else "", ev["error"][:160]]))
        name = with_round(ev["task_id"], ev.get("round", 1), ev.get("rounds", 1))
        points = "–" if ev.get("behavior") else f"{ev['score'] * 100:.0f}"
        print(f"  {who} [{ev['done']}/{ev['total']}] {icon} {name:22s} {points:>3s}  "
              f"{ev['latency_ms'] / 60000:5.1f} min  {note}".rstrip(), flush=True)


def multi_benchmark(models: dict[str, str], task_dir: str | Path = paths.PKG_TASKS, output_dir: str | Path = "reports",
                    only: list[str] | None = None, timeout: float | None = None, adapters: list[str] | None = None,
                    kind: str = "docker", max_workers: int = 3, skip_existing: bool = True,
                    prompts: tuple[str, ...] | list[str] = ("good",), parallel: bool | None = None, repeat: int = 1) -> list[Path]:
    """Returns: Pfade der Berichte in `output_dir`. `skip_existing`: vorhandene Berichte nicht neu messen.
    max_workers: Modelle gleichzeitig. parallel: Aufgaben eines Modells gleichzeitig, siehe runs.task_slots.
    repeat: so oft jede Aufgabe; der Bericht zeigt Mittel und Spanne."""
    output_dir, adapters = Path(output_dir), adapters or ["stream"]

    def target(mid: str, adapter: str, prompt: str) -> Path:
        return output_dir / f"{safe_name(job_label(mid, adapter, adapters, prompt))}.json"

    names = [target(m, a, p) for m in models for a in adapters for p in prompts]
    if len(set(names)) < len(names):
        raise ValueError(T("Zwei Modelle ergeben denselben Dateinamen: {0}", ", ".join(n.name for n in names)))
    done = [p for p in names if skip_existing and p.exists()]
    for p in done:
        print("  " + T("{0} gibt es schon, wird nicht neu gemessen", p))
    todo = {m: s for m, s in models.items() if any(target(m, a, p) not in done for a in adapters for p in prompts)}
    if not todo:
        return done

    manager = RunManager(max_workers=max_workers)
    run_id = manager.create(todo, adapters, task_dir, only, timeout, kind, prompts,
                            lambda label: None if (p := output_dir / f"{safe_name(label)}.json") in done else p, parallel, repeat)
    print("  " + T("Lauf {0}: {1} Modelle × {2} Adapter", run_id, len(todo), len(adapters)))
    run = manager.wait(run_id, print_event)
    return done + deliver(manager, run)


def deliver(manager: RunManager, run: dict) -> list[Path]:
    """Berichte eines Laufs dorthin kopieren, wo sie bestellt wurden. Fehlt etwas, steht da, wie man es nachholt."""
    out = []
    for j in run["jobs"]:
        src, dst = manager.run_dir(run["id"]) / "jobs" / j["job_id"] / "report.json", Path(j.get("out") or "")
        if j["status"] != DONE:
            print(f"  ✗ {j['model_id']}: {j['error']}")
        # ein gescheiterter Auftrag ueberschreibt keinen vorhandenen Bericht
        if j.get("out") and src.exists() and (j["status"] == DONE or not dst.exists()):
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
            out.append(dst)
    if run["missing"]:
        print("  " + T("Fehlende Aufgaben: {0} (nicht gelaufen, technischer Fehler oder nicht bewertet). Nachholen: {1}",
                       run["missing"], retry_command(run["id"])))
    return out


def aggregate_dashboard(report_paths, output: str | Path = "dashboard.html", title: str = ""):
    from toolboxv2.mods.isaa.base.bench.dashboard import Dashboard
    reports = [json.loads(Path(p).read_text(encoding="utf-8")) for p in report_paths]
    if reports:
        Dashboard.save(reports, output, title)
        print("  " + T("Dashboard: {0} ({1} Berichte)", output, len(reports)))
