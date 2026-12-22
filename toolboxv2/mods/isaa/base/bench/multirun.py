"""
Mehrere Modelle vergleichen, aus Python:

    from toolboxv2.mods.isaa.base.bench.multirun import multi_benchmark, aggregate_dashboard

    paths = multi_benchmark(
        models={"gemini-flash": "openrouter/google/gemini-2.5-flash", "haiku": "openrouter/anthropic/claude-haiku-4.5"},
        task_dir="tasks/", output_dir="reports/", adapter_type=["row", "stream"])
    aggregate_dashboard(paths, "comparison.html")

Jeder Auftrag laeuft im eigenen Prozess (runs.py) und erscheint auch in der Web-UI.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from toolboxv2.mods.isaa.base.bench.runs import DONE, RunManager, safe_name


def print_event(job: dict, ev: dict) -> None:
    who = f"[{job['model_id']}]"
    if ev["type"] == "judge":
        print(f"  {who} Judge: " + (f"ok ({ev['model']})" if ev["ok"] else f"AUSGEFALLEN, Judge-Checks bleiben "
                                                                          f"offen: {ev['detail'][:300]}"), flush=True)
    elif ev["type"] == "task":
        icon = "!" if ev["error"] else "✓" if ev["score"] == 1 else "✗" if not ev["score"] else "◐"
        print(f"  {who} [{ev['done']}/{ev['total']}] {icon} {ev['task_id']:30s} {ev['score'] * 100:5.1f}% "
              f"{ev['latency_ms']:6d}ms  {ev['error'][:160]}" + (f"  {ev['open']} offen" if ev["open"] else ""),
              flush=True)


def multi_benchmark(models: dict[str, str], task_dir: str | Path, output_dir: str | Path = "reports",
                    suite_path: str | Path = "", mode: str = "standard", modalities: list[str] | None = None,
                    timeout: float = 120.0, adapter_type: str | list[str] = "row", max_workers: int | None = None,
                    skip_existing: bool = True) -> list[Path]:
    """Returns: Pfade der Berichte in `output_dir`. `skip_existing`: vorhandene Berichte nicht neu messen."""
    output_dir = Path(output_dir)
    adapters = [adapter_type] if isinstance(adapter_type, str) else list(adapter_type)

    def target(mid: str, adapter: str) -> Path:
        return output_dir / f"{safe_name(f'{mid}_{adapter}' if len(adapters) > 1 else mid)}.json"

    names = [target(m, a) for m in models for a in adapters]
    if len(set(names)) < len(names):
        raise ValueError(f"Zwei Modelle ergeben denselben Dateinamen: {[n.name for n in names]}")
    done = [p for p in names if skip_existing and p.exists()]
    for p in done:
        print(f"  [SKIP] {p} gibt es schon")
    todo = {m: s for m, s in models.items() if any(target(m, a) not in done for a in adapters)}
    if not todo:
        return done

    manager = RunManager(max_workers=max_workers or 3)
    run_id = manager.create(todo, adapters, task_dir, suite_path, modalities, timeout, mode)
    print(f"  Lauf {run_id}: {len(todo)} Modelle x {len(adapters)} Adapter")
    run = manager.wait(run_id, print_event)
    output_dir.mkdir(parents=True, exist_ok=True)
    out = list(done)
    for j in run["jobs"]:
        src = manager.run_dir(run_id) / "jobs" / j["job_id"] / "report.json"
        dst = output_dir / f"{safe_name(j['model_id'])}.json"
        if dst in done:
            continue
        if j["status"] != DONE:
            print(f"  [FEHLER] {j['model_id']}: {j['error']}")
        if src.exists():
            shutil.copyfile(src, dst)
            out.append(dst)
    return out


def aggregate_dashboard(report_paths, output: str | Path = "dashboard.html", title: str = "Benchmark-Vergleich"):
    from toolboxv2.mods.isaa.base.bench.dashboard import Dashboard
    reports = [json.loads(Path(p).read_text(encoding="utf-8")) for p in report_paths]
    if reports:
        Dashboard.save(reports, output, title)
        print(f"  Dashboard: {output} ({len(reports)} Berichte)")
