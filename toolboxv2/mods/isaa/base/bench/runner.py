"""
Runner — executes tasks against a model callable, collects binary results.
Supports sync and async model functions, single and batch execution.
Circuit breaker on consecutive failures.
"""

from __future__ import annotations

import asyncio
import inspect
import time
from datetime import datetime
from typing import Callable

from toolboxv2.mods.isaa.base.bench.core import CheckResult, Report, Task, TaskContext, TaskResult
from toolboxv2.mods.isaa.base.bench.validators import create_validator


async def _call_model(model_fn: Callable, prompt: str, timeout: float) -> tuple[str, dict, str]:
    """Returns (response, info, error). Jede Ausnahme ist ein technischer Fehler, nie eine Antwort."""
    try:
        result = model_fn(prompt)
        if inspect.isawaitable(result):
            result = await asyncio.wait_for(result, timeout=timeout)
    except asyncio.TimeoutError:
        return "", {}, f"timeout after {timeout}s"
    except Exception as e:
        return "", {}, f"{type(e).__name__}: {e}"

    resp, info = result if isinstance(result, tuple) and len(result) == 2 else (result, {})
    return (resp if isinstance(resp, str) else str(resp)), (info or {}), ""


def _build_prompt(task: Task) -> str:
    """Build the final prompt string, injecting [media:path] for attachments."""
    prompt = task.prompt
    for att in task.attachments:
        prompt += f"\n[media:{att.path}]"
    return prompt


async def run_task(
    task: Task,
    model_fn: Callable,
    timeout: float = 120.0,
) -> TaskResult:
    """Run a single task and evaluate all checks."""
    prompt = _build_prompt(task)
    t0 = time.perf_counter()
    response, info, error = await _call_model(model_fn, prompt, timeout)
    elapsed = time.perf_counter() - t0
    result = TaskResult(
        task_id=task.id,
        complexity=task.complexity,
        tags=task.tags,
        prompt=prompt,
        response=f"Error: {error}" if error else response,
        error=error,
        ground_truth=task.ground_truth or "",
        latency_ms=int(elapsed * 1000),
        tokens_in=int(info.get("tokens_in") or 0),
        tokens_out=int(info.get("tokens_out") or 0),
        cost=info.get("total_cost"),
        tool_calls=info.get("tool_calls", []),
        working_history=info.get("working_history", []),
    )
    if error:  # kein Check, kein Judge: ein totes Modell sammelt sonst Punkte ueber `not_contains`
        return result

    ctx = TaskContext(
        task=task,
        prompt=prompt,
        response=response,
        attachments=task.attachments,
        tool_calls=result.tool_calls,
        execution_time=elapsed,
        token_usage={"in": result.tokens_in, "out": result.tokens_out},
        sandbox_state=info.get("sandbox_state"),
    )
    for check in task.checks:
        try:
            result.checks.append(await create_validator({"type": check.type, **check.params}).validate(ctx))
        except Exception as e:
            result.checks.append(CheckResult(check.type, False, f"validator crash: {type(e).__name__}: {e}"))
    return result


async def run_tasks(
    tasks: list[Task],
    model_fn: Callable,
    model_id: str = "unknown",
    suite_id: str = "default",
    mode: str = "standard",
    timeout: float = 120.0,
    max_consecutive_errors: int = 5,
    batch_size: int = 1,
    on_progress: Callable | None = None,
) -> Report:
    """Run a list of tasks sequentially (or in batches) with circuit breaker.

    Args:
        on_progress: Optional callback(done, total, task_id, passed, result).
                     Called after each completed task for live progress.
    """
    report = Report(
        model_id=model_id,
        suite_id=suite_id,
        mode=mode,
        timestamp=datetime.now(),
    )
    total_start = time.perf_counter()
    consecutive_errors = 0
    batch_size = max(1, batch_size)

    for i in range(0, len(tasks), batch_size):
        for result in await asyncio.gather(*(run_task(t, model_fn, timeout) for t in tasks[i:i + batch_size])):
            report.results.append(result)
            report.total_tokens_in += result.tokens_in
            report.total_tokens_out += result.tokens_out
            if result.cost is not None:
                report.total_cost = (report.total_cost or 0.0) + float(result.cost)
            consecutive_errors = consecutive_errors + 1 if result.error else 0
            (on_progress or _print_progress)(len(report.results), len(tasks), result.task_id,
                                             result.score == 1.0, result)
        if consecutive_errors >= max_consecutive_errors:
            report.metadata["aborted"] = True
            report.metadata["abort_reason"] = f"{consecutive_errors} technische Fehler in Folge"
            break

    report.total_time_s = time.perf_counter() - total_start
    return report


def _print_progress(done: int, total: int, task_id: str, passed: bool, result: TaskResult):
    icon = "!" if result.error else "✓" if passed else "✗" if result.score == 0.0 else "◐"
    print(f"  [{done}/{total}] {icon} {task_id:30s} {result.score * 100:5.1f}% {result.latency_ms:5d}ms"
          + (f"  {result.error[:120]}" if result.error else "")
          + (f"  ({result.open_checks} offen)" if result.open_checks else ""), flush=True)


def run_tasks_sync(
    tasks: list[Task],
    model_fn: Callable,
    **kwargs,
) -> Report:
    """Sync wrapper for run_tasks."""
    return asyncio.run(run_tasks(tasks, model_fn, **kwargs))
