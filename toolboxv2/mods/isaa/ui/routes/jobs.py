"""
Scheduled agent jobs: list, create, pause, resume, fire, delete.

REST handlers run on other event loops than the JobScheduler, so every write is
handed to the scheduler's own loop. No OS autowake is installed from here.
"""
from __future__ import annotations

import asyncio
import threading
import time
from datetime import datetime, timezone

from toolboxv2.mods.isaa.extras.jobs.job_live_state import JobLiveStateReader
from toolboxv2.mods.isaa.extras.jobs.job_manager import JobDefinition, TriggerConfig

from .running import epoch

# how long a write waits for the scheduler loop before it counts as not serving
LOOP_TIMEOUT = 5.0

# field a trigger type needs, without which the job would never fire
_NEEDS = {
    "on_job_completed": "watch_job_id",
    "on_job_failed": "watch_job_id",
    "on_job_timeout": "watch_job_id",
    "on_file_changed": "watch_path",
}


def _scheduler_loop(scheduler):
    task = scheduler._tick_task
    if task is None or task.done():
        return None
    loop = task.get_loop()
    return loop if loop.is_running() else None


async def _on_loop(loop, fn):
    """Run fn() on `loop`. Returns (ran, result); ran is False when the loop did not take it."""
    if loop is asyncio.get_running_loop():
        return True, fn()
    claim = threading.Lock()  # fn runs once: either on the loop or not at all

    async def call():
        if claim.acquire(blocking=False):
            return fn()

    future = asyncio.wrap_future(asyncio.run_coroutine_threadsafe(call(), loop))
    done, _ = await asyncio.wait({future}, timeout=LOOP_TIMEOUT)
    if not done and claim.acquire(blocking=False):
        return False, None
    return True, await future


async def _write(scheduler, fn):
    """Creating, pausing and deleting persist even when the scheduler does not run."""
    loop = _scheduler_loop(scheduler)
    if loop is not None:
        ran, result = await _on_loop(loop, fn)
        if ran:
            return result
    return fn()


def _next_run_at(job) -> float | None:
    """Epoch of the next fire for time based triggers, following the trigger evaluators."""
    if job.status != "active":
        return None
    trigger, now = job.trigger, time.time()
    if trigger.trigger_type == "on_time":
        return epoch(trigger.at_datetime)
    if trigger.trigger_type == "on_interval" and trigger.interval_seconds:
        return max(now, job._last_fired_ts + trigger.interval_seconds)
    if trigger.trigger_type == "on_cron" and trigger.cron_expression:
        try:
            from croniter import croniter
        except ImportError:
            return None
        base = epoch(job.last_run_at)
        if base is None:
            base = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
        try:
            start = datetime.fromtimestamp(base, timezone.utc)
            return max(now, croniter(trigger.cron_expression, start).get_next(float))
        except (ValueError, KeyError):
            return None
    return None


def _live(entry) -> dict | None:
    if entry is None or entry.status != "running":
        return None
    return {
        "iteration": entry.iteration,
        "last_thought": entry.last_thought[-400:],
        "context_pct": round(entry.context_pct(), 1),
        "tool_calls": entry.tool_calls[-6:],
        "started_at": epoch(entry.started_at),
    }


def _text(body: dict, key: str) -> str:
    value = body.get(key)
    return value.strip() if isinstance(value, str) else ""


def _int(value, minimum: int) -> bool:
    return type(value) is int and value >= minimum


def _trigger(body: dict, scheduler) -> tuple[TriggerConfig | None, str]:
    """(trigger, "") or (None, error code)."""
    kind = _text(body, "trigger_type")
    if kind not in scheduler.trigger_registry.available_types():
        return None, "unknown_trigger_type"
    trigger = TriggerConfig(trigger_type=kind)
    if kind == "on_interval":
        if not _int(body.get("interval_seconds"), 1):
            return None, "invalid_interval"
        trigger.interval_seconds = body["interval_seconds"]
    elif kind == "on_cron":
        try:
            from croniter import croniter
        except ImportError:
            return None, "cron_unavailable"  # the evaluator would never fire
        expression = _text(body, "cron_expression")
        if not expression or not croniter.is_valid(expression):
            return None, "invalid_cron"
        trigger.cron_expression = expression
    elif kind == "on_time":
        at = _text(body, "at_datetime")
        when = epoch(at)
        if when is None:
            return None, "invalid_datetime"
        if when <= time.time():
            return None, "datetime_in_past"
        trigger.at_datetime = at
    elif kind in _NEEDS:
        key = _NEEDS[kind]
        value = _text(body, key)
        if not value or (key == "watch_job_id" and not scheduler.get_job(value)):
            return None, f"invalid_{key}"
        setattr(trigger, key, value)
    return trigger, ""


def register(app, ctx):
    isaa = ctx["isaa"]
    fired: set[asyncio.Task] = set()  # the loop keeps only weak references

    def scheduler():
        return getattr(isaa, "job_scheduler", None)

    no_scheduler = (503, {"error": "no_scheduler"})

    @app.get("/api/jobs")
    async def list_jobs():
        sch = scheduler()
        if sch is None:
            return []
        live = JobLiveStateReader(sch.jobs_file.with_suffix(".live.json")).read()
        items = []
        for job in sch.list_jobs():
            state = _live(live.get(job.job_id))
            items.append({
                "job_id": job.job_id,
                "name": job.name,
                "agent_name": job.agent_name,
                "query": job.query,
                "status": job.status,
                "trigger": job.trigger.to_dict(),
                "trigger_label": _label(job),
                "next_run_at": _next_run_at(job),
                "last_run_at": epoch(job.last_run_at),
                "last_result": job.last_result,
                "run_count": job.run_count,
                "fail_count": job.fail_count,
                "timeout_seconds": job.timeout_seconds,
                "session_id": job.run_session(),
                "is_running": job.job_id in sch._firing or state is not None,
                "live": state,
            })
        return items

    @app.post("/api/jobs")
    async def create(request):
        sch = scheduler()
        if sch is None:
            return no_scheduler
        body = request.json_data
        if not isinstance(body, dict):
            return 400, {"error": "invalid_body"}
        name, agent, query = _text(body, "name"), _text(body, "agent_name"), _text(body, "query")
        for value, code in ((name, "name_required"), (agent, "agent_required"), (query, "query_required")):
            if not value:
                return 400, {"error": code}
        if agent != "self" and agent not in (isaa.config.get("agents-name-list") or []):
            return 400, {"error": "unknown_agent"}
        timeout = body.get("timeout_seconds")
        if timeout is None:
            timeout = 300
        if not _int(timeout, 1):
            return 400, {"error": "invalid_timeout"}
        trigger, error = _trigger(body, sch)
        if error:
            return 400, {"error": error}
        job = JobDefinition(job_id=JobDefinition.generate_id(), name=name, agent_name=agent,
                            query=query, trigger=trigger, timeout_seconds=timeout)
        return {"ok": True, "job_id": await _write(sch, lambda: sch.add_job(job))}

    @app.post("/api/jobs/{job_id}/{action}")
    async def act(job_id: str, action: str):
        sch = scheduler()
        if sch is None:
            return no_scheduler
        if action not in ("pause", "resume", "fire"):
            return 404, {"error": "unknown_action"}
        job = sch.get_job(job_id)
        if job is None:
            return 404, {"error": "no_such_job"}
        if action == "pause":
            ok = await _write(sch, lambda: sch.pause_job(job_id))
            return {"ok": True} if ok else (409, {"error": "not_active"})
        if action == "resume":
            ok = await _write(sch, lambda: sch.resume_job(job_id))
            return {"ok": True} if ok else (409, {"error": "not_paused"})
        # A manual fire also runs a paused or expired job once; its status stays.
        if job_id in sch._firing or (sch._live and sch._live.runs_elsewhere(job_id)):
            return 409, {"error": "already_running"}

        def fire():
            task = asyncio.ensure_future(sch._fire_job(job))
            fired.add(task)
            task.add_done_callback(fired.discard)

        loop = _scheduler_loop(sch)
        if loop is None or not (await _on_loop(loop, fire))[0]:
            return 409, {"error": "scheduler_stopped"}
        return {"ok": True}

    @app.delete("/api/jobs/{job_id}")
    async def delete(job_id: str):
        sch = scheduler()
        if sch is None:
            return no_scheduler
        # A run in progress finishes; _fire_job then clears _firing and saves without this job.
        ok = await _write(sch, lambda: sch.remove_job(job_id))
        return {"ok": True} if ok else (404, {"error": "no_such_job"})


def _label(job) -> str | None:
    from toolboxv2.mods.isaa.module import _next_fire_label  # heavy import, only when jobs exist
    return _next_fire_label(job)
