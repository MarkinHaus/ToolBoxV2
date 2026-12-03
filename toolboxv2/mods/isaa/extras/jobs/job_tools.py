"""
Agent-facing Job Tools - THE single access path to the live JobScheduler.

Rules:
- never creates its own JobScheduler (ONE source: the live instance owned by
  module.py Tools / icli.py ISAA_Host)
- never reads/writes jobs.json directly (RAM is master, _save_jobs() overwrites)
- all mutations go through the live scheduler API
- tools are async and return plain strings (agent-friendly)
"""

from __future__ import annotations

import asyncio

from toolboxv2.mods.isaa.extras.jobs.job_manager import (
    JobDefinition,
    JobScheduler,
    TriggerConfig,
)
from toolboxv2.mods.isaa.extras.jobs.job_live_state import JobLiveStateReader

# ---------------------------------------------------------------------------
# The ONE source
# ---------------------------------------------------------------------------
_SCHEDULER: JobScheduler | None = None


def set_scheduler(scheduler: JobScheduler) -> None:
    """Bind the live scheduler once, from the owner.

    Called by module.py Tools.__init__ right after JobScheduler creation and
    by icli.py after the SSOT hand-over. Idempotent: binding the SAME instance
    again is fine; a DIFFERENT instance is ignored with a warning so the
    owner-chain stays stable (one source).
    """
    global _SCHEDULER
    if _SCHEDULER is not None and _SCHEDULER is not scheduler:
        print(f"[job_tools] WARNING: scheduler rebind ignored (one source, "
              f"already bound to {_SCHEDULER!r})")
        return
    _SCHEDULER = scheduler


def get_scheduler() -> JobScheduler | None:
    return _SCHEDULER


def _live_reader(scheduler: JobScheduler) -> JobLiveStateReader:
    return JobLiveStateReader(scheduler.jobs_file.with_suffix(".live.json"))


# ---------------------------------------------------------------------------
# Trigger parameter normalization (mirrors module.job_add / icli cli_create_job)
# ---------------------------------------------------------------------------
_VALID_TRIGGER_PARAMS = {
    "at_datetime", "interval_seconds", "cron_expression", "watch_job_id",
    "watch_path", "watch_patterns", "webhook_path", "idle_seconds",
    "agent_idle_seconds", "dream_config_json",
}


def _build_trigger_config(trigger_type: str, **params) -> TriggerConfig:
    if not trigger_type.startswith("on_"):
        trigger_type = "on_" + trigger_type
    known = {k: v for k, v in params.items()
             if k in _VALID_TRIGGER_PARAMS and v is not None}
    extra = params.get("extra")
    tc = TriggerConfig(trigger_type=trigger_type, **known)
    if extra:
        tc.extra = extra
    return tc


def _next_fire_label(job: JobDefinition) -> str | None:
    """Human-readable next-fire hint (same logic as module._next_fire_label)."""
    from datetime import datetime, timezone
    tt = job.trigger.trigger_type
    now = datetime.now(timezone.utc)

    if tt == "on_time" and job.trigger.at_datetime:
        try:
            target = datetime.fromisoformat(job.trigger.at_datetime)
            if target.tzinfo is None:
                target = target.replace(tzinfo=timezone.utc)
            secs = int((target - now).total_seconds())
            if secs <= 0:
                return "overdue"
            return f"in {secs // 60}m" if secs < 3600 else f"in {secs // 3600}h"
        except Exception:
            return None

    if tt == "on_interval" and job.trigger.interval_seconds:
        if job.last_run_at:
            try:
                last = datetime.fromisoformat(job.last_run_at)
                if last.tzinfo is None:
                    last = last.replace(tzinfo=timezone.utc)
                rem = job.trigger.interval_seconds - int((now - last).total_seconds())
                return "now" if rem <= 0 else f"in {rem}s"
            except Exception:
                pass
        return f"every {job.trigger.interval_seconds}s"

    if tt == "on_cron" and job.trigger.cron_expression:
        return job.trigger.cron_expression

    return tt.replace("on_", "")


def _resolve_job_id(scheduler: JobScheduler, job_id: str) -> str | None:
    """Resolve by exact job_id, else by unique name fragment."""
    if scheduler.get_job(job_id):
        return job_id
    matches = scheduler.find_jobs_by_name(job_id)
    if len(matches) == 1:
        return matches[0].job_id
    return None


# ---------------------------------------------------------------------------
# Tool implementations
# ---------------------------------------------------------------------------
async def job_create(
    name: str,
    agent_name: str,
    query: str,
    trigger_type: str = "on_interval",
    interval_seconds: int | None = None,
    at_datetime: str | None = None,
    cron_expression: str | None = None,
    watch_path: str | None = None,
    watch_patterns: list[str] | None = None,
    webhook_path: str | None = None,
    agent_idle_seconds: int | None = None,
    extra: dict | None = None,
    session_id: str = "default",
    timeout_seconds: int = 300,
) -> str:
    """Create a persistent scheduled job that fires an agent query on a
    trigger. Triggers: on_time (at_datetime ISO), on_interval
    (interval_seconds), on_cron (cron_expression), on_file_changed
    (watch_path), on_agent_idle (agent_idle_seconds)."""
    scheduler = get_scheduler()
    if scheduler is None:
        return "Error: job scheduler not initialized"
    if not name or not agent_name or not query:
        return "Error: name, agent_name and query are required"

    tc = _build_trigger_config(
        trigger_type,
        interval_seconds=interval_seconds,
        at_datetime=at_datetime,
        cron_expression=cron_expression,
        watch_path=watch_path,
        watch_patterns=watch_patterns,
        webhook_path=webhook_path,
        agent_idle_seconds=agent_idle_seconds,
        extra=extra,
    )
    job = JobDefinition(
        job_id=JobDefinition.generate_id(),
        name=name,
        agent_name=agent_name,
        query=query,
        trigger=tc,
        session_id=session_id,
        timeout_seconds=timeout_seconds,
    )
    try:
        job_id = scheduler.add_job(job)
    except Exception as e:
        return f"Error: could not create job: {e}"

    # Auto-install OS autowake when first persistent job is created
    # (parity with module.job_add)
    try:
        if scheduler.has_persistent_jobs():
            from toolboxv2.mods.isaa.extras.jobs.os_scheduler import (
                autowake_status, install_autowake,
            )
            if "Not installed" in autowake_status():
                install_autowake(scheduler.jobs_file)
    except Exception:
        pass

    return (f"OK Job created: {job_id} name='{name}' agent='{agent_name}' "
            f"trigger={tc.trigger_type} next={_next_fire_label(job)} - "
            f"verify with listJobs()")


async def job_list() -> str:
    """List all scheduled jobs with id, trigger, status, runs and fails."""
    scheduler = get_scheduler()
    if scheduler is None:
        return "Error: job scheduler not initialized"
    jobs = scheduler.list_jobs()
    if not jobs:
        return "No jobs scheduled. Create one with createJob()."
    lines = [f"{len(jobs)} job(s):"]
    for job in jobs:
        running = job.job_id in scheduler._firing
        state = "RUNNING" if running else job.status
        lines.append(
            f"  {job.job_id} | {job.name} | {job.trigger.trigger_type} | "
            f"{state} | runs:{job.run_count} fails:{job.fail_count} | "
            f"next={_next_fire_label(job)}"
        )
    return "\n".join(lines)


async def job_remove(job_id: str) -> str:
    """Delete a scheduled job by ID (or unique name fragment)."""
    scheduler = get_scheduler()
    if scheduler is None:
        return "Error: job scheduler not initialized"
    resolved = _resolve_job_id(scheduler, job_id)
    if resolved is None:
        return (f"Error: no job found for '{job_id}' "
                f"(use listJobs() to see ids/names)")
    ok = scheduler.remove_job(resolved)
    return (f"OK Job removed: {resolved}" if ok
            else f"Error: could not remove job {resolved}")


async def job_pause(job_id: str) -> str:
    """Pause an active scheduled job."""
    scheduler = get_scheduler()
    if scheduler is None:
        return "Error: job scheduler not initialized"
    resolved = _resolve_job_id(scheduler, job_id)
    if resolved is None:
        return f"Error: no job found for '{job_id}'"
    ok = scheduler.pause_job(resolved)
    return (f"OK Job paused: {resolved}" if ok
            else f"Error: job not found or not active: {resolved}")


async def job_resume(job_id: str) -> str:
    """Resume a paused scheduled job."""
    scheduler = get_scheduler()
    if scheduler is None:
        return "Error: job scheduler not initialized"
    resolved = _resolve_job_id(scheduler, job_id)
    if resolved is None:
        return f"Error: no job found for '{job_id}'"
    ok = scheduler.resume_job(resolved)
    return (f"OK Job resumed: {resolved}" if ok
            else f"Error: job not found or not paused: {resolved}")


async def job_fire(job_id: str) -> str:
    """Manually fire a scheduled job now (non-blocking, runs in background)."""
    scheduler = get_scheduler()
    if scheduler is None:
        return "Error: job scheduler not initialized"
    resolved = _resolve_job_id(scheduler, job_id)
    if resolved is None:
        return f"Error: no job found for '{job_id}'"
    job = scheduler.get_job(resolved)
    asyncio.ensure_future(scheduler._fire_job(job))
    return f"OK Job '{job.name}' fired in background - check with jobDetail('{resolved}')"


async def job_detail(job_id: str) -> str:
    """Full snapshot of one job including live execution state."""
    scheduler = get_scheduler()
    if scheduler is None:
        return "Error: job scheduler not initialized"
    resolved = _resolve_job_id(scheduler, job_id)
    if resolved is None:
        return f"Error: no job found for '{job_id}'"
    job = scheduler.get_job(resolved)
    d = job.to_dict()
    d["next_fire"] = _next_fire_label(job)
    d["is_running"] = job.job_id in scheduler._firing

    live = _live_reader(scheduler).read().get(resolved)
    if live is not None:
        d["live_status"] = live.status
        if live.status == "running":
            d["iteration"] = live.iteration
            d["context_pct"] = round(live.context_pct(), 1)
            d["last_thought"] = live.last_thought[-400:] if live.last_thought else None
            d["tool_calls"] = live.tool_calls[-6:] if live.tool_calls else []

    parts = [
        f"job_id: {d['job_id']}",
        f"name: {d['name']}",
        f"agent: {d['agent_name']}",
        f"query: {d['query']}",
        f"trigger: {job.trigger.trigger_type} ({d['trigger']})",
        f"status: {d['status']} | running: {d['is_running']}",
        f"next_fire: {d['next_fire']}",
        f"runs: {d['run_count']} | fails: {d['fail_count']} | "
        f"last_result: {d['last_result']} | last_run_at: {d['last_run_at']}",
        f"session_id: {d['session_id']} | timeout: {d['timeout_seconds']}s",
    ]
    if live is not None:
        parts.append(f"live: {d.get('live_status')} iteration={d.get('iteration')} "
                     f"context={d.get('context_pct')}%")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Builder-facing export
# ---------------------------------------------------------------------------
# (func, name, description, category) - matches FlowAgentBuilder.add_tool
JOB_TOOLS_SPEC = [
    (job_create, "createJob",
     "Create a persistent scheduled job that fires an agent on a trigger",
     ["job_management"]),
    (job_list, "listJobs",
     "List all scheduled jobs with status",
     ["job_management"]),
    (job_remove, "deleteJob",
     "Delete a scheduled job by ID",
     ["job_management"]),
    (job_pause, "pauseJob",
     "Pause an active scheduled job",
     ["job_management"]),
    (job_resume, "resumeJob",
     "Resume a paused scheduled job",
     ["job_management"]),
    (job_fire, "fireJob",
     "Manually fire a scheduled job now",
     ["job_management"]),
    (job_detail, "jobDetail",
     "Show full details + live state of one job",
     ["job_management"]),
]


def get_tools() -> list[tuple]:
    """Return the tool specs. Builder calls this ONCE - single import source."""
    return JOB_TOOLS_SPEC
