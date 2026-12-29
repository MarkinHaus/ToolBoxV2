"""
Running executions — multi-agent live footer feed.

Aggregates two sources:
  1. `bridge.running()` — streams attached to UI chats (top-level user-facing runs)
  2. `JobLiveStateReader` — jobs of ISAA's job scheduler

Polled by the UI footer every ~1s.
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger("isaa.ui.running")


def epoch(iso: str | None) -> float | None:
    """ISO time of the job files as epoch seconds; naive means UTC, as the triggers read it."""
    try:
        when = datetime.fromisoformat(iso)
    except (TypeError, ValueError):
        return None
    return (when if when.tzinfo else when.replace(tzinfo=timezone.utc)).timestamp()


def register(app, ctx):
    isaa = ctx["isaa"]
    bridge = ctx["bridge"]
    store = ctx["store"]
    problems: set[str] = set()  # the footer polls: log each problem once

    @app.get("/api/running")
    async def running():
        items = []

        # 1. UI-attached streams
        for rs in bridge.running():
            meta = store.get_meta(rs.chat_id)
            live = getattr(rs, "live", None) or {}
            items.append({
                "kind": "chat",
                "chat_id": rs.chat_id,
                "name": meta.title if meta else "",
                "agent": rs.agent_name,
                "run_id": rs.run_id,
                "iteration": rs.current_iter,
                "context_pct": live.get("context_pct", 0.0),
                "last_thought": live.get("thought", ""),
                "phase": live.get("phase", ""),
                "started_at": rs.started_at,
            })

        # 2. Live state of the JobScheduler's jobs
        try:
            from toolboxv2.mods.isaa.extras.jobs.job_live_state import JobLiveStateReader
            jobs_file = getattr(getattr(isaa, "job_scheduler", None), "jobs_file", None)
            if jobs_file is not None:
                live_file = Path(str(jobs_file)).with_suffix(".live.json")
                reader = JobLiveStateReader(live_file)
                for job_id, entry in reader.read().items():
                    if entry.status != "running":
                        continue
                    items.append({
                        "kind": "job",
                        "job_id": job_id,
                        "name": entry.name,
                        "agent": entry.agent_name,
                        "run_id": "",
                        "iteration": entry.iteration,
                        "context_pct": entry.context_pct(),
                        "last_thought": entry.last_thought,
                        "started_at": epoch(entry.started_at),
                    })
        except Exception as e:
            # Job-state errors must not hide the chats, but they must be visible.
            if str(e) not in problems:
                problems.add(str(e))
                logger.exception("[running] job state not readable")

        return items
