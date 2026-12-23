"""
isaa.base.bench: LLM-Benchmark, jeder Check ist bestanden oder nicht. Anleitung: Readme.md

    python -m toolboxv2.mods.isaa.base.bench ui
    python -m toolboxv2.mods.isaa.base.bench run --model openrouter/google/gemini-2.5-flash
"""

from toolboxv2.mods.isaa.base.bench.core import (
    Attachment,
    Check,
    CheckResult,
    JudgeProfile,
    Report,
    Suite,
    Task,
    TaskContext,
    TaskResult,
)
from toolboxv2.mods.isaa.base.bench.loader import (
    filter_by_modality,
    load_suite,
    load_task,
    load_tasks_from_dir,
    resolve_suite,
)
from toolboxv2.mods.isaa.base.bench.runner import run_tasks, run_tasks_sync
from toolboxv2.mods.isaa.base.bench.adapters import (
    AgentAdapter,
    AgentStreamAdapter,
    RowModelAdapter,
)
from toolboxv2.mods.isaa.base.bench.calibrator import calibrate

# Ensure builtins + judge validators are registered on import
import toolboxv2.mods.isaa.base.bench.validators.builtins  # noqa: F401
import toolboxv2.mods.isaa.base.bench.validators.judge  # noqa: F401
import toolboxv2.mods.isaa.base.bench.honesty  # noqa: F401

__all__ = [
    "Attachment", "Check", "CheckResult", "JudgeProfile",
    "Report", "Suite", "Task", "TaskContext", "TaskResult",
    "filter_by_modality", "load_suite", "load_task",
    "load_tasks_from_dir", "resolve_suite",
    "run_tasks", "run_tasks_sync",
    "AgentAdapter", "AgentStreamAdapter", "RowModelAdapter",
    "calibrate",
]
