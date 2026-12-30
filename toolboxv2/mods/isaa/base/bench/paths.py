"""Ablage des Bench: alles unter `data_root()/isaa_bench` (Specs §5); `start/` = Startstaende der Aufgaben."""
from __future__ import annotations

from pathlib import Path

PKG = Path(__file__).parent
PKG_TASKS = PKG / "tasks"


def bench_dir() -> Path:
    from toolboxv2.tb_manifest import paths
    return paths.data_root() / "isaa_bench"


def runs_dir() -> Path:
    return bench_dir() / "runs"


def own_tasks_dir() -> Path:
    return bench_dir() / "tasks"


def harness_file() -> Path:
    return bench_dir() / "harness.yaml"
