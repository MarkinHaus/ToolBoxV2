"""Ablage des Bench: alles unter `data_root()/isaa_bench` (Specs §5)."""
from __future__ import annotations

import json
import os
from pathlib import Path

from toolboxv2.mods.isaa.base.bench.core import JudgeProfile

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


def judge_profile_file() -> Path:
    return bench_dir() / "judge_profile.json"


def load_judge_profile() -> JudgeProfile | None:
    f = judge_profile_file()
    return JudgeProfile.from_dict(json.loads(f.read_text(encoding="utf-8"))) if f.exists() else None


def icli_fallback_chains() -> dict[str, list[str]]:
    """Fallback-Ketten, die der Nutzer in icli eingestellt hat. Ordner wie `App.appdata`."""
    root = os.getenv("APPDATA") if os.name == "nt" else os.getenv("XDG_CONFIG_HOME") or Path.home() / ".config"
    f = Path(root or Path.home()) / "ToolBoxV2" / "icli" / "rate_limiter_config.json"
    try:
        return json.loads(f.read_text(encoding="utf-8")).get("fallback_chains") or {}
    except FileNotFoundError:
        return {}
    except (ValueError, OSError, AttributeError) as e:  # icli legt die Datei anfangs leer an
        if f.stat().st_size:
            print(f"  Fallback-Ketten aus {f} nicht lesbar: {e}", flush=True)
        return {}


def save_judge_profile(profile: JudgeProfile, path: Path | None = None) -> Path:
    path = Path(path or judge_profile_file())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(profile.to_dict(), indent=2), encoding="utf-8")
    return path
