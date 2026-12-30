"""TB_HOME and the paths below it (specs.md §2, §4). Replaces _state_dir.py.

Stdlib only and no relative imports (P6): toolboxv2/__init__.py loads this
first, and it must work as a single file inside any install tree.

Resolution of TB_HOME, first match wins:
  1. env TB_HOME (non-empty)
  2. source checkout          -> the package dir  toolboxv2/
  3. installer install         -> <root> of .../uv-tools|.venv/... with <root>/install.manifest
  4. per-user AppData default
"""
import os
import sys
from pathlib import Path

_PACKAGE_DIR = Path(__file__).resolve().parent.parent   # .../toolboxv2


def is_packaged_install() -> bool:
    """True when this package runs from site-packages / dist-packages."""
    return any(p in ("site-packages", "dist-packages")
               for p in Path(__file__).resolve().parts)


def _default_user_dir() -> Path:
    """Same rule as installer.ps1 Get-DefaultPath / installer.sh appdata_path."""
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / "toolboxv2"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "toolboxv2"
    return Path.home() / ".local" / "share" / "toolboxv2"


def _installed_root():
    """Install dir written by installer.sh / installer.ps1, or None.

    The installer puts the package under <root>/uv-tools/... (uv mode) or
    <root>/.venv/... (venv mode) and writes <root>/install.manifest. The marker
    is required, so a plain project venv is never mistaken for an install.
    """
    for parent in Path(__file__).resolve().parents:
        if parent.name in ("uv-tools", ".venv"):
            root = parent.parent
            return root if (root / "install.manifest").is_file() else None
    return None


def home() -> Path:
    """THE root of all ToolBox state. Read on every call (no caching)."""
    env = os.environ.get("TB_HOME", "").strip()
    return Path(env) if env else default_home()


def default_home() -> Path:
    """The root of a process without TB_HOME."""
    if not is_packaged_install():
        return _PACKAGE_DIR
    return _installed_root() or _default_user_dir()


def manifest_file() -> Path:
    return home() / "tb-manifest.yaml"


def cache_file() -> Path:
    return home() / "manifest.cache.yaml"


def env_file() -> Path:
    """THE one .env. Never contains TB_HOME (it must be known before loading)."""
    return home() / ".env"


def data_root() -> Path:
    return home() / ".data"


def config_dir() -> Path:
    return home() / ".config"


def info_dir() -> Path:
    return home() / ".info"


def pids_dir() -> Path:
    return info_dir() / "pids"


def resolve(p) -> Path:
    """Relative paths are relative to home(), never to the cwd."""
    path = Path(p)
    return path if path.is_absolute() else home() / path
