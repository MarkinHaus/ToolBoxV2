"""Where `tb gui install` puts the desktop app."""
import os
import sys
from pathlib import Path


def install_dir():
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    elif sys.platform == "darwin":
        base = Path.home() / "Applications"
    else:
        base = Path.home() / ".local" / "share"
    return base / "ToolBoxV2" / "app"


def installed_path():
    """The program itself, None if it is not installed."""
    folder = install_dir()
    path = (folder / "simple-core.exe" if sys.platform == "win32" else
            folder / "simple-core.app" / "Contents" / "MacOS" / "simple-core" if sys.platform == "darwin" else
            folder / "simple-core")
    return path if path.exists() else None
