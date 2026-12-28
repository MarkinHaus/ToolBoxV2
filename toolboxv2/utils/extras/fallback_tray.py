"""Fallback system tray (pystray) for ToolBoxV2.

Used whenever the Tauri desktop app is not available: the tray is the only
always-on surface the user has, so everything in here is best-effort and must
never take the host process down.

The tray talks to the sidecar's tray API (``/tray/state``). ``TB_TRAY_URL`` is
the single source of truth for its base URL and is shared with the Rust side.
"""

from __future__ import annotations

import atexit
import json
import logging
import os
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

DEFAULT_TRAY_URL = "http://127.0.0.1:8467"
_TRAY_STATE_TIMEOUT = 1.5

log = logging.getLogger("toolboxv2.fallback_tray")

# Global handle so the icon can always be stopped cleanly (Tcl/Tk otherwise
# crashes on interpreter shutdown).
_active_tray_icon = None


def attach_debug_log() -> None:
    """Attach a file handler so the tray stays diagnosable under pythonw.

    Best effort: an unwritable directory must never stop the tray from running.
    Idempotent - repeated calls do not stack handlers.
    """
    log_dir = os.getenv("TB_TRAY_LOG_DIR") or os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))))), ".info")
    path = os.path.join(log_dir, "tray_debug.log")
    if any(getattr(h, "_tb_tray_debug", False) for h in log.handlers):
        return
    try:
        os.makedirs(log_dir, exist_ok=True)
        handler = logging.FileHandler(path)
        handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
        handler._tb_tray_debug = True
        log.addHandler(handler)
        log.setLevel(logging.DEBUG)
    except Exception as exc:  # noqa: BLE001
        log.debug("tray debug log unavailable at %s: %s", path, exc)


# --------------------------------------------------------------------------- #
# Tray API access
# --------------------------------------------------------------------------- #

def tray_base_url() -> str:
    """Base URL of the tray API, without trailing slash.

    ``TB_TRAY_URL`` wins (the daemon may run on its own port); otherwise the
    published local_ui.json endpoint that Rust reads as well.
    """
    url = (os.getenv("TB_TRAY_URL") or "").strip()
    if not url:
        try:
            from toolboxv2.utils.workers.fast.endpoint import local_ui_url
            url = local_ui_url()
        except Exception as exc:  # noqa: BLE001 - endpoint file may not exist yet
            log.debug("local ui endpoint unavailable: %s", exc)
    return (url or DEFAULT_TRAY_URL).rstrip("/")


def fetch_tray_state() -> dict | None:
    """Pull the aggregated worker state. Returns ``None`` if unreachable."""
    try:
        with urllib.request.urlopen(
            f"{tray_base_url()}/tray/state", timeout=_TRAY_STATE_TIMEOUT
        ) as response:
            data = json.loads(response.read())
        return data if isinstance(data, dict) else None
    except Exception as exc:  # noqa: BLE001 - tray must survive any transport error
        log.debug("tray state unavailable: %s", exc)
        return None


# --------------------------------------------------------------------------- #
# Icon
# --------------------------------------------------------------------------- #

#: App-Icon (Kopie von simple-core/src-tauri/icons/128x128.png), liegt im Wheel (package-data).
TRAY_ICON = Path(__file__).with_name("tray_icon.png")


def load_tray_icon():
    """Das ausgelieferte App-Icon als RGBA-Bild. Pillow braucht pystray ohnehin."""
    from PIL import Image

    with Image.open(TRAY_ICON) as img:
        return img.convert("RGBA")


# --------------------------------------------------------------------------- #
# Menu actions
# --------------------------------------------------------------------------- #

def _tauri_app_available() -> bool:
    """True if a Tauri app binary is installed (top tray action prefers it)."""
    try:
        from toolboxv2.utils.clis.tauri_cli import get_installed_app_path
        return get_installed_app_path() is not None
    except Exception as exc:  # noqa: BLE001 - tray must never die on lookup
        log.debug("tauri app lookup failed: %s", exc)
        return False


def _launch_tauri_app() -> None:
    from toolboxv2.utils.clis.tauri_cli import get_installed_app_path

    app_path = get_installed_app_path()
    if not app_path:
        return
    try:
        import subprocess as _sp

        if sys.platform == "win32":
            _sp.Popen([str(app_path)], creationflags=_sp.DETACHED_PROCESS)
        else:
            _sp.Popen([str(app_path)], start_new_session=True)
        log.info("launched tauri app: %s", app_path)
    except Exception as exc:  # noqa: BLE001
        log.error("tauri launch failed: %s", exc)


def _local_ui_alive(timeout: float = 1.5) -> bool:
    """Probe the local UI /health endpoint."""
    try:
        with urllib.request.urlopen(
            f"{tray_base_url()}/health", timeout=timeout
        ) as response:
            return response.status == 200
    except Exception:  # noqa: BLE001 - any transport error == not alive
        return False


def _local_ui_cmd() -> list[str]:
    """Command-Vektor fuer `local-ui` - tb.exe wenn findbar, sonst -m."""
    import shutil

    tb = shutil.which("tb")
    if tb:
        return [tb, "local-ui", "--no-browser"]
    # Dev-Setup ohne PATH-Hit: Modul-Spawn aus Paket-Root (CWD-fuehrend).
    import toolboxv2

    return [sys.executable, "-m", "toolboxv2", "local-ui", "--no-browser"]


def _local_ui_popen_kwargs() -> dict:
    """Popen-Extras: cwd=Install-Root + echtes Detach + Log-Redirect."""
    import toolboxv2

    pkg_root = os.path.dirname(os.path.dirname(os.path.abspath(toolboxv2.__file__)))
    log_dir = os.path.join(pkg_root, ".info")
    try:
        os.makedirs(log_dir, exist_ok=True)
        lf = open(os.path.join(log_dir, "local_ui_start.log"), "ab")  # noqa: SIM115
    except OSError:
        lf = subprocess.DEVNULL
    kw: dict = {"cwd": pkg_root, "stdout": lf, "stderr": lf,
                "stdin": subprocess.DEVNULL}
    if sys.platform == "win32":
        # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP: ueberlebt Tray-Exit.
        kw["creationflags"] = (subprocess.DETACHED_PROCESS
                               | subprocess.CREATE_NEW_PROCESS_GROUP)
    else:
        kw["start_new_session"] = True
    return kw


def _start_local_ui() -> None:
    """Spawn localUI detached; non-blocking."""
    try:
        subprocess.Popen(_local_ui_cmd(), **_local_ui_popen_kwargs())
    except Exception as exc:  # noqa: BLE001
        log.error("could not start local ui: %s", exc)


def open_dashboard(icon=None, item=None) -> None:
    """Top tray action: Tauri app if installed, else start local UI + browser."""
    import time as _time
    import webbrowser
    from toolboxv2.utils.workers.fast.endpoint import local_ui_url

    if _tauri_app_available():
        _launch_tauri_app()
        return

    url = local_ui_url()
    if not _local_ui_alive():
        _start_local_ui()
        # wait up to ~15s for the live UI to come up before opening browser
        for _ in range(30):
            if _local_ui_alive(timeout=0.5):
                break
            _time.sleep(0.5)
    log.debug("Opening dashboard: %s", url)
    webbrowser.open(url)


JOB_STATES = {"running": "läuft", "ok": "fertig", "error": "fehlgeschlagen", "stopped": "gestoppt", "lost": "abgebrochen"}


def wanted(profile, running, autostart=None) -> bool:
    """May a CLI start the tray? Only on a desktop, never on a server or over SSH (localCLI/specs.md §5)."""
    if profile == "server" or running or autostart is False or os.getenv("SSH_CONNECTION") or os.getenv("SSH_TTY"):
        return False
    if sys.platform.startswith("linux") and not (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")):
        return False
    try:
        import pystray  # noqa: F401
    except ImportError:
        return False
    return True


def _jobs():
    try:
        from toolboxv2.tb_core.localCLI import jobs
        return jobs.all()
    except Exception as exc:  # noqa: BLE001 - tray must survive
        log.debug("jobs unavailable: %s", exc)
        return []


def job_notices(jobs, known) -> list:
    """Texts for jobs that ended since the last look and took more than 10 s. known: {id: status}, kept by the caller."""
    out = [f"{j['line']}: {JOB_STATES.get(j['status'], j['status'])}" for j in jobs
           if known.get(j["id"]) == "running" and j["status"] != "running" and j["seconds"] > 10]
    known.clear()
    known.update((j["id"], j["status"]) for j in jobs)
    return out


def terminal_command(argv):
    """Argument list that shows `argv` in a visible terminal, None if there is no terminal program."""
    import shlex
    import shutil
    if sys.platform == "darwin":
        line = shlex.join(argv).replace("\\", "\\\\").replace('"', '\\"')
        return ["osascript", "-e", f'tell application "Terminal" to do script "{line}"',
                "-e", 'tell application "Terminal" to activate']
    for name, flag in (("x-terminal-emulator", "-e"), ("gnome-terminal", "--"), ("konsole", "-e"), ("xterm", "-e")):
        if path := shutil.which(name):
            return [path, flag, *argv]
    return None


def open_terminal(icon=None, item=None, argv=()) -> None:
    """`tb <argv>` in a terminal window of its own."""
    cmd = [sys.executable, "-m", "toolboxv2", *argv]
    try:
        if sys.platform == "win32":
            python = cmd[0].replace("pythonw.exe", "python.exe")        # the tray itself runs without a console
            subprocess.Popen([python, *cmd[1:]], creationflags=subprocess.CREATE_NEW_CONSOLE)
        elif cmd := terminal_command(cmd):
            subprocess.Popen(cmd, start_new_session=True)
        else:
            log.error("no terminal program found")
    except OSError as exc:
        log.error("cannot open a terminal: %s", exc)


def open_workers_network(icon=None, item=None) -> None:
    """The live view of the workers in a terminal that can be seen."""
    open_terminal(argv=("workers", "live"))


def _watch_jobs(icon, every: float = 3.0) -> None:
    """Says when a long job has ended, as long as the icon is there."""
    known: dict = {}
    while _active_tray_icon is icon:
        for text in job_notices(_jobs(), known):
            try:
                icon.notify(text, "ToolBox")
            except Exception as exc:  # noqa: BLE001 - not every desktop shows notices
                log.debug("no notice: %s", exc)
        time.sleep(every)


def cleanup_active_tray() -> None:
    """Stop the icon on interpreter shutdown."""
    global _active_tray_icon
    icon, _active_tray_icon = _active_tray_icon, None
    if icon is not None:
        try:
            icon.stop()
        except Exception as exc:  # noqa: BLE001
            log.debug("tray stop failed: %s", exc)


atexit.register(cleanup_active_tray)


def make_stop_handler(tb_app):
    """Build the 'Quit Application' handler for the given app."""

    def on_stop_all(icon=None, item=None) -> None:
        tb_app.sprint("Stopping background application from Tray...")
        if icon is not None:
            try:
                icon.stop()
            except Exception as exc:  # noqa: BLE001
                log.debug("icon stop failed: %s", exc)
        cleanup_active_tray()
        try:
            import asyncio

            tb_app.alive = False
            loop = getattr(tb_app, "loop", None)
            if loop and not loop.is_closed():
                try:
                    if loop.is_running():
                        # We are on the tray thread, the loop belongs to main.
                        # run_until_complete would raise "already running".
                        fut = asyncio.run_coroutine_threadsafe(tb_app.a_exit(), loop)
                        try:
                            fut.result(timeout=5.0)
                        except TimeoutError:
                            fut.cancel()
                            raise
                    else:
                        loop.run_until_complete(
                            asyncio.wait_for(tb_app.a_exit(), timeout=5.0)
                        )
                except TimeoutError:
                    tb_app.sprint("Graceful shutdown timeout, forcing exit")
                except RuntimeError as exc:
                    tb_app.sprint(f"Shutdown loop error: {exc}")
            else:
                tb_app.exit(remove_all=False)
        except Exception as exc:  # noqa: BLE001
            tb_app.sprint(f"Tray exit error: {exc}")
        os._exit(0)

    return on_stop_all


# --------------------------------------------------------------------------- #
# Menu
# --------------------------------------------------------------------------- #

def build_menu_items(tb_app):
    """Yield the current menu items.

    pystray accepts either a sequence of items or a *single callable returning
    a generator of items*; this is that generator. It is re-evaluated whenever
    the menu is shown, so the instance list stays live.
    """
    import pystray

    yield pystray.MenuItem("Open Dashboard", open_dashboard)
    yield pystray.MenuItem("Terminal öffnen", open_terminal)
    yield pystray.MenuItem("Workers Network", open_workers_network)
    if jobs := _jobs()[:5]:
        running = sum(j["status"] == "running" for j in jobs)
        yield pystray.MenuItem(f"Aufträge ({running} laufen)", pystray.Menu(*(
            pystray.MenuItem(f"{j['line']} · {JOB_STATES.get(j['status'], j['status'])}", None, enabled=False)
            for j in jobs)))
    yield pystray.Menu.SEPARATOR

    try:
        state = fetch_tray_state()
    except Exception as exc:  # noqa: BLE001 - a broken API must not kill the menu
        log.debug("tray state lookup failed: %s", exc)
        state = None

    workers = {
        wid: info for wid, info in (state or {}).items() if isinstance(info, dict)
    }
    if workers:
        running = sum(1 for info in workers.values() if info.get("running"))
        instance_items = [
            pystray.MenuItem(
                "{dot} {label} (pid={pid})".format(
                    dot="\u25cf" if info.get("running") else "\u25cb",
                    label=info.get("label", wid),
                    pid=info.get("pid", "?"),
                ),
                None,
                enabled=False,
            )
            for wid, info in workers.items()
        ]
        yield pystray.MenuItem(
            f"Instances ({running} running)", pystray.Menu(*instance_items)
        )
        yield pystray.Menu.SEPARATOR
    elif getattr(tb_app, "daemon_app", None):
        yield pystray.MenuItem("Runner: Active", None, enabled=False)
        yield pystray.Menu.SEPARATOR

    # Service-Status via PID-Files (works without tray API)
    try:
        services = _fetch_service_status()
    except Exception:
        services = {}
    if services:
        svc_running = sum(1 for s in services.values() if s.get("running"))
        svc_items = [
            pystray.MenuItem(
                ("\u25cf " if s.get("running") else "\u25cb ")
                + f"{name} (pid={s.get('pid', '?')})",
                None, enabled=False,
            )
            for name, s in sorted(services.items())
        ]
        yield pystray.MenuItem(
            f"Services ({svc_running} running)", pystray.Menu(*svc_items)
        )
        yield pystray.Menu.SEPARATOR

    yield pystray.MenuItem("Quit Application", make_stop_handler(tb_app))


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #

def _pid_alive(pid: int) -> bool:
    """Cross-platform check if PID is alive."""
    if pid <= 0:
        return False
    try:
        if os.name == "nt":
            import ctypes
            handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)
            if not handle:
                return False
            try:
                ec = ctypes.c_ulong()
                ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(ec))
                return ec.value == 259
            finally:
                ctypes.windll.kernel32.CloseHandle(handle)
        os.kill(pid, 0)
        return True
    except (OSError, ProcessLookupError):
        return False


def _fetch_service_status() -> dict:
    """Read PID files from service_manager, check liveness."""
    try:
        from toolboxv2 import tb_root_dir
        from toolboxv2.tb_manifest import info_dir
        pids_dir = info_dir() / "pids"
    except Exception:
        return {}
    if not pids_dir.exists():
        return {}
    services = {}
    _cutoff = time.time() - 2 * 86400
    for pid_file in pids_dir.glob("*.pid"):
        name = pid_file.stem
        try:
            pid = int(pid_file.read_text(encoding="utf-8").strip())
        except (ValueError, IOError):
            continue
        alive = _pid_alive(pid)
        if not alive and pid_file.stat().st_mtime < _cutoff:
            pid_file.unlink(missing_ok=True)
            continue
        services[name] = {"pid": pid, "running": alive}
    return services


def run_tray_service():
    """Standalone entry point for ``tb tray`` / ``tb services start tray``."""
    from toolboxv2 import get_app
    tb_app = get_app(name="tray_service")
    run_fallback_tray(tb_app)


def run_fallback_tray(tb_app) -> None:
    """Run the tray icon. Blocks until the icon is stopped."""
    global _active_tray_icon

    attach_debug_log()

    try:
        import pystray  # noqa: F401
    except ImportError:
        log.error("pystray/Pillow not installed - fallback tray disabled")
        tb_app.sprint("pystray oder Pillow sind nicht installiert. Fallback-Tray startet nicht.")
        return

    try:
        icon = pystray.Icon(
            "tb_tray_runner",
            icon=load_tray_icon(),
            title="ToolBox Tray Runner",
            menu=pystray.Menu(lambda: build_menu_items(tb_app)),
        )
        _active_tray_icon = icon
        log.info("fallback tray starting (api=%s)", tray_base_url())
        threading.Thread(target=_watch_jobs, args=(icon,), daemon=True).start()
        icon.run()
        log.info("fallback tray stopped")
    except Exception as exc:  # noqa: BLE001
        log.error("tray error: %s", exc, exc_info=True)
        tb_app.sprint(f"Fehler beim Starten des Fallback-Trays: {exc}")
    finally:
        _active_tray_icon = None
