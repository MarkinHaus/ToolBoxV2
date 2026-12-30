"""Desktop worker: localUI for the Tauri shell, one port for HTTP, WS and SSE.

    python -m toolboxv2.tb_core.localUI.desktop --http-port 8467

worker_manager.rs starts it as the sidecar `tb-worker` and reads the port from local_ui.json.
`tb gui build` packs this file as a script, so it imports by full name.
"""
import argparse
import logging
import os
import signal
import subprocess
import sys
import time


# =============================================================================
# Command handlers — what Tauri's tray menu can ask Python to do
# =============================================================================

def _cmd_start_worker(name: str = "workers", **_) -> dict:
    """Spawn `tb <name>` as a detached background process."""
    try:
        proc = subprocess.Popen(
            [sys.executable, "-m", "toolboxv2", name],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            close_fds=(sys.platform != "win32"),
        )
        return {"spawned_pid": proc.pid, "command": f"tb {name}"}
    except Exception as e:
        return {"error": str(e)}


def _cmd_stop_worker(worker_id: str, **_) -> dict:
    """Ask the named worker to stop via its pid in the tray state."""
    from toolboxv2.tb_core.localUI.tray_api import get_store
    info = get_store().workers.get(worker_id)
    if not info:
        return {"error": f"unknown worker_id: {worker_id}"}
    pid = info.get("pid")
    if not pid:
        return {"error": "no pid on record"}
    try:
        os.kill(int(pid), signal.SIGTERM)
        return {"sent_signal": "SIGTERM", "pid": pid}
    except Exception as e:
        return {"error": str(e)}


def _cmd_open_url(url: str, target: str = "main", **_) -> dict:
    """Have Tauri navigate to the given URL via the open_url tray event."""
    from toolboxv2.tb_core.localUI.tray_api import emit_open_url
    emit_open_url(url, target=target)
    return {"emitted": url, "target": target}


def _cmd_health(**_) -> dict:
    return {"ok": True, "pid": os.getpid(), "uptime_s": time.time() - _STARTED_AT}


_STARTED_AT = time.time()


def _only_one(port: int):
    """Of several replicas one goes on, the others wait here until it is gone. Keep what comes back."""
    from toolboxv2.tb_manifest import info_dir
    from toolboxv2.tb_manifest._fileio import _try_lock
    info_dir().mkdir(parents=True, exist_ok=True)
    file, told = open(info_dir() / f"localui-{port}.lock", "a+b"), False
    while True:
        try:
            _try_lock(file)
            return file
        except OSError:
            if not told:
                print(f"[localUI] another replica serves port {port}, standing by", flush=True)
            told = True
            time.sleep(0.3)


def serve(host: str, port: int, standby: bool = False, with_parent: bool = False) -> None:
    """Blocks until SIGINT/SIGTERM."""
    from toolboxv2.tb_core.localUI.app import build, free_port, until_end
    running = []
    if with_parent:
        from toolboxv2.tb_web.bg import end_with_parent
        end_with_parent(lambda: running[0].close() if running else os._exit(0))
    # Nothing is built before the port is free: two services would run every time plan twice.
    if standby:
        lock = _only_one(port)      # noqa: F841  held until the process ends
        if free_port(port) != port:
            print(f"[localUI] {host}:{port} busy, standing by", flush=True)
            while free_port(port) != port:
                time.sleep(0.3)
    from toolboxv2 import get_app
    from toolboxv2.tb_web.endpoint import publish_endpoint

    from toolboxv2.tb_core.localUI.tray_api import TrayClient, register_command_handler
    for name, fn in (("start_worker", _cmd_start_worker), ("stop_worker", _cmd_stop_worker),
                     ("open_url", _cmd_open_url), ("health", _cmd_health)):
        register_command_handler(name, fn)
    # Before anything starts, so that everything in this process reports to this tray.
    base_url = f"http://{host}:{port}"
    os.environ.update(TB_TRAY_URL=base_url, TB_LOCAL_UI_HOST=host, TB_LOCAL_UI_PORT=str(port))
    app, svc = build(tb_app=get_app(name="tauri_worker", from_="desktop"))
    try:
        server = app.serve(host=host, port=port, blocking=False, allow_specialist=False)
    except BaseException:
        svc.close()
        raise
    running.append(app)
    app.serving_port = port
    publish_endpoint(host, port)
    tray = TrayClient(worker_id="tauri_worker", label="Tauri / Local UI", category="core", base_url=base_url)
    tray.report(running=True, url=base_url)
    from toolboxv2.tb_core import tray as icon
    icon.ensure()
    until_end(app, svc, server)


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--tray"]:                          # packed there is no `python -m`: tb_core/tray starts this program
        from toolboxv2.tb_core.tray import icon
        return icon.main(*argv[1:])
    if argv[:1] == ["--tb-tray"]:
        from toolboxv2.tb_core.cliAdapter import load
        return load("tray").main(argv[1:])
    # Before the defaults: BlobFile chooses its backend from these at import time.
    os.environ["TAURI_ENV"] = "true"
    os.environ["TB_ENV"] = "tauri"
    from toolboxv2.tb_web.endpoint import resolve_local_ui_endpoint
    host, port = resolve_local_ui_endpoint()
    p = argparse.ArgumentParser(prog="tb-worker")
    p.add_argument("--host", default=host)
    p.add_argument("--port", "--http-port", type=int, default=port)
    p.add_argument("--standby", action="store_true", help="wait while another localUI has the port")
    p.add_argument("--with-parent", action="store_true", help="end when stdin closes (tb workers)")
    p.add_argument("-v", "--verbose", action="store_true")
    # Installed shells from before the one port still send these; WS is always on --port.
    p.add_argument("--ws-port", type=int, help=argparse.SUPPRESS)
    p.add_argument("--no-ws", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--mode", help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    if a.verbose:
        os.environ["TB_DEBUG"] = "1"
    serve(a.host, a.port, a.standby, a.with_parent)
    return 0


if __name__ == "__main__":
    sys.exit(main())
