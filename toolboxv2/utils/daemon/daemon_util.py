import asyncio
import os
import signal

from ...tb_logger import get_logger


def cleanup_stale_pid(info_folder: str, name: str) -> bool:
    """Check and remove stale PID file. Returns True if cleaned (was stale).

    ponytail: simple pid-alive check via os.kill(pid, 0). On Windows,
    uses ctypes OpenProcess. No psutil dependency.
    """
    pid_file = os.path.join(info_folder, f"bg-{name}.pid")
    if not os.path.exists(pid_file):
        return False
    try:
        with open(pid_file, encoding="utf8") as f:
            old_pid = int(f.readline().strip())
    except (ValueError, OSError):
        os.remove(pid_file)
        return True

    alive = _is_process_alive(old_pid)
    if not alive:
        os.remove(pid_file)
        get_logger().info(f"Cleaned stale PID file for {name} (pid={old_pid} dead)")
        return True
    # Process still alive — don't touch the file
    return False


def _is_process_alive(pid: int) -> bool:
    """Cross-platform check if a PID is still running."""
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes
        PROCESS_QUERY_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        handle = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_INFORMATION, False, pid)
        if not handle:
            return False
        try:
            exit_code = ctypes.c_ulong()
            ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code))
            return exit_code.value == STILL_ACTIVE
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
    else:
        try:
            os.kill(pid, 0)
            return True
        except (OSError, ProcessLookupError):
            return False


class DaemonUtil:
    """`tb -bg` and the service "daemon": starts the auto-start services, reports their state, ends when asked.

    It has no port. Functions of another process are called over tb_com (`register` / `run`).
    """

    def __init__(self, app=None):
        self.app = app
        self.alive = False
        self._heartbeat_task = None

    async def start(self):
        self.alive = True
        self._start_autostart_services()
        self._heartbeat_task = asyncio.create_task(self._health_loop())
        self._setup_signal_handlers()
        self.app.print("Starting Demon")
        return self

    async def connect(self, _app=None):
        """Stay until the daemon is stopped. Flows and mods made from the older template hand in their app."""
        while self.alive:
            await asyncio.sleep(0.5)
        await self.a_exit()

    async def a_exit(self):
        self.alive = False
        task, self._heartbeat_task = self._heartbeat_task, None
        if task:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            self.app.print("Closing Demon")

    # ─── D1: Service Auto-Start ───────────────────────────────────────
    def _start_autostart_services(self):
        """Start all auto_start services via ServiceManager (subprocesses).

        Note: 'daemon' (this process) is skipped to avoid recursive re-spawn.
        It is started externally (boot script, systemd, or `tb --sm`).
        """
        try:
            from ..clis.service_manager import ServiceManager
            sm = ServiceManager()
            for name in sm.get_auto_start_services():
                if name == "daemon":
                    continue  # Don't start daemon from within daemon
                result = sm.start_service(name)
                if result.success:
                    get_logger().info(f"Auto-start: {name} started (pid={result.pid})")
                else:
                    get_logger().warning(f"Auto-start: {name} failed: {result.error}")
        except Exception as e:
            get_logger().warning(f"Auto-start services failed: {e}")

    # ─── D3: Health Heartbeat ────────────────────────────────────────
    async def _health_loop(self):
        """Periodic health check every 60s. Reports to tray API."""
        await asyncio.sleep(5)  # initial delay
        _sm = None
        _tc = None
        while self.alive:
            try:
                if _sm is None:
                    from ..clis.service_manager import ServiceManager
                    _sm = ServiceManager()
                status = _sm.get_all_status(include_registry=False)
                running = sum(1 for s in status.values() if s.get("running"))
                total = len(status)

                # Best-effort tray report
                if _tc is None:
                    from toolboxv2.tb_core.tray.api import TrayClient
                    _tc = TrayClient("daemon-health", label="Health Monitor")
                _tc.report(running=True, pid=os.getpid(), metric=f"{running}/{total} services")

                get_logger().info(f"Health: {running}/{total} services running")
            except asyncio.CancelledError:
                break
            except Exception as e:
                get_logger().warning(f"Health check error: {e}")
            await asyncio.sleep(60)

    # ─── D4: Signal Handlers ─────────────────────────────────────────
    def _setup_signal_handlers(self):
        """Register SIGTERM/SIGINT for graceful shutdown. Cross-platform."""
        def _handler(signum, frame):
            get_logger().info(f"Signal {signum} received, initiating graceful shutdown")
            self.alive = False

        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                signal.signal(sig, _handler)
            except (ValueError, OSError, AttributeError):
                # Windows: SIGTERM may not exist, or not in main thread
                pass
