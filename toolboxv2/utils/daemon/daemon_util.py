import asyncio
import json
import os
import queue
import signal
import threading
from typing import Any

from ..extras.show_and_hide_console import show_console
from ..extras.Style import Style
from ..system.all_functions_enums import *
from ..system.getting_and_closing_app import get_app
from ...tb_logger import get_logger
from ..system.types import AppType, Result
from ..toolbox import App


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

    def __init__(self, *args, **kwargs):
        """
        Standard constructor used for arguments pass
        Do not override. Use __ainit__ instead
        """
        self.server = None
        self.alive = False
        self.__storedargs = args, kwargs
        self.async_initialized = False

    async def __initobj(self):
        """Crutch used for __await__ after spawning"""
        assert not self.async_initialized
        self.async_initialized = True
        # pass the parameters to __ainit__ that passed to __init__
        await self.__ainit__(*self.__storedargs[0], **self.__storedargs[1])
        return self

    def __await__(self):
        return self.__initobj().__await__()

    async def __ainit__(self, class_instance: Any, host='0.0.0.0', port=6587, t=False,
                        app: (App or AppType) | None = None,
                        peer=False, name='daemonApp-server', on_register=None, on_client_exit=None, on_server_exit=None,
                        unix_socket=False, test_override=False):
        from toolboxv2.mods.SocketManager import SocketType
        self.class_instance = class_instance
        self.server = None
        self.port = port
        self.host = host
        self.alive = False
        self.test_override = test_override
        self._name = name
        if on_register is None:
            def on_register(*args):
                return None
        self._on_register = on_register
        if on_client_exit is None:
            def on_client_exit(*args):
                return None
        self.on_client_exit = on_client_exit
        if on_server_exit is None:
            def on_server_exit():
                return None
        self.on_server_exit = on_server_exit
        self.unix_socket = unix_socket
        self.online = None
        connection_type = SocketType.server
        if peer:
            connection_type = SocketType.peer

        await self.start_server(connection_type)

        # D1: Auto-start services (non-blocking subprocesses)
        self._start_autostart_services()

        # D3: Health heartbeat task
        self._heartbeat_task = asyncio.create_task(self._health_loop())

        # D4: Signal handlers for graceful shutdown
        self._setup_signal_handlers()

        app = app if app is not None else get_app(from_=f"DaemonUtil.{self._name}")
        self.online = await asyncio.to_thread(self.connect, app)
        if t:
            await self.online

    async def start_server(self, connection_type=None):
        """Start the server using app and the socket manager"""
        from toolboxv2.mods.SocketManager import SocketType
        if connection_type is None:
            connection_type = SocketType.server
        app = get_app(from_="Starting.Daemon")
        print(app.mod_online("SocketManager"), "SocketManager")
        if not app.mod_online("SocketManager"):
            await app.load_mod("SocketManager")
        server_result = await app.a_run_any(SOCKETMANAGER.CREATE_SOCKET,
                                            get_results=True,
                                            name=self._name,
                                            host=self.host,
                                            port=self.port,
                                            type_id=connection_type,
                                            max_connections=-1,
                                            return_full_object=True,
                                            test_override=self.test_override,
                                            unix_file=self.unix_socket)
        if server_result.is_error():
            raise Exception(f"Server error: {server_result.print(False)}")
        if not server_result.is_data():
            raise Exception(f"Server error: {server_result.print(False)}")
        self.alive = True
        self.server = server_result
        # 'socket': socket,
        # 'receiver_socket': r_socket,
        # 'host': host,
        # 'port': port,
        # 'p2p-port': endpoint_port,
        # 'sender': send,
        # 'receiver_queue': receiver_queue,
        # 'connection_error': connection_error,
        # 'receiver_thread': s_thread,
        # 'keepalive_thread': keep_alive_thread,
        # 'running_dict': running_dict,
        # 'client_to_receiver_thread': to_receive,
        # 'client_receiver_threads': threeds,

    async def send(self, data: dict or bytes or str, identifier: tuple[str, int] or str = "main"):
        result = await self.server.aget()
        sender = result.get('sender')
        await sender(data, identifier)
        return "Data Transmitted"

    @staticmethod
    async def runner_co(fuction, *args, **kwargs):
        if asyncio.iscoroutinefunction(fuction):
            return await fuction(*args, **kwargs)
        return fuction(*args, **kwargs)

    async def connect(self, app):
        result = await self.server.aget()
        if not isinstance(result, dict) or result.get('connection_error') != 0:
            raise Exception(f"Server error: {result}")
        self.server = Result.ok(result)
        receiver_queue: queue.Queue = self.server.get('receiver_queue')
        client_to_receiver_thread = self.server.get('client_to_receiver_thread')
        running_dict = self.server.get('running_dict')
        sender = self.server.get('sender')
        known_clients = {}
        valid_clients = {}
        app.print(f"Starting Demon {self._name}")

        while self.alive:

            if not receiver_queue.empty():
                data = receiver_queue.get()
                print(data)
                if not data:
                    continue
                if 'identifier' not in data:
                    continue

                identifier = data.get('identifier', 'unknown')
                try:
                    if identifier == "new_con":
                        client, address = data.get('data')
                        get_logger().info(f"New connection: {address}")
                        known_clients[str(address)] = client
                        await client_to_receiver_thread(client, str(address))

                        await self.runner_co(self._on_register, identifier, address)
                        identifier = str(address)
                        # await sender({'ok': 0}, identifier)

                    print("Receiver queue", identifier, identifier in known_clients, identifier in valid_clients)
                    # validation
                    if identifier in known_clients:
                        get_logger().info(identifier)
                        if identifier.startswith("('127.0.0.1'"):
                            valid_clients[identifier] = known_clients[identifier]
                            await self.runner_co(self._on_register, identifier, data)
                        elif data.get("claim", False):
                            do = app.run_any(("CloudM.UserInstances", "validate_ws_id"),
                                             ws_id=data.get("claim"))[0]
                            get_logger().info(do)
                            if do:
                                valid_clients[identifier] = known_clients[identifier]
                                await self.runner_co(self._on_register, identifier, data)
                        elif data.get("key", False) == os.getenv("TB_R_KEY"):
                            valid_clients[identifier] = known_clients[identifier]
                            await self.runner_co(self._on_register, identifier, data)
                        else:
                            get_logger().warning(f"Validating Failed: {identifier}")
                            # sender({'Validating Failed': -1}, eval(identifier))
                        get_logger().info(f"Validating New: {identifier}")
                        del known_clients[identifier]

                    elif identifier in valid_clients:
                        get_logger().info(f"New valid Request: {identifier}")
                        name = data.get('name')
                        args = data.get('args')
                        kwargs = data.get('kwargs')
                        if not name:
                            continue

                        get_logger().info(f"Request data: {name=}{args=}{kwargs=}{identifier=}")

                        if name == 'exit_main':
                            self.alive = False
                            break

                        if name == 'show_console':
                            show_console(True)
                            await sender({'ok': 0}, identifier)
                            continue

                        if name == 'hide_console':
                            show_console(False)
                            await sender({'ok': 0}, identifier)
                            continue

                        if name == 'rrun_flow':
                            show_console(True)
                            runnner = self.class_instance.run_flow
                            threading.Thread(target=runnner, args=args, kwargs=kwargs, daemon=True).start()
                            await sender({'ok': 0}, identifier)
                            show_console(False)
                            continue

                        async def _helper_runner():
                            try:
                                attr_f = getattr(self.class_instance, name)

                                if asyncio.iscoroutinefunction(attr_f):
                                    res = await attr_f(*args, **kwargs)
                                else:
                                    res = attr_f(*args, **kwargs)

                                if res is None:
                                    res = {'data': res}
                                elif isinstance(res, Result):
                                    if asyncio.iscoroutine(res.get()) or isinstance(res.get(), asyncio.Task):
                                        res_ = await res.aget()
                                        res.result.data = res_
                                    res = json.loads(res.to_api_result().json())
                                elif isinstance(res, bytes | dict):
                                    pass
                                else:
                                    res = {'data': 'unsupported type', 'type': str(type(res))}

                                get_logger().info(f"sending response {res} {type(res)}")

                                await sender(res, identifier)
                            except Exception as e:
                                import traceback
                                print(traceback.format_exc())
                                await sender({"data": str(e)}, identifier)

                        await _helper_runner()
                    else:
                        print("Unknown connection data:", data)

                except Exception as e:
                    get_logger().warning(Style.RED(f"An error occurred on {identifier} {str(e)}"))
                    if identifier != "unknown":
                        running_dict["receive"][str(identifier)] = False
                        await self.runner_co(self.on_client_exit,  identifier)
                # Adaptive sleep: 10ms when processing data, 10s when idle
                await asyncio.sleep(0.01)
            else:
                await asyncio.sleep(10)
        running_dict["server_receiver"] = False
        for x in running_dict["receive"]:
            running_dict["receive"][x] = False
        running_dict["keep_alive_var"] = False
        await self.runner_co(self.on_server_exit)
        app.print(f"Closing Demon {self._name}")
        return Result.ok()

    async def a_exit(self):
        # Cancel heartbeat
        if hasattr(self, '_heartbeat_task') and self._heartbeat_task:
            self._heartbeat_task.cancel()
            try:
                await self._heartbeat_task
            except asyncio.CancelledError:
                pass
        # Signal connect() loop to stop BEFORE closing the socket,
        # otherwise the loop may be mid-request and crash.
        self.alive = False
        result = await self.server.aget()
        await result.get("close")()
        if asyncio.iscoroutine(self.online):
            try:
                await asyncio.wait_for(self.online, timeout=5.0)
            except asyncio.TimeoutError:
                get_logger().warning("connect() coroutine did not exit within 5s")
        print("Connection result :", result.get("host"), result.get("port"),
              "total connections:", result.get("connections"))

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
                    from toolboxv2.tb_core.localUI.tray_api import TrayClient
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
