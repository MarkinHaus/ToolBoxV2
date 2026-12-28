"""Small messages between ToolBox processes by id (icli -> Minu, GUI -> icli), over tb_com."""
import asyncio
import inspect
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, List, Optional, Tuple

logger = logging.getLogger(__name__)
_CHANNEL = "iface"
_instance: Optional["InterfaceRegistry"] = None


def get_registry() -> "InterfaceRegistry":
    global _instance
    if _instance is None:
        _instance = InterfaceRegistry()
    return _instance


class InterfaceRegistry:

    def __init__(self):
        self._com = None
        self._subs: List[Tuple[str, bool, Callable]] = []
        self._sender = ThreadPoolExecutor(1, thread_name_prefix="iface")    # one: keeps the order

    def is_online(self) -> bool:
        return self._com is not None and not self._com.closed

    def _connect(self) -> bool:
        if not self.is_online():
            from toolboxv2 import tb_com
            try:
                com = tb_com.open("iface")
                if self._subs:
                    com.openchannel(_CHANNEL, self._receive, hidden=True)
                self._com = com
            except tb_com.ComError as e:
                logger.warning(f"interface registry offline: {e}")
                return False
        return True

    async def start(self) -> bool:
        return await asyncio.to_thread(self._connect)

    async def stop(self) -> None:
        """Forget all subscriptions; the tb_com connection belongs to the process and stays."""
        com, self._com = self._com, None
        if com is not None and self._subs and not com.closed:
            await asyncio.to_thread(com.closechannel, _CHANNEL)
        self._subs.clear()

    def _publish(self, id: str, data: dict) -> bool:
        try:
            self._com.send(_CHANNEL, {"id": id, "data": json.loads(json.dumps(data, default=str))})
            return True
        except Exception as e:                      # never disturbs the agent that is being watched
            logger.debug(f"publish failed [{id}]: {e}")
            return False

    async def publish(self, id: str, data: dict) -> bool:
        if not self.is_online():
            return False
        return await asyncio.wrap_future(self._sender.submit(self._publish, id, data))

    def publish_sync(self, id: str, data: dict) -> None:
        """Fire and forget, from any thread; does nothing before start()."""
        if self.is_online():
            self._sender.submit(self._publish, id, data)

    def register_sub(self, id: str, callback: Callable[[dict], None], filter_prefix: bool = False) -> bool:
        """callback(data) for this id, with filter_prefix for every id that starts with it.
        Coroutine functions run on the loop that registers them."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        def call(data):
            if inspect.iscoroutinefunction(callback):
                asyncio.run_coroutine_threadsafe(callback(data), loop) if loop else asyncio.run(callback(data))
            elif loop:
                loop.call_soon_threadsafe(callback, data)   # asyncio queues are not thread safe
            else:
                callback(data)
        first = not self._subs
        self._subs.append((id, filter_prefix, call))
        if not self.is_online():
            return self._connect()
        if first:
            self._com.openchannel(_CHANNEL, self._receive, hidden=True)
        return True

    def _receive(self, message) -> None:
        got = message.data["id"]
        for id, prefix, call in list(self._subs):
            if got.startswith(id) if prefix else got == id:
                try:
                    call(message.data["data"])
                except Exception as e:
                    logger.debug(f"sub callback error [{id}]: {e}")
