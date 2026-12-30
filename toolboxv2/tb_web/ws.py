"""WebSocket connections, messages and push.

Copied from utils/workers/server_worker.py, ws_worker.py, ws_bridge.py (specs.md §2).
"""
from __future__ import annotations

import asyncio
import collections
import functools
import inspect
import io
import json
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set

from . import _wire
from .access import AccessController, is_open_name

from toolboxv2.tb_logger import get_logger

logger = get_logger()


@dataclass
class WSConnection:
    """WebSocket connection state."""

    conn_id: str
    websocket: Any
    user_id: str = ""
    session_id: str = ""
    level: int = 0  # User access level (0=not logged in, 1=logged in, -1=admin)
    channels: Set[str] = field(default_factory=set)
    connected_at: float = field(default_factory=time.time)
    authenticated: bool = False

    loop: Any = None                    # the loop of the server
    outbox: Any = None                  # asyncio.Queue; one writer keeps the order

    transport: Any = None
    closing: Any = None                 # the task that closes, while it runs
    queued: int = 0                     # characters waiting in outbox
    watched: bool = False
    moved: tuple = (-1, 0.0)            # (bytes in the socket buffer, when that last changed)

    def send(self, data: Optional[str]) -> None:
        """From any thread. None closes the connection."""
        self.loop.call_soon_threadsafe(self._put, data)

    def _put(self, data: Optional[str]) -> None:
        if data is None:
            self.closing = asyncio.ensure_future(self.websocket.close(code=1008, message=b"signed out"))
            return
        if self.queued > MAX_WAITING:               # do not pile up for who does not read
            self._watch()
            if self.transport is None or self.transport.is_closing():
                return
        self.queued += len(data)
        self.outbox.put_nowait(data)

    def sent(self, n: int) -> None:
        self.queued -= n
        self.moved = (-1, time.monotonic())

    def _stuck(self) -> bool:
        """Slow is fine, not reading at all is not."""
        size = self.transport.get_write_buffer_size() if self.transport else 0
        if size != self.moved[0]:
            self.moved = (size, time.monotonic())
        return self.queued > 8 * MAX_WAITING or time.monotonic() - self.moved[1] > STUCK_S

    async def room(self) -> None:
        """A handler that sends faster than the line takes waits here."""
        while self.queued > MAX_WAITING // 4 and self.transport and not self.transport.is_closing():
            self.loop.call_soon_threadsafe(self._watch)
            await asyncio.sleep(0.02)

    def _watch(self, again: bool = False) -> None:
        self.watched = self.watched and not again
        if self.transport is None or self.transport.is_closing():
            return
        if self._stuck():
            logger.warning(f"WS {self.conn_id} does not read, disconnected")
            self.transport.abort()                  # a polite close would wait behind the pile
        elif not self.watched and self.queued:      # look again although nobody sends any more
            self.watched = True
            self.loop.call_later(1, self._watch, True)


RETRY_S = 5
MAX_WAITING = 32 * 1024 * 1024                      # characters per connection
STUCK_S = 10
PARKED_S = 60                                       # a large message whose announcement never came
BIG_WAIT_S = 30                                     # for processes that hang


def _describe(m: dict) -> str:
    """For the log: what it was and how large, never the content."""
    text = m.get("data") or ""
    kind = re.search(r'"type": "([\w.-]{1,40})"', text[:200])
    where = m.get("conn") or m.get("channel") or ("session" if m.get("session") else None)
    return (f"{m['op']} to {where or 'all'!r}" + (f", type {kind[1]!r}" if kind else "")
            + (f", {len(text)} characters" if text else ""))


class ConnectionManager:
    """
    Manages WebSocket connections efficiently.
    """

    def __init__(self, max_connections: int = 10000):
        self.max_connections = max_connections
        self._connections: Dict[str, WSConnection] = {}
        self._channel_connections: Dict[str, Set[str]] = {}  # channel -> conn_ids
        self._lock = threading.Lock()

    @property
    def connection_count(self) -> int:
        return len(self._connections)

    def add(self, conn: WSConnection) -> bool:
        """Add a connection."""
        with self._lock:
            if len(self._connections) >= self.max_connections:
                logger.warning(f"Max connections reached: {self.max_connections}")
                return False

            self._connections[conn.conn_id] = conn
            return True

    def remove(self, conn_id: str) -> Optional[WSConnection]:
        """Remove a connection."""
        with self._lock:
            conn = self._connections.pop(conn_id, None)
            if conn:
                # Clean up channel mappings
                for channel in conn.channels:
                    if channel in self._channel_connections:
                        self._channel_connections[channel].discard(conn_id)
                        if not self._channel_connections[channel]:
                            del self._channel_connections[channel]

            return conn

    def get(self, conn_id: str) -> Optional[WSConnection]:
        """Get a connection by ID."""
        return self._connections.get(conn_id)

    def join_channel(self, conn_id: str, channel: str):
        """Add connection to channel."""
        with self._lock:
            conn = self._connections.get(conn_id)
            if conn:
                conn.channels.add(channel)

                if channel not in self._channel_connections:
                    self._channel_connections[channel] = set()
                self._channel_connections[channel].add(conn_id)

    def leave_channel(self, conn_id: str, channel: str):
        """Remove connection from channel."""
        with self._lock:
            conn = self._connections.get(conn_id)
            if conn:
                conn.channels.discard(channel)

                if channel in self._channel_connections:
                    self._channel_connections[channel].discard(conn_id)
                    if not self._channel_connections[channel]:
                        del self._channel_connections[channel]

    def get_channel_connections(self, channel: str) -> List[WSConnection]:
        """Get all connections in a channel."""
        with self._lock:                # others join and leave meanwhile
            conn_ids = [*self._channel_connections.get(channel, ())]
        return [self._connections[cid] for cid in conn_ids if cid in self._connections]

    def get_all_connections(self) -> List[WSConnection]:
        """Get all connections."""
        return list(self._connections.values())

class Hub:
    """All WS connections of this process, and the way to those of the others (specs.md §4).

    A message to a foreign connection or a broadcast goes over the tb_com channel `web.push`,
    one too large for it as the stream `web.push.big` (docs/devdocs/tb_way/tb_web_push/specs.md).
    """

    CHANNEL = "web.push"
    BIG = "web.push.big"                                # stream: b"<id>\n" + text, see _big_to_others

    def __init__(self):
        self.conns = ConnectionManager()
        self._opened, self._others = False, 0
        self._seen = collections.deque(maxlen=200)      # ids of the last messages
        self._lock = threading.Lock()
        self._sending = threading.Lock()
        self._parked: Dict[str, str] = {}               # id -> text of a large message

    def connect(self) -> None:
        """Listen for messages of the other processes."""
        with self._lock:
            if not self._opened:
                com = _wire.com()
                self._own = com.get_address()
                com.on_stream(self.BIG, self._park)
                com.openchannel(self.CHANNEL, self._from_others)
                self._opened = True

    def listen(self) -> None:
        """connect(), but a tb_com that does not answer yet does not stop the web server."""
        try:
            self.connect()
        except Exception as e:
            logger.error(f"web.push: no messages from other workers yet, next try in {RETRY_S} s. "
                         f"{type(e).__name__}: {e}")
            t = threading.Timer(RETRY_S, self.listen)
            t.daemon = True
            t.start()

    def _from_others(self, m) -> None:
        with self._lock:
            known = m.data["id"] in self._seen
            self._seen.append(m.data["id"])
        if m.sender == self._own or known:
            return
        if m.data.get("big"):
            text = self._parked.pop(m.data["id"], None)
            if text is None:
                logger.error(f"web.push {_describe(m.data)}: announced, but the content never arrived "
                             f"(id {m.data['id']})")
                return
            m.data["data"] = text
        self._local(m.data)

    def _park(self, stream) -> None:
        """Keep a large message until its announcement on the channel comes: that keeps the order."""
        head, _, body = stream.read().partition(b"\n")
        key = head.decode()
        self._parked[key] = body.decode()
        t = threading.Timer(PARKED_S, self._parked.pop, (key, None))    # nobody announced it
        t.daemon = True
        t.start()

    def _local(self, m: dict) -> int:
        op, conn_id, channel = m["op"], m.get("conn"), m.get("channel")
        if op == "logout":
            gone = [c for c in self.conns.get_all_connections() if c.session_id == m["session"]]
            for c in gone:
                c.send(None)
            return len(gone)
        conn = self.conns.get(conn_id) if conn_id else None
        if op in ("join", "leave"):
            if conn:
                getattr(self.conns, f"{op}_channel")(conn_id, channel)
            return int(conn is not None)
        targets = [conn] if conn else [] if conn_id else (
            self.conns.get_channel_connections(channel) if channel else self.conns.get_all_connections())
        targets = [c for c in targets if c.conn_id not in m.get("not", ())]
        for c in targets:
            c.send(m["data"])
        return len(targets)

    async def push(self, m: dict) -> bool:
        """True if at least one process has a connection for it."""
        n = self._local(m)
        if m.get("conn") and n:
            return True
        try:
            others = await asyncio.to_thread(self._to_others, m)
        except Exception as e:
            self._failed(m, e)
            return n > 0
        return n + others > 0

    def push_soon(self, m: dict) -> None:
        """push() for callers who must not wait for the other workers."""
        self._local(m)
        threading.Thread(target=self._quietly_to_others, args=(m,), daemon=True, name="web.push").start()

    def _quietly_to_others(self, m: dict) -> None:
        try:
            self._to_others(m)
        except Exception as e:
            self._failed(m, e)

    @staticmethod
    def _failed(m: dict, e: Exception, where: str = "the other workers") -> None:
        logger.error(f"web.push {_describe(m)} to {where} failed: {type(e).__name__}: {e}")

    def _to_others(self, m: dict) -> int:
        """-> how many other processes got it. When a process dies that was the hub of tb_com, the rest
        need a moment to report to the next one: fewer listeners than before -> send again. `id` keeps
        everybody from handling it twice."""
        self.connect()
        m = {**m, "id": uuid.uuid4().hex}
        for left in (3, 2, 1, 0):
            began = time.monotonic()
            try:
                # one at a time: tb_com numbers the messages of a channel before it hands them over, and the
                # receiver takes one that was overtaken for a repetition and drops it
                with self._sending:
                    n = _wire.com().send(self.CHANNEL, m) - 1   # the own channel counts too
                if n >= self._others or not left:
                    self._others = n
                    return n
            except Exception as e:
                if type(e).__name__ == "MessageTooLarge":
                    return self._big_to_others(m)
                # a hub that was silent for seconds will stay silent
                if not left or time.monotonic() - began > 1:
                    raise
            time.sleep(0.4)

    def _big_to_others(self, m: dict) -> int:
        """First the text as a stream, then the announcement on the channel, for each process on its own:
        one that hangs does not hold up the others."""
        if len(m["data"]) > MAX_WAITING:
            raise ValueError(f"more than {MAX_WAITING} characters are not passed on")
        com, head = _wire.com(), {**m, "big": True}
        body = f"{m['id']}\n{head.pop('data')}".encode()
        reached = []

        def one(address):
            try:
                com.send_stream(address, self.BIG, io.BytesIO(body))
                com.send(self.CHANNEL, head, to=address)
                reached.append(address)
            except Exception as e:
                if type(e.__context__).__name__ != "NoWorker":      # that one has no web connections
                    self._failed(m, e, address)
        ways = [threading.Thread(target=one, args=(p["address"],), daemon=True, name="web.push.big")
                for p in com.status()["processes"] if p["address"] != self._own]
        for t in ways:
            t.start()
        end = time.monotonic() + BIG_WAIT_S
        for t in ways:
            t.join(max(0.0, end - time.monotonic()))
        if late := sum(t.is_alive() for t in ways):
            logger.error(f"web.push {_describe(m)}: {late} process(es) did not take it within {BIG_WAIT_S} s")
        return len(reached)

    def install(self, app) -> None:
        """Give the ToolBox app its ws_* methods (same names as ever)."""
        async def ws_send(conn_id: str, payload: dict) -> bool:
            ok = await self.push({"op": "send", "conn": conn_id, "data": json.dumps(payload)})
            if conn := self.conns.get(conn_id):
                await conn.room()
            return ok

        async def ws_broadcast(channel_id: str, payload: dict, source_conn_id: str = "") -> bool:
            return await self.push({"op": "send", "channel": channel_id, "data": json.dumps(payload),
                                    "not": [source_conn_id]})

        async def ws_broadcast_all(payload, exclude_conn_ids: list = None) -> bool:
            data = payload if isinstance(payload, str) else json.dumps(payload)
            return await self.push({"op": "send", "data": data, "not": exclude_conn_ids or []})

        async def ws_join_channel(conn_id: str, channel: str) -> bool:
            return await self.push({"op": "join", "conn": conn_id, "channel": channel})

        async def ws_leave_channel(conn_id: str, channel: str) -> bool:
            return await self.push({"op": "leave", "conn": conn_id, "channel": channel})

        async def send_notification(title: str, content: str, conn_id: str = None, channel: str = None,
                                    icon: str = None, level: str = "info") -> bool:
            payload = {"type": "notification", "data": {
                "title": title, "content": content, "level": level, **({"icon": icon} if icon else {})}}
            if conn_id:
                return await ws_send(conn_id, payload)
            return await (ws_broadcast(channel, payload) if channel else ws_broadcast_all(payload))

        for fn in (ws_send, ws_broadcast, ws_broadcast_all, ws_join_channel, ws_leave_channel,
                   send_notification):
            setattr(app, fn.__name__, fn)


_hub = Hub()


def hub() -> Hub:
    return _hub


class WebSocketMessageHandler:
    """Finds the handler of a connection and calls it, one message after the other."""

    def __init__(self, app, ftb, access_controller: AccessController):
        self.app, self.ftb, self.access_controller = app, ftb, access_controller

    @property
    def handlers(self) -> dict:
        return getattr(self.app, "websocket_handlers", None) or {}

    def resolve(self, path: str, session, local: bool):
        """-> (handler_id, entry, path params, refused?) or None if nothing answers here."""
        if self.ftb is not None and (hit := self.ftb.resolve_ws_route(path)):
            route, params = hit
            entry = {n: fn for n in ("on_connect", "on_message", "on_disconnect")
                     if callable(fn := (route.handler_obj.get(n) if isinstance(route.handler_obj, dict)
                                        else getattr(route.handler_obj, n, None)))}
            need = route.auth if route.auth is not None else self.ftb.auth
            if need is None:
                # the name in the code decides, never a value the client put into a placeholder
                need = not (local or is_open_name(route.path.rstrip("/").rpartition("/")[2]))
            refused = need and not session.is_authenticated
            return path.strip("/"), entry, params, refused or (not local and self.ftb.mount_of(path).get("local_only", False))
        handler_id = self._get_handler_from_path(path)
        if handler_id:
            ok, _ = self._allowed(handler_id, session)
            return handler_id, self.handlers[handler_id], {}, not ok
        if path.rstrip("/") == "/ws":               # general connection: pushes, `handler` in the message
            return "", {}, {}, False
        return None

    def _allowed(self, handler_id: str, session):
        entry = self.handlers.get(handler_id, {})
        if entry.get("auth") is not None:
            return (not entry["auth"] or session.is_authenticated), "Authentication required"
        module, _, name = handler_id.partition("/")
        return self.access_controller.check_access(module, name, self.access_controller.get_user_level(session))

    async def connect(self, conn, entry, info) -> bool:
        handler = entry.get("on_connect")
        if handler:
            result = await self._call_handler(handler, session=info, conn_id=conn.conn_id)
            return not (isinstance(result, dict) and not result.get("accept", True))
        return True

    async def message(self, conn, entry, info, data, session) -> None:
        try:
            payload = json.loads(data) if isinstance(data, str) else data
        except json.JSONDecodeError:
            payload = {"raw": data}
        if not entry and isinstance(payload, dict):
            handler_id = self._get_handler_from_message(payload)
            if not handler_id:
                return
            ok, why = self._allowed(handler_id, session)
            if not ok:
                conn.send(json.dumps({"type": "error", "message": why, "code": "ACCESS_DENIED"}))
                return
            entry = self.handlers.get(handler_id, {})
        handler = entry.get("on_message")
        if not handler:
            return
        try:
            result = await self._call_handler(handler, payload=payload, session=info, conn_id=conn.conn_id,
                                              request=self._request(info["path"], session))
            if result and isinstance(result, dict):
                conn.send(json.dumps(result))
        except Exception as e:
            logger.error(f"on_message handler error: {type(e).__name__}: {e}", exc_info=True)
            shown = str(e) if info["local"] or session.level == -1 else "Something went wrong, see the log of the server"
            conn.send(json.dumps({"type": "error", "message": shown}))

    async def disconnect(self, conn, entry, info) -> None:
        if handler := entry.get("on_disconnect"):
            await self._call_handler(handler, session=info, conn_id=conn.conn_id)

    @staticmethod
    def _request(path, session):
        return _wire.request_type().from_dict({
            "request": {"content_type": "application/json", "headers": {}, "method": "WEBSOCKET",
                        "path": path, "query_params": {}, "form_data": None, "body": None},
            "session": {"SiID": session.session_id, "level": session.level, "spec": "ws",
                        "user_name": session.user_name, "user_id": session.user_id,
                        "session_id": session.session_id, "provider_user_id": session.provider_user_id,
                        "validated": session.validated, "anonymous": session.anonymous},
            "session_id": session.session_id})

    def _get_handler_from_path(self, path: str) -> str | None:
        """Extract handler ID from WebSocket path.

        Supports paths like:
        - /ws/ModuleName/handler_name -> "ModuleName/handler_name"
        - /ws/handler_name -> searches for "*/{handler_name}" in registered handlers
        """
        path = path.strip("/")
        parts = path.split("/")

        if len(parts) >= 2 and parts[0] == "ws":
            if len(parts) >= 3:
                # Full path: /ws/ModuleName/handler_name
                handler_id = f"{parts[1]}/{parts[2]}"
                if handler_id in self.handlers:
                    return handler_id
                # Also try case-insensitive match
                for registered_id in self.handlers:
                    if registered_id.lower() == handler_id.lower():
                        return registered_id
            else:
                # Short path: /ws/handler_name - search for matching handler
                handler_name = parts[1]
                for handler_id in self.handlers:
                    if handler_id.endswith(f"/{handler_name}"):
                        return handler_id

        return None

    def handler_of(self, data) -> str:
        """Which handler a message on /ws is for; it runs where the handler of that name always runs."""
        try:
            return self._get_handler_from_message(json.loads(data)) or ""
        except (ValueError, AttributeError):
            return ""

    def _get_handler_from_message(self, payload: dict) -> str | None:
        """Try to find handler based on message content.

        Looks for 'handler' field in the payload that specifies which handler to use.
        """
        handler = payload.get("handler")
        if handler and handler in self.handlers:
            return handler

        return None

    async def _call_handler(self, handler: Callable, **kwargs) -> Any:
        """Call a handler function (sync or async)."""
        if inspect.iscoroutinefunction(handler):
            return await handler(**kwargs)
        return await asyncio.to_thread(functools.partial(handler, **kwargs))
