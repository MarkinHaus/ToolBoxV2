"""WebSocket connections, messages and push.

Copied from utils/workers/server_worker.py, ws_worker.py, ws_bridge.py (specs.md §2).
"""
from __future__ import annotations

import asyncio
import functools
import inspect
import json
import threading
import time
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
    cloudm_user_id: str = ""  # Clerk user ID for authentication
    channels: Set[str] = field(default_factory=set)
    connected_at: float = field(default_factory=time.time)
    last_ping: float = field(default_factory=time.time)
    authenticated: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)

    loop: Any = None                    # the loop of the server
    outbox: Any = None                  # asyncio.Queue; one writer keeps the order

    def send(self, data: str) -> None:
        """From any thread."""
        self.loop.call_soon_threadsafe(self.outbox.put_nowait, data)


class ConnectionManager:
    """
    Manages WebSocket connections efficiently.

    """

    def __init__(self, max_connections: int = 10000):
        self.max_connections = max_connections
        self._connections: Dict[str, WSConnection] = {}
        self._user_connections: Dict[str, Set[str]] = {}  # user_id -> conn_ids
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
                # Clean up user mapping
                if conn.user_id and conn.user_id in self._user_connections:
                    self._user_connections[conn.user_id].discard(conn_id)
                    if not self._user_connections[conn.user_id]:
                        del self._user_connections[conn.user_id]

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

    def authenticate(self, conn_id: str, user_id: str, session_id: str):
        """Mark connection as authenticated."""
        with self._lock:
            conn = self._connections.get(conn_id)
            if conn:
                conn.authenticated = True
                conn.user_id = user_id
                conn.session_id = session_id

                # Add to user mapping
                if user_id not in self._user_connections:
                    self._user_connections[user_id] = set()
                self._user_connections[user_id].add(conn_id)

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
        conn_ids = self._channel_connections.get(channel, set())
        return [self._connections[cid] for cid in conn_ids if cid in self._connections]

    def get_user_connections(self, user_id: str) -> List[WSConnection]:
        """Get all connections for a user."""
        conn_ids = self._user_connections.get(user_id, set())
        return [self._connections[cid] for cid in conn_ids if cid in self._connections]

    def get_all_connections(self) -> List[WSConnection]:
        """Get all connections."""
        return list(self._connections.values())

    def get_stats(self) -> Dict[str, Any]:
        """Get connection statistics."""
        return {
            "total_connections": len(self._connections),
            "authenticated_connections": sum(
                1 for c in self._connections.values() if c.authenticated
            ),
            "unique_users": len(self._user_connections),
            "active_channels": len(self._channel_connections),
            "max_connections": self.max_connections,
        }


class Hub:
    """All WS connections of this process, and the way to those of the others (specs.md §4).

    A message to a foreign connection or a broadcast goes over the tb_com channel `web.push`.
    """

    CHANNEL = "web.push"

    def __init__(self):
        self.conns = ConnectionManager()
        self._opened = False
        self._lock = threading.Lock()

    def connect(self) -> None:
        """Listen for messages of the other processes."""
        with self._lock:
            if not self._opened:
                com = _wire.com()
                self._own = com.get_address()
                com.openchannel(self.CHANNEL, self._from_others)
                self._opened = True

    def _from_others(self, m) -> None:
        if m.sender != self._own:
            self._local(m.data)

    def _local(self, m: dict) -> int:
        op, conn_id, channel = m["op"], m.get("conn"), m.get("channel")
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
            logger.error(f"web.push to the other workers failed: {type(e).__name__}: {e}")
            return n > 0
        return n + others > 0

    def _to_others(self, m: dict) -> int:
        self.connect()
        return _wire.com().send(self.CHANNEL, m) - 1            # the own channel counts too

    def install(self, app) -> None:
        """Give the ToolBox app its ws_* methods (same names as ever)."""
        async def ws_send(conn_id: str, payload: dict) -> bool:
            return await self.push({"op": "send", "conn": conn_id, "data": json.dumps(payload)})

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
                need = not (local or is_open_name(path.rstrip("/").rpartition("/")[2]))
            return path.strip("/"), entry, params, need and not session.is_authenticated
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
            ok, why = (True, "") if handler_id == "__hud_internal__" else self._allowed(handler_id, session)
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
            logger.error(f"on_message handler error: {e}", exc_info=True)
            conn.send(json.dumps({"type": "error", "message": str(e)}))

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

    def _get_handler_from_message(self, payload: dict) -> str | None:
        """Try to find handler based on message content.

        Looks for 'handler' field in the payload that specifies which handler to use.
        Also handles special HUD action messages.
        """
        handler = payload.get("handler")
        if handler and handler in self.handlers:
            return handler

        # Check for HUD action messages - route to internal handler
        msg_type = payload.get("type")
        if msg_type in ("widget_action", "get_widget", "get_widgets", "get_status"):
            return "__hud_internal__"

        return None

    async def _call_handler(self, handler: Callable, **kwargs) -> Any:
        """Call a handler function (sync or async)."""
        if inspect.iscoroutinefunction(handler):
            return await handler(**kwargs)
        return await asyncio.to_thread(functools.partial(handler, **kwargs))
