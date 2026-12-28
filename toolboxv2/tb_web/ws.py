"""WebSocket connections, messages and push.

Copied from utils/workers/server_worker.py, ws_worker.py, ws_bridge.py (specs.md §2).
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set

from . import _wire
from .access import AccessController, AccessLevel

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

    @property
    def is_alive(self) -> bool:
        """Check if connection is still open."""
        return self.websocket.open if hasattr(self.websocket, "open") else True


class ConnectionManager:
    """
    Manages WebSocket connections efficiently.

    Uses weak references where possible to avoid memory leaks.
    Optimized for high connection counts.
    """

    def __init__(self, max_connections: int = 10000):
        self.max_connections = max_connections
        self._connections: Dict[str, WSConnection] = {}
        self._user_connections: Dict[str, Set[str]] = {}  # user_id -> conn_ids
        self._channel_connections: Dict[str, Set[str]] = {}  # channel -> conn_ids
        self._lock = asyncio.Lock()

    @property
    def connection_count(self) -> int:
        return len(self._connections)

    async def add(self, conn: WSConnection) -> bool:
        """Add a connection."""
        async with self._lock:
            if len(self._connections) >= self.max_connections:
                logger.warning(f"Max connections reached: {self.max_connections}")
                return False

            self._connections[conn.conn_id] = conn
            return True

    async def remove(self, conn_id: str) -> Optional[WSConnection]:
        """Remove a connection."""
        async with self._lock:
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

    async def authenticate(self, conn_id: str, user_id: str, session_id: str):
        """Mark connection as authenticated."""
        async with self._lock:
            conn = self._connections.get(conn_id)
            if conn:
                conn.authenticated = True
                conn.user_id = user_id
                conn.session_id = session_id

                # Add to user mapping
                if user_id not in self._user_connections:
                    self._user_connections[user_id] = set()
                self._user_connections[user_id].add(conn_id)

    async def join_channel(self, conn_id: str, channel: str):
        """Add connection to channel."""
        async with self._lock:
            conn = self._connections.get(conn_id)
            if conn:
                conn.channels.add(channel)

                if channel not in self._channel_connections:
                    self._channel_connections[channel] = set()
                self._channel_connections[channel].add(conn_id)

    async def leave_channel(self, conn_id: str, channel: str):
        """Remove connection from channel."""
        async with self._lock:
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


# ============================================================================
# WebSocket Worker
# ============================================================================

class WebSocketMessageHandler:
    """
    Handles WebSocket messages forwarded from WS workers via ZMQ.
    Routes messages to registered websocket_handler functions in ToolBoxV2.
    """

    def __init__(self, app, event_manager: ZMQEventManager, access_controller: AccessController):
        self.app = app
        self.event_manager = event_manager
        self.access_controller = access_controller
        self._logger = logging.getLogger(f"{__name__}.WSHandler")

    async def handle_ws_connect(self, event: Event):
        """Handle WebSocket connect event."""
        conn_id = event.payload.get("conn_id")
        path = event.payload.get("path", "/ws")

        self._logger.info(f"WS Connect: {conn_id} on {path}")
        self._logger.info(f"Available WS handlers: {list(self.app.websocket_handlers.keys())}")

        handler_id = self._get_handler_from_path(path)
        if not handler_id:
            self._logger.warning(f"No handler found for path: {path}")
            return

        self._logger.info(f"Found handler: {handler_id}")

        # Auth gate (Decision A): if the WS route requires auth and the connection
        # is not authenticated, do NOT call on_connect. Force-close the connection
        # via the WS worker instead (hard close, no protocol-level 401).
        handler_entry = self.app.websocket_handlers.get(handler_id, {})
        if handler_entry.get("auth") and not event.payload.get("authenticated", False):
            self._logger.warning(f"WS connect denied (unauthenticated): {handler_id} conn={conn_id}")
            try:
                from toolboxv2.utils.workers.event_manager import create_ws_close_event
                await self.event_manager.send_to_ws(
                    create_ws_close_event(
                        source="fasttb_ws_gate",
                        conn_id=conn_id,
                        code=1008,
                        reason="Unauthorized",
                    )
                )
            except Exception as e:
                self._logger.error(f"WS close emit failed for {conn_id}: {e}", exc_info=True)
            return

        handler = self.app.websocket_handlers.get(handler_id, {}).get("on_connect")
        if handler:
            try:
                session = {"connection_id": conn_id, "path": path}
                result = await self._call_handler(handler, session=session, conn_id=conn_id)

                if isinstance(result, dict) and not result.get("accept", True):
                    self._logger.info(f"Connection {conn_id} rejected by handler")

            except Exception as e:
                self._logger.error(f"on_connect handler error: {e}", exc_info=True)

    async def handle_ws_message(self, event: Event):
        """Handle WebSocket message event with access control."""
        conn_id = event.payload.get("conn_id")
        user_id = event.payload.get("user_id", "")
        session_id = event.payload.get("session_id", "")
        data = event.payload.get("data", "")
        path = event.payload.get("path", "ws")

        if path.startswith("/"):
            path = path[1:]

        self._logger.info(
            f"WS Message from {conn_id} on path {path}: {data[:200] if isinstance(data, str) else str(data)[:200]}...")

        # Parse JSON message
        try:
            payload = json.loads(data) if isinstance(data, str) else data
        except json.JSONDecodeError:
            payload = {"raw": data}

        # Determine handler
        handler_id = self._get_handler_from_path(path)
        self._logger.info(f"Handler from path: {handler_id}")
        if not handler_id:
            handler_id = self._get_handler_from_message(payload)
            self._logger.info(f"Handler from message: {handler_id}")

        if not handler_id:
            self._logger.warning(
                f"No handler found for path {path}, available handlers: {list(self.app.websocket_handlers.keys())}")
            return

        # Access control for WS handlers
        # Extract module/function from handler_id (format: Module/handler).
        # FastTB routes carry an explicit "auth"; auth=False is a route-level
        # decision (same as the connect gate) and skips the module check.
        parts = handler_id.split("/", 1)
        route_auth = self.app.websocket_handlers.get(handler_id, {}).get("auth")
        if len(parts) == 2 and route_auth is not False:
            module_name, function_name = parts
            # Get user level from event payload
            user_level = int(event.payload.get("level", AccessLevel.NOT_LOGGED_IN))
            authenticated = event.payload.get("authenticated", False)

            self._logger.info(
                f"WS Access check: handler={handler_id}, user_level={user_level}, authenticated={authenticated}")
            self._logger.info(f"WS Access check: open_modules={self.access_controller._open_modules}")

            allowed, error_msg = self.access_controller.check_access(
                module_name, function_name, user_level
            )

            self._logger.info(f"WS Access result: allowed={allowed}, error={error_msg}")

            if not allowed:
                self._logger.warning(f"WS access denied: {handler_id}: {error_msg}")
                try:
                    await self.app.ws_send(conn_id, {
                        "type": "error",
                        "message": error_msg,
                        "code": "ACCESS_DENIED",
                    })
                except Exception:
                    pass
                return

        handler = self.app.websocket_handlers.get(handler_id, {}).get("on_message")
        if handler:
            try:
                session = {
                    "connection_id": conn_id,
                    "user_id": user_id,
                    "session_id": session_id,
                    "path": path,
                }

                # Build RequestData object for WebSocket handlers
                # Extract additional session info from event payload
                user_level = int(event.payload.get("level", AccessLevel.NOT_LOGGED_IN))
                authenticated = event.payload.get("authenticated", False)
                provider_user_id = event.payload.get("user_id", event.payload.get("cloudm_user_id", ""))

                request_dict = {
                    "request": {
                        "content_type": "application/json",
                        "headers": {},
                        "method": "WEBSOCKET",
                        "path": path,
                        "query_params": {},
                        "form_data": None,
                        "body": None,
                    },
                    "session": {
                        "SiID": session_id,
                        "level": user_level,
                        "spec": "ws",
                        "user_name": user_id or "anonymous",
                        "user_id": user_id,
                        "session_id": session_id,
                        "provider_user_id": provider_user_id,
                        "validated": authenticated,
                        "anonymous": not authenticated,
                    },
                    "session_id": session_id,
                }
                request = RequestData.from_dict(request_dict)

                result = await self._call_handler(
                    handler,
                    payload=payload,
                    session=session,
                    conn_id=conn_id,
                    request=request,
                )

                if result and isinstance(result, dict):
                    await self.app.ws_send(conn_id, result)

            except Exception as e:
                self._logger.error(f"on_message handler error: {e}", exc_info=True)
                try:
                    await self.app.ws_send(conn_id, {
                        "type": "error",
                        "message": str(e),
                    })
                except Exception:
                    pass

    async def handle_ws_disconnect(self, event: Event):
        """Handle WebSocket disconnect event."""
        conn_id = event.payload.get("conn_id")
        user_id = event.payload.get("user_id", "")

        self._logger.debug(f"WS Disconnect: {conn_id}")

        for handler_id, handlers in self.app.websocket_handlers.items():
            handler = handlers.get("on_disconnect")
            if handler:
                try:
                    session = {"connection_id": conn_id, "user_id": user_id}
                    await self._call_handler(handler, session=session, conn_id=conn_id)
                except Exception as e:
                    self._logger.error(f"on_disconnect handler error: {e}", exc_info=True)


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
                if handler_id in self.app.websocket_handlers:
                    return handler_id
                # Also try case-insensitive match
                for registered_id in self.app.websocket_handlers:
                    if registered_id.lower() == handler_id.lower():
                        return registered_id
            else:
                # Short path: /ws/handler_name - search for matching handler
                handler_name = parts[1]
                for handler_id in self.app.websocket_handlers:
                    if handler_id.endswith(f"/{handler_name}"):
                        return handler_id

        return None

    def _get_handler_from_message(self, payload: dict) -> str | None:
        """Try to find handler based on message content.

        Looks for 'handler' field in the payload that specifies which handler to use.
        Also handles special HUD action messages.
        """
        handler = payload.get("handler")
        if handler and handler in self.app.websocket_handlers:
            return handler

        # Check for HUD action messages - route to internal handler
        msg_type = payload.get("type")
        if msg_type in ("widget_action", "get_widget", "get_widgets", "get_status"):
            return "__hud_internal__"

        return None

    async def _call_handler(self, handler: Callable, **kwargs) -> Any:
        """Call a handler function (sync or async)."""
        if asyncio.iscoroutinefunction(handler):
            return await handler(**kwargs)
        else:
            return handler(**kwargs)
