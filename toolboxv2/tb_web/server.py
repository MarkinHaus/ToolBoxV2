"""The web worker.

Copied from utils/workers/server_worker.py (specs.md §2).
"""
from __future__ import annotations

import asyncio
import inspect
import logging
import os
import socket
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Optional, Tuple

from aiohttp import WSCloseCode, web
from multidict import CIMultiDict

from toolboxv2.tb_logger import get_logger

from . import _wire, runs
from .access import AccessController, csrf_rejection, is_allowed_origin, is_localhost
from .api import ToolBoxHandler
from .auth import AuthHandler
from .live import LiveMixin
from .request import ParsedRequest, drop_temp_files, error_response, format_sse_event, json_response
from .session import SessionManager
from .ws import WebSocketMessageHandler, WSConnection, hub

logger = get_logger()

WS_PROTOCOL = "tb"                  # a client may offer ["tb", "tb.token.<token>"] (specs.md §5)
WS_TOKEN = "tb.token."
KEEPALIVE_S = 30            # quiet event streams, or a proxy in between closes them
MAX_WS_MESSAGE = 16 * 1024 * 1024
MAX_BODY = 64 * 1024 * 1024         # read into memory; uploads (multipart) go to disk
MAX_UPLOAD = 1536 * 1024 * 1024      # as in nginx.py
CLOSE_S = 5.0


class HTTPWorker(LiveMixin):
    """Sessions, access and the built-in endpoints."""

    # Auth endpoint paths
    AUTH_ENDPOINTS = {
        "/validateSession": "validate_session",
        "/IsValidSession": "is_valid_session",
        "/web/logoutS": "logout",
        "/api_user_data": "get_user_data",
        # OAuth Routes (Custom Auth)
        "/auth/discord/url": "get_discord_auth_url",
        "/auth/discord/callback": "discord_callback",
        "/auth/google/url": "get_google_auth_url",
        "/auth/google/callback": "google_callback",
        # Magic Link
        "/auth/magic/verify": "magic_link_verify",
    }

    # Client-Log level mapping (browser string → Python level)
    _CLIENT_LEVEL_MAP = {
        "DEBUG": logging.DEBUG,
        "INFO": logging.INFO,
        "WARN": logging.WARNING,
        "WARNING": logging.WARNING,
        "ERROR": logging.ERROR,
        "AUDIT": logging.INFO,  # audit entries go through INFO
    }

    def __init__(self, config, app):
        self.config, self._app = config, app
        self.worker_id = f"web-{os.getpid()}"
        self._audit_logger = getattr(app, "audit_logger", None)
        self._init_session_manager()
        self._access_controller = AccessController(config)
        self._auth_handler = AuthHandler(self._session_manager, app, config)
        self._toolbox_handler = ToolBoxHandler(app, config, self._access_controller, config.toolbox.api_prefix)
        self._sse_handler = ToolBoxHandler(app, config, self._access_controller, "/sse")

        # Request metrics
        self._metrics = {
            "requests_total": 0,
            "requests_success": 0,
            "requests_error": 0,
            "requests_auth": 0,
            "ws_messages_handled": 0,
            "latency_sum": 0.0,
        }

    def _init_session_manager(self):
        """Initialize session manager."""
        self._session_manager = SessionManager(
            cookie_secret=self.config.session.cookie_secret,
            cookie_name=self.config.session.cookie_name,
            cookie_max_age=self.config.session.cookie_max_age,
            cookie_secure=self.config.session.cookie_secure,
            cookie_httponly=self.config.session.cookie_httponly,
            cookie_samesite=self.config.session.cookie_samesite,
            app=self._app,
        )

        self.over = threading.Event()
        self._apply_device_trust()
        if self.config.environment != "production":
            threading.Thread(target=self._watch_device_trust, daemon=True, name="tb-web-trust").start()

    def _apply_device_trust(self):
        """The owner of this device, as the ToolBox side names it (specs.md §3)."""
        try:
            owner = None if self.config.environment == "production" else _wire.device_owner(self._app)
        except Exception as e:
            owner = None
            logger.warning(f"Device trust check failed: {type(e).__name__}")
        self._session_manager.enable_local_trust(owner)

    def _watch_device_trust(self):
        """Linking or removing the account works without a restart."""
        while not self.over.wait(2):
            self._apply_device_trust()

    def _is_auth_endpoint(self, path: str) -> bool:
        """Check if path is an auth endpoint."""
        return path in self.AUTH_ENDPOINTS

    async def _handle_auth_endpoint(self, request: ParsedRequest) -> Tuple:
        """Handle auth endpoint request."""
        handler_name = self.AUTH_ENDPOINTS.get(request.path)
        if not handler_name:
            return error_response("Unknown auth endpoint", 404, "NotFound")

        handler = getattr(self._auth_handler, handler_name, None)
        if not handler:
            return error_response("Handler not implemented", 501, "NotImplemented")

        self._metrics["requests_auth"] += 1
        return await handler(request)

    def _get_cors_headers(self, environ: Dict) -> Dict[str, str]:
        """Get CORS headers for the response."""
        origin = environ.get("HTTP_ORIGIN", "")
        if not is_allowed_origin(origin, environ):
            # SECURITY: never "*" — a foreign site must not read local responses
            # (e.g. /api/wizard/llm on 127.0.0.1:8467 returns API keys).
            return {}
        allow_origin = origin

        return {
            "Access-Control-Allow-Origin": allow_origin,
            "Access-Control-Allow-Methods": "GET, POST, PUT, DELETE, OPTIONS, PATCH",
            "Access-Control-Allow-Headers": "Content-Type, Authorization, X-Requested-With, Accept, Origin, X-Session-Token",
            "Access-Control-Allow-Credentials": "true",
            "Access-Control-Max-Age": "86400",
            "Vary": "Origin",
        }

    def session_of(self, environ: Dict):
        """Who is calling (specs.md §5)."""
        session = self._session_manager.get_session_from_request_sync(environ)
        if not session.anonymous and environ.get("HTTP_AUTHORIZATION", "").startswith("Bearer "):
            session.mark_dirty()                # gets a cookie too
        return session

    def is_admin(self, request: ParsedRequest) -> bool:
        return is_localhost(request.environ) or self._access_controller.get_user_level(request.session) == -1

    async def handle(self, request: ParsedRequest) -> Optional[Tuple]:
        """Built-in endpoints; None if none matches."""
        path = request.path
        if self._is_auth_endpoint(path):
            return await self._handle_auth_endpoint(request)
        if path == "/health":
            return self._handle_health(is_localhost(request.environ))
        if path == "/metrics" or path == "/live" or path.startswith("/live/"):
            if not self.is_admin(request):
                return error_response("Only for admins", 401 if request.session.anonymous else 403, "Forbidden")
            if path == "/metrics":
                return self._handle_metrics()
            if path in ("/live", "/live/"):
                return self._handle_live(request)
            if path == "/live/snapshot":
                return await asyncio.to_thread(self._handle_live_snapshot, request)
            if path.startswith("/live/mgr/"):
                return await asyncio.to_thread(self._handle_live_mgr, request)
        if path == "/api/ip":
            return self._handle_ip_request(request)
        if path == "/api/ping":
            return self._handle_ping_request()
        if path == "/api/geo":
            return await asyncio.to_thread(self._handle_geo_request, request)
        if path == "/api/client-logs":
            return self._handle_client_logs(request)
        if self._toolbox_handler.is_api_request(path):
            return await self._toolbox_handler.handle_api_call(request)
        if self._sse_handler.is_api_request(path):
            return self._as_sse(await self._sse_handler.handle_api_call(request))
        return None

    @staticmethod
    def _as_sse(answer: Tuple) -> Tuple:
        """A function that returns one value becomes a stream with one event."""
        status, headers, body = answer
        if status != 200 or not isinstance(body, bytes):
            return answer

        async def one():
            yield format_sse_event(body.decode("utf-8", "replace"))
            yield "event: stream_end\ndata: {}\n\n"
        return 200, {"Content-Type": "text/event-stream", "Cache-Control": "no-cache",
                     "X-Accel-Buffering": "no"}, one()

    def finish(self, request: ParsedRequest, headers: Dict) -> None:
        cookie = self._session_manager.get_set_cookie_header(request.session)
        if cookie:
            headers["Set-Cookie"] = cookie
        headers.update(self._get_cors_headers(request.environ))

    def _handle_health(self, local: bool) -> Tuple:
        """Health check endpoint. Which process answers is only for this machine."""
        return json_response({
            "status": "healthy",
            **({"worker_id": self.worker_id, "pid": os.getpid()} if local else {}),
            "timestamp": time.time(),
        })

    def _handle_metrics(self) -> Tuple:
        """Metrics endpoint."""
        avg_latency = 0
        if self._metrics["requests_total"] > 0:
            avg_latency = self._metrics["latency_sum"] / self._metrics["requests_total"]

        metrics = {
            "worker_id": self.worker_id,
            "requests_total": self._metrics["requests_total"],
            "requests_success": self._metrics["requests_success"],
            "requests_error": self._metrics["requests_error"],
            "requests_auth": self._metrics["requests_auth"],
            "ws_messages_handled": self._metrics["ws_messages_handled"],
            "avg_latency_ms": avg_latency * 1000,
        }

        metrics["ws_connections"] = hub().conns.connection_count

        return json_response(metrics)

    def _handle_ip_request(self, request: ParsedRequest) -> Tuple:
        """API für /api/ip"""
        return json_response({"ip": request.client_ip})

    def _handle_ping_request(self) -> Tuple:
        """API für /api/ping (Antwortet sofort für Latenzmessung)"""
        return json_response({"status": "pong", "timestamp": time.time()})

    def _handle_geo_request(self, request: ParsedRequest) -> Tuple:
        """API für /api/geo - Ersetzt deine alte get_location() Logik."""
        ip = request.client_ip
        geo_data = self._get_geo_locally(ip=ip)

        # Rückgabe als Dictionary wie gewünscht
        return json_response({
            "ip": ip,
            **geo_data
        })

    def _get_geo_locally(self, ip: str) -> dict:
        """Sucht die Location lokal in der MMDB Datei ohne externe API."""
        # Pfad aus config oder default
        db_path = getattr(self.config, "geoip_db_path", "data/GeoLite2-City.mmdb")

        default_data = {"city": "Unknown", "region": "Unknown", "country": "Unknown"}

        if ip in ["127.0.0.1", "localhost", "::1"] or ip.startswith("192.168."):
            return {"city": "Local", "region": "LAN", "country": "Internal"}

        try:
            import geoip2.database
            with geoip2.database.Reader(db_path) as reader:
                response = reader.city(ip)
                return {
                    "city": response.city.name or "Unknown",
                    "region": response.subdivisions.most_specific.name or "Unknown",
                    "country": response.country.name or "Unknown"
                }
        except Exception as e:
            logger.debug(f"Local GeoIP failed (check if .mmdb exists): {e}")
            return default_data

    def _handle_client_logs(self, request: ParsedRequest) -> Tuple:
        """POST /api/client-logs — ingest browser logs into the server logging pipeline.

        Accepts JSON body:
            { "logs": [ { type, timestamp, level, source, message, url, ... }, ... ] }

        Consent filtering happens client-side; this endpoint trusts the batch
        and caps at 200 entries per request to prevent abuse.
        """
        if request.method != "POST":
            return error_response("Method not allowed", 405, "MethodNotAllowed")

        logs = (request.json_data or {}).get("logs")
        if not logs or not isinstance(logs, list):
            return json_response({"status": "ok", "ingested": 0})

        client_ip = request.client_ip
        session = request.session
        session_id = session.session_id if session else ""
        user_name = ""
        if session and hasattr(session, "user_name"):
            user_name = session.user_name or ""

        ingested = 0
        audit_db = getattr(self, "_audit_logger", None)

        for entry in logs[:200]:
            if not isinstance(entry, dict):
                continue

            entry_type = entry.get("type", "log")
            level_str = str(entry.get("level", "INFO")).upper()
            py_level = self._CLIENT_LEVEL_MAP.get(level_str, logging.INFO)
            message = repr(str(entry.get("message", "")))[1:-1]         # one entry stays one line
            client_ts = entry.get("timestamp", "")
            page_url = entry.get("url", "")

            if entry_type == "audit":
                # Route audit entries through AuditLogger if available
                action = "client." + str(entry.get("action", "CLIENT_EVENT"))      # never looks like ours
                resource = entry.get("resource", page_url)
                status = entry.get("status", "SUCCESS")
                details = entry.get("details")

                if audit_db:
                    audit_db.log_action(
                        user_id=user_name or session_id or client_ip,
                        action=action,
                        resource=resource,
                        status=status,
                        details={
                            **(details if isinstance(details, dict) else {}),
                            "source": "browser",
                            "client_ip": client_ip,
                            "client_ts": client_ts,
                        },
                    )
                else:
                    # Fallback: log as structured INFO
                    logger.info(
                        "[CLIENT:AUDIT] %s %s %s",
                        action, resource, status,
                        extra={
                            "source": "browser",
                            "entry_type": "audit",
                            "client_ip": client_ip,
                            "session_id": session_id,
                            "user_name": user_name,
                            "action": action,
                            "resource": resource,
                            "audit_status": status,
                            "details": details,
                            "client_ts": client_ts,
                        },
                    )
            else:
                # Regular log entry
                logger.log(
                    py_level,
                    "[CLIENT] %s",
                    message,
                    extra={
                        "source": "browser",
                        "entry_type": "log",
                        "client_ip": client_ip,
                        "session_id": session_id,
                        "user_name": user_name,
                        "page_url": page_url,
                        "client_ts": client_ts,
                    },
                )

            ingested += 1

        return json_response({"status": "ok", "ingested": ingested})


def make_environ(r: web.Request, body, size: int, behind_proxy: bool) -> Dict:
    """The WSGI-style dict the copied code reads."""
    peer = r.transport.get_extra_info("peername") or ("", 0)
    env = {"REQUEST_METHOD": r.method, "SCRIPT_NAME": "", "PATH_INFO": r.path, "QUERY_STRING": r.query_string,
           "SERVER_PROTOCOL": "HTTP/1.1", "REMOTE_ADDR": peer[0].removeprefix("::ffff:"),
           "REMOTE_PORT": str(peer[1]), "wsgi.url_scheme": r.scheme, "wsgi.input": body,
           "CONTENT_TYPE": r.headers.get("Content-Type", ""), "CONTENT_LENGTH": str(size),
           "tb.behind_proxy": behind_proxy}
    for k, v in r.headers.items():
        k = k.upper().replace("-", "_")
        if k not in ("CONTENT_TYPE", "CONTENT_LENGTH"):
            env["HTTP_" + k] = v
    return env


class Server:
    """One port for HTTP, WS and SSE. Handlers run in the loop pools, never in this loop."""

    def __init__(self, handler, sock: socket.socket):
        self.handler, self.worker, self._sock = handler, handler.worker, sock
        self.effective_host, self.effective_port = sock.getsockname()[:2]
        self.loop = asyncio.new_event_loop()
        self._pool = ThreadPoolExecutor(max(32, self.worker.config.http_worker.max_concurrent),
                                        thread_name_prefix="tb-web")
        self._ws = WebSocketMessageHandler(self.worker._app, handler._app, self.worker._access_controller)
        self._closing, self._busy, self._sockets = False, 0, set()
        self._ready, self._over = threading.Event(), threading.Event()
        self._error: Optional[BaseException] = None
        self._thread = threading.Thread(target=self._main, daemon=True, name="tb-web-server")

    def start(self) -> "Server":
        self._thread.start()
        self._ready.wait()
        if self._error:
            raise self._error
        return self

    def run(self) -> None:
        """Block until close(); short waits keep Ctrl+C alive on Windows."""
        while not self._over.wait(0.5):
            pass

    def close(self) -> None:
        """Refuse new requests, give running ones 5 s, close WS with 1001."""
        if self._over.is_set() or self.loop.is_closed():
            return
        asyncio.run_coroutine_threadsafe(self._shutdown(), self.loop)
        self._over.wait(CLOSE_S + 5)

    def _main(self) -> None:
        asyncio.set_event_loop(self.loop)
        try:
            self.loop.run_until_complete(self._open())
        except BaseException as e:
            self._error = e
            self._over.set()
            return
        finally:
            self._ready.set()
        self.loop.run_forever()
        self.loop.close()
        self._over.set()

    async def _open(self) -> None:
        async def no_version(_r, resp):
            resp.headers["Server"] = "tb_web"

        app = web.Application()
        app.on_response_prepare.append(no_version)
        app.router.add_route("*", "/{path:.*}", self._answer)
        self._runner = web.AppRunner(app, access_log=None, shutdown_timeout=0.5)
        await self._runner.setup()
        self._site = web.SockSite(self._runner, self._sock)
        await self._site.start()

    async def _shutdown(self) -> None:
        if self._closing:
            return
        self._closing = True
        self._runner.server and self._site._server.close()
        end = self.loop.time() + CLOSE_S
        while self._busy and self.loop.time() < end:
            await asyncio.sleep(0.02)
        if self._sockets:
            await asyncio.wait([asyncio.ensure_future(
                ws.close(code=WSCloseCode.GOING_AWAY, message=b"server shuts down"))
                for ws in self._sockets], timeout=2)
        self.worker.over.set()
        await self._runner.cleanup()
        self._pool.shutdown(wait=False, cancel_futures=True)
        self.loop.stop()

    # ------------------------------------------------------------------ HTTP and SSE

    def _stopped(self, r: web.Request) -> Optional[web.Response]:
        """app.gate(environ) -> None or (status, headers, body): asked before everything else, static files included."""
        gate = getattr(self.handler._app, "gate", None)
        answer = gate(make_environ(r, None, 0, self.worker.config.behind_proxy)) if gate else None
        return answer and web.Response(status=answer[0], headers=answer[1], body=answer[2])

    async def _answer(self, r: web.Request) -> web.StreamResponse:
        if self._closing:
            return web.Response(status=503, text="server shuts down", headers={"Connection": "close"})
        if (stopped := self._stopped(r)) is not None:
            return stopped
        if r.headers.get("Upgrade", "").lower() == "websocket":
            return await self._websocket(r)
        self._busy += 1
        counted, environ = True, {}
        limit = MAX_UPLOAD if r.headers.get("Content-Type", "").lower().startswith("multipart/form-data") else MAX_BODY
        try:
            with tempfile.SpooledTemporaryFile(1024 * 1024) as body:
                size = 0
                async for chunk in r.content.iter_chunked(65536):
                    size += len(chunk)
                    if size > limit:
                        return web.Response(status=413, headers={"Connection": "close"},
                                            text=f"More than {limit >> 20} MB in one request. "
                                                 "Send files as multipart/form-data")
                    body.write(chunk)
                body.seek(0)
                environ = make_environ(r, body, size, self.worker.config.behind_proxy)
                status, headers, out, loop = await self.loop.run_in_executor(
                    self._pool, self.handler.dispatch, environ)
            if isinstance(out, str):
                out = out.encode()
            if isinstance(out, (bytes, bytearray)):
                h = CIMultiDict(headers)
                h.popall("Content-Length", None)
                return web.Response(status=status, headers=h, body=out)
            self._busy -= 1                             # a stream does not hold up close()
            counted = False
            return await self._stream(r, status, headers, out, loop, environ["tb.session"])
        finally:
            self._busy -= counted
            drop_temp_files(environ)

    async def _stream(self, r, status, headers, out, loop, session) -> web.StreamResponse:
        resp = web.StreamResponse(status=status, headers=CIMultiDict(headers))
        await resp.prepare(r)
        sse = headers.get("Content-Type", "").startswith("text/event-stream")
        user = session.user_id if session.is_authenticated else ""
        if inspect.isasyncgen(out):
            pull = lambda: asyncio.wrap_future(asyncio.run_coroutine_threadsafe(_next(out, user), loop))   # noqa: E731
            end = lambda: asyncio.run_coroutine_threadsafe(out.aclose(), loop)                       # noqa: E731
        else:
            if isinstance(out, tuple):                  # ("__file_stream__", file, _)
                file = out[1]
                out = iter(lambda: file.read(65536) or _END, _END)
                end = file.close
            else:
                end = getattr(out, "close", lambda: None)
            pull = lambda: self.loop.run_in_executor(self._pool, _next_sync, out, user)              # noqa: E731
        waiting, quiet = None, 0
        try:
            while not self._closing:
                waiting = waiting or asyncio.ensure_future(pull())
                done, _ = await asyncio.wait((waiting,), timeout=1)
                if r.transport is None or r.transport.is_closing():
                    break                               # the browser is gone
                if not done:
                    quiet += 1
                    if sse and quiet % KEEPALIVE_S == 0:
                        await resp.write(b": keepalive\n\n")
                    continue
                chunk, waiting, quiet = waiting.result(), None, 0
                if chunk is _END:
                    break
                await resp.write(chunk if isinstance(chunk, bytes) else str(chunk).encode())
        except ConnectionError:
            pass
        except Exception as e:
            logger.error(f"stream {r.path}: {type(e).__name__}: {e}", exc_info=True)
        finally:
            if waiting is not None:
                waiting.cancel()
            try:
                end()
            except ValueError:                          # sync generator still at work: ends with its next step
                pass
        return resp

    # ------------------------------------------------------------------ WS

    async def _websocket(self, r: web.Request) -> web.WebSocketResponse:
        environ = make_environ(r, None, 0, self.worker.config.behind_proxy)
        offered = [p.strip() for p in r.headers.get("Sec-WebSocket-Protocol", "").split(",") if p.strip()]
        token = next((p[len(WS_TOKEN):] for p in offered if p.startswith(WS_TOKEN)), "")
        if token and not environ.get("HTTP_AUTHORIZATION"):
            environ["HTTP_AUTHORIZATION"] = f"Bearer {token}"
        if csrf_rejection({**environ, "REQUEST_METHOD": "POST"}):
            return web.Response(status=403, text="Cross-site request blocked")
        session = await self.loop.run_in_executor(self._pool, self.worker.session_of, environ)
        if (getattr(self.handler._app, "require_device_account", False)
                and await self.loop.run_in_executor(self._pool, _wire.needs_account)):
            return web.Response(status=403, text="account required")
        hit = self._ws.resolve(r.path, session, is_localhost(environ))
        if hit is None:
            return web.Response(status=404, text="no WebSocket handler here")
        handler_id, entry, params, refused = hit
        ws = web.WebSocketResponse(protocols=(WS_PROTOCOL,), heartbeat=30, max_msg_size=MAX_WS_MESSAGE)
        await ws.prepare(r)
        if refused:
            await ws.close(code=WSCloseCode.POLICY_VIOLATION, message=b"Unauthorized")
            return ws
        conn = WSConnection(conn_id=uuid.uuid4().hex, websocket=ws, user_id=session.user_id,
                            session_id=session.session_id, level=session.level,
                            authenticated=session.is_authenticated, loop=self.loop, outbox=asyncio.Queue(),
                            transport=r.transport)
        info = {"connection_id": conn.conn_id, "path": r.path, "params": params, "user_id": session.user_id,
                "session_id": session.session_id, "level": session.level,
                "authenticated": session.is_authenticated, "local": is_localhost(environ)}
        if not hub().conns.add(conn):
            await ws.close(code=WSCloseCode.TRY_AGAIN_LATER, message=b"too many connections")
            return ws
        self._sockets.add(ws)
        writer = asyncio.ensure_future(self._write(conn))
        if await self.loop.run_in_executor(self._pool, self.worker._session_manager.is_revoked, session):
            conn.send(None)                             # signed out while this connection was opening
        route = self.handler._app.resolve_ws_route(r.path)
        name = route[0].path if route else handler_id   # "" on /ws: each message names its handler
        accepted = False
        try:
            accepted = await self._in_pool(self._ws.connect(conn, entry, info), info, name)
            if not accepted:
                await ws.close(code=WSCloseCode.POLICY_VIOLATION, message=b"rejected by the handler")
            async for m in ws:
                if m.type in (web.WSMsgType.TEXT, web.WSMsgType.BINARY):
                    self.worker._metrics["ws_messages_handled"] += 1
                    await self._in_pool(self._ws.message(conn, entry, info, m.data, session), info,
                                        name or self._ws.handler_of(m.data))
        except Exception as e:
            logger.error(f"WS {r.path}: {type(e).__name__}: {e}", exc_info=True)
            await ws.close(code=WSCloseCode.INTERNAL_ERROR)
        finally:
            hub().conns.remove(conn.conn_id)
            self._sockets.discard(ws)
            writer.cancel()
            if conn.closing:
                await asyncio.wait([conn.closing])      # returning earlier would cut its close frame off
            if accepted:
                await self._in_pool(self._ws.disconnect(conn, entry, info), info, name)
        return ws

    def _in_pool(self, coro, info, name):
        """One loop per handler: a queue or lock it creates works in all its calls and connections."""
        async def as_user():
            runs.current_user.set(info["user_id"] if info["authenticated"] else "")
            return await coro
        fut, _ = self.handler.ws_pool.submit(as_user(), key=name)
        return asyncio.wrap_future(fut)

    @staticmethod
    async def _write(conn: WSConnection) -> None:
        while True:
            data = await conn.outbox.get()
            try:
                await conn.websocket.send_str(data)
                conn.sent(len(data))
            except ConnectionError:
                return


_END = object()


async def _next(gen, user):
    runs.current_user.set(user)
    return await anext(gen, _END)


def _next_sync(gen, user):
    runs.current_user.set(user)
    return next(gen, _END)
