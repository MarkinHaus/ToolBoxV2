"""The web worker.

Copied from utils/workers/server_worker.py (specs.md §2).
"""
from __future__ import annotations

class HTTPWorker:
    """HTTP Worker with raw WSGI application and auth endpoints."""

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

    def __init__(
        self,
        worker_id: str,
        config,
        app=None,
    ):
        self._server = None
        self.worker_id = worker_id
        self.config = config
        self._app = app
        self._toolbox_handler: ToolBoxHandler | None = None
        self._auth_handler: AuthHandler | None = None
        self._access_controller: AccessController | None = None
        self._ws_handler: WebSocketMessageHandler | None = None
        self._session_manager = None
        self._account_sync_stop = None  # threading.Event of the account-sync thread
        self._event_manager: ZMQEventManager | None = None
        self._executor: ThreadPoolExecutor | None = None
        self._running = False
        self._event_loop = None
        self._event_loop_thread = None

        # Request metrics
        self._metrics = {
            "requests_total": 0,
            "requests_success": 0,
            "requests_error": 0,
            "requests_auth": 0,
            "requests_denied": 0,
            "ws_messages_handled": 0,
            "latency_sum": 0.0,
        }

    def _init_toolbox(self):
        """Initialize ToolBoxV2 app."""
        if self._app is not None:
            return

        if sys.platform == "win32":
            asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

        try:
            from ..system.getting_and_closing_app import get_app
            instance_id = f"{self.config.toolbox.instance_id}_{self.worker_id}"
            self._app = get_app(name=instance_id, from_="HTTPWorker")
            self._audit_logger = self._app.audit_logger
            logger.info(f"ToolBoxV2 initialized: {instance_id}")
        except Exception as e:
            logger.error(f"ToolBoxV2 init failed: {e}")
            raise

    def _init_session_manager(self):
        """Initialize session manager."""
        from ..workers.session import SessionManager

        secret = self.config.session.cookie_secret or os.getenv("TOKEN_SECRET", os.getenv("TB_COOKIE_SECRET"))
        if not secret:
            if self.config.environment == "production":
                raise ValueError("Cookie secret required in production!")
            secret = "dev_secret_" + "x" * 40

        self._session_manager = SessionManager(
            cookie_secret=secret,
            cookie_name=self.config.session.cookie_name,
            cookie_max_age=self.config.session.cookie_max_age,
            cookie_secure=self.config.session.cookie_secure,
            cookie_httponly=self.config.session.cookie_httponly,
            cookie_samesite=self.config.session.cookie_samesite,
            app=self._app,
        )

        # Device trust (WP1 K2): profile local/developer + linked device account.
        self._init_device_trust()

    def _init_device_trust(self):
        """Boot-time device trust; outside production also starts the trust-revalidate
        watcher (once per process), so a profile chosen later (first-run wizard) and
        linking or removing the account take effect without a restart."""
        import threading
        watch = self.config.environment != "production"
        stamp = self._trust_stamp() if watch else None
        self._apply_device_trust()
        if watch and not any(t.name == "trust-revalidate" for t in threading.enumerate()):
            threading.Thread(target=self._trust_revalidate_loop, args=(stamp,),
                             daemon=True, name="trust-revalidate").start()

    def _trust_stamp(self):
        """Inputs of local_trust_provider: device_owner.json and the manifest (profile)."""
        from toolboxv2.tb_manifest import manifest_file
        from toolboxv2.mods.CloudM.auth.device_account import device_owner_file

        def _mtime(path):
            try:
                return path.stat().st_mtime
            except OSError:
                return None  # file absent
        return (_mtime(device_owner_file(self._app)),
                _mtime(manifest_file()))

    def _apply_device_trust(self):
        """THE one place that switches device trust and account-sync on or off
        (called at boot and by trust-revalidate when the account file changes)."""
        try:
            from toolboxv2.mods.CloudM.auth.device_account import local_trust_provider
            provider = local_trust_provider(self._app, self.config.environment == "production")
        except Exception as e:
            provider = None
            logger.warning(f"Device trust check failed: {type(e).__name__}")
        self._session_manager.enable_local_trust(provider)
        if provider:
            logger.info(f"Device trust on for {provider.get('username', '')}")
            self._start_account_sync()
        else:
            logger.info("Device trust off (no device account or not a local profile)")
            if self._account_sync_stop is not None:
                self._account_sync_stop.set()

    def _start_account_sync(self):
        """Teil 10: periodic account sync (once per process, 30 s delay, 600 s cycle);
        ends when _account_sync_stop is set."""
        import threading
        if any(t.name == "account-sync" for t in threading.enumerate()):
            return
        stop = self._account_sync_stop = threading.Event()

        def _account_sync_loop():
            from toolboxv2.mods.CloudM.LiveSync.data_api_sync import sync_all
            if stop.wait(30):
                return
            while True:
                try:
                    asyncio.run(sync_all(self._app))
                except Exception as e:
                    logger.warning(f"account-sync failed: {type(e).__name__}")
                if stop.wait(600):
                    return

        threading.Thread(target=_account_sync_loop, daemon=True,
                         name="account-sync").start()

    def _trust_revalidate_loop(self, last):
        """WP3 A6b/A5: re-apply device trust when account file or manifest change."""
        while True:
            time.sleep(2)
            m = self._trust_stamp()
            if m == last:
                continue
            last = m
            try:
                self._apply_device_trust()
            except Exception as e:
                logger.warning(f"trust revalidate failed: {type(e).__name__}")

    def _init_access_controller(self):
        """Initialize access controller."""
        self._access_controller = AccessController(self.config)

    def _init_auth_handler(self):
        """Initialize auth handler."""
        self._auth_handler = AuthHandler(
            self._session_manager,
            self._app,
            self.config,
        )

    async def _init_event_manager(self):
        """Initialize ZeroMQ event manager and WS bridge."""
        from toolboxv2.utils.workers.event_manager import ZMQEventManager
        await self._app.load_all_mods_in_file()
        self._event_manager = ZMQEventManager(
            worker_id=self.worker_id,
            pub_endpoint=self.config.zmq.pub_endpoint,
            sub_endpoint=self.config.zmq.sub_endpoint,
            req_endpoint=self.config.zmq.req_endpoint,
            rep_endpoint=self.config.zmq.rep_endpoint,
            http_to_ws_endpoint=self.config.zmq.http_to_ws_endpoint,
            cluster_secret=getattr(self.config.zmq, "cluster_secret", ""),
            heartbeat_period_s=getattr(self.config.zmq, "heartbeat_period_s", 1.0),
            heartbeat_timeout_s=getattr(self.config.zmq, "heartbeat_timeout_s", 3.0),
            takeover_jitter_max_s=getattr(self.config.zmq, "takeover_jitter_max_s", 0.5),
            status_period_s=getattr(self.config.zmq, "status_period_s", 5.0),
            topology_broadcast_period_s=getattr(
                self.config.zmq, "topology_broadcast_period_s", 2.0
            ),
        )
        # Provide HTTP-side status info before start() so first WORKER_STATUS is complete
        self._event_manager.set_status_providers(
            worker_type="HTTP",
            route_provider=self._list_http_routes,
        )
        await self._event_manager.start()

        from toolboxv2.utils.workers.ws_bridge import install_ws_bridge
        ws_bridge = install_ws_bridge(self._app, self._event_manager, self.worker_id)

        # NotificationSystem mit WebSocket Bridge verbinden
        from toolboxv2.utils.extras.notification import setup_web_notifications
        setup_web_notifications(ws_bridge)
        logger.info("[HTTP] NotificationSystem linked to WebSocket Bridge")

        self._ws_handler = WebSocketMessageHandler(
            self._app, self._event_manager, self._access_controller
        )

        self._register_event_handlers()

    def _register_event_handlers(self):
        """Register ZMQ event handlers."""
        from toolboxv2.utils.workers.event_manager import Event, EventType

        @self._event_manager.on(EventType.CONFIG_RELOAD)
        async def handle_config_reload(event):
            logger.info("Config reload requested")
            self._access_controller._load_config()

        @self._event_manager.on(EventType.SHUTDOWN)
        async def handle_shutdown(event):
            logger.info("Shutdown requested")
            self._running = False

        @self._event_manager.on(EventType.WS_CONNECT)
        async def handle_ws_connect(event: Event):
            logger.info(
                f"[HTTP] Received WS_CONNECT event: conn_id={event.payload.get('conn_id')}, path={event.payload.get('path')}")
            if self._ws_handler:
                await self._ws_handler.handle_ws_connect(event)
            else:
                logger.warning("[HTTP] No WS handler configured!")

        @self._event_manager.on(EventType.WS_MESSAGE)
        async def handle_ws_message(event: Event):
            logger.info(
                f"[HTTP] Received WS_MESSAGE event: conn_id={event.payload.get('conn_id')}, data={str(event.payload.get('data', ''))[:100]}...")
            self._metrics["ws_messages_handled"] += 1
            if self._ws_handler:
                await self._ws_handler.handle_ws_message(event)
            else:
                logger.warning("[HTTP] No WS handler configured!")

        @self._event_manager.on(EventType.WS_DISCONNECT)
        async def handle_ws_disconnect(event: Event):
            logger.info(f"[HTTP] Received WS_DISCONNECT event: conn_id={event.payload.get('conn_id')}")
            if self._ws_handler:
                await self._ws_handler.handle_ws_disconnect(event)
            else:
                logger.warning("[HTTP] No WS handler configured!")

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
        }

    def wsgi_app(self, environ: Dict, start_response: Callable) -> List[bytes]:
        """Raw WSGI application entry point."""
        start_time = time.time()
        self._metrics["requests_total"] += 1

        try:
            # Handle CORS preflight requests
            if environ.get("REQUEST_METHOD") == "OPTIONS":
                cors_headers = self._get_cors_headers(environ)
                status_line = "204 No Content"
                response_headers = [(k, v) for k, v in cors_headers.items()]
                start_response(status_line, response_headers)
                return [b""]

            blocked = csrf_rejection(environ)
            if blocked:
                status, headers, body = blocked
                start_response(f"{status} Forbidden", list(headers.items()))
                return [body]

            # Add session to environ
            if self._session_manager:
                session = self._session_manager.get_session_from_request_sync(environ)

                # Bearer token fallback for cross-origin requests (e.g. Tauri).
                # Cookie is set on worker origin (localhost:5000) but requests come
                # from tauri.localhost — cookie not sent. Fall back to JWT in header.
                if (not session or session.anonymous) and environ.get("HTTP_AUTHORIZATION", "").startswith(
                    "Bearer "):
                    bearer_token = environ["HTTP_AUTHORIZATION"][7:]
                    try:
                        valid, jwt_session = self._session_manager.verify_session_token(bearer_token)
                        if valid and jwt_session:
                            session = jwt_session
                            session.mark_dirty()
                    except Exception as e:
                        logger.debug(f"Bearer fallback failed: {e}")

                environ["tb.session"] = session

            # Parse request - mit upload temp directory aus app config
            upload_temp_dir = None
            if self._app and hasattr(self._app, 'data_dir'):
                upload_temp_dir = os.path.join(self._app.data_dir, 'uploads', 'temp')
            request = parse_request(environ, upload_temp_dir=upload_temp_dir)

            # Route request
            if self._is_auth_endpoint(request.path):
                # Auth endpoints
                status, headers, body = self._run_async(
                    self._handle_auth_endpoint(request)
                )
            elif request.path == "/health":
                status, headers, body = self._handle_health()
            elif request.path == "/metrics":
                status, headers, body = self._handle_metrics()
            elif request.path == "/live" or request.path == "/live/":
                status, headers, body = self._handle_live(request)
            elif request.path == "/live/snapshot":
                status, headers, body = self._handle_live_snapshot(request)
            elif request.path.startswith("/live/mgr/"):
                status, headers, body = self._handle_live_mgr(request)
            elif request.path == "/api/ip":
                status, headers, body = self._handle_ip_request(request)
            elif request.path == "/api/ping":
                status, headers, body = self._handle_ping_request()
            elif request.path == "/api/geo":
                status, headers, body = self._handle_geo_request(request)
            elif request.path == "/api/client-logs":
                status, headers, body = self._handle_client_logs(request)
            elif self._toolbox_handler and self._toolbox_handler.is_api_request(request.path):
                # API endpoints
                status, headers, body = self._run_async(
                    self._toolbox_handler.handle_api_call(request)
                )
            else:
                status, headers, body = error_response("Not Found", 404, "NotFound")

            # Update session cookie if needed
            if self._session_manager and request.session:
                cookie_header = self._session_manager.get_set_cookie_header(request.session)
                if cookie_header:
                    headers["Set-Cookie"] = cookie_header

            # Add CORS headers to all responses
            cors_headers = self._get_cors_headers(environ)
            headers.update(cors_headers)

            # Build response
            status_line = f"{status} {HTTPStatus(status).phrase}"
            response_headers = [(k, v) for k, v in headers.items()]

            start_response(status_line, response_headers)

            self._metrics["requests_success"] += 1
            self._metrics["latency_sum"] += time.time() - start_time
            import inspect

            if isinstance(body, bytes):
                return [body]

            # NEU: File streaming mit wsgi.file_wrapper
            elif isinstance(body, tuple) and len(body) == 3 and body[0] == "__file_stream__":
                _, file_obj, req_environ = body
                # Nutze wsgi.file_wrapper für optimiertes sendfile() wenn verfügbar
                if 'wsgi.file_wrapper' in req_environ:
                    return req_environ['wsgi.file_wrapper'](file_obj, 65536)
                else:
                    # Fallback: Generator-basiertes Streaming
                    return self._file_iterator(file_obj)

            elif inspect.isasyncgen(body):
                if not self._event_loop:
                    # Fallback if loop is missing (shouldn't happen in worker)
                    logger.error("Cannot stream: No event loop available")
                    return [b"Error: Internal Event Loop Missing"]

                return AsyncGenToSyncIter(body, self._event_loop)
            elif isinstance(body, Generator):
                return body
            else:
                return [str(body).encode()]

        except Exception as e:
            logger.error(f"Request error: {e}")
            traceback.print_exc()
            self._metrics["requests_error"] += 1

            # Add CORS headers even to error responses
            cors_headers = self._get_cors_headers(environ)
            status_line = "500 Internal Server Error"
            response_headers = [("Content-Type", "application/json")] + [(k, v) for k, v in cors_headers.items()]
            start_response(status_line, response_headers)

            return [json.dumps({"error": "InternalError", "message": str(e)}).encode()]

    def _run_async(self, coro) -> Any:
        """Run async coroutine from sync context using the background event loop."""
        # Use the background event loop thread if available
        if self._event_loop and self._event_loop.is_running():
            # Schedule coroutine in the background event loop and wait for result
            future = asyncio.run_coroutine_threadsafe(coro, self._event_loop)
            try:
                # Wait for result with timeout
                return future.result(timeout=self.config.http_worker.timeout or 30)
            except Exception as e:
                logger.error(f"Async run error (threadsafe): {e}")
                raise
        else:
            # Fallback: create new event loop for this thread
            try:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                try:
                    return loop.run_until_complete(coro)
                finally:
                    loop.close()
            except Exception as e:
                try:
                    self._app.run_bg_task(coro)
                except Exception:
                    logger.error(f"Async run error (fallback): {e}")
                    raise

    def _file_iterator(self, file_obj, chunk_size: int = 65536):
        """Generator für File-Streaming als WSGI Fallback.

        Args:
            file_obj: Geöffnetes File-Object
            chunk_size: Größe der Chunks (default 64KB)

        Yields:
            bytes chunks
        """
        try:
            while True:
                chunk = file_obj.read(chunk_size)
                if not chunk:
                    break
                yield chunk
        finally:
            file_obj.close()

    def _handle_health(self) -> Tuple:
        """Health check endpoint."""
        return json_response({
            "status": "healthy",
            "worker_id": self.worker_id,
            "pid": os.getpid(),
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
            "requests_denied": self._metrics["requests_denied"],
            "ws_messages_handled": self._metrics["ws_messages_handled"],
            "avg_latency_ms": avg_latency * 1000,
        }

        if self._event_manager:
            metrics["zmq"] = self._event_manager.get_metrics()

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
        geo_data = get_location(ip)
        if 'city' not in geo_data:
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
            level_str = entry.get("level", "INFO").upper()
            py_level = self._CLIENT_LEVEL_MAP.get(level_str, logging.INFO)
            message = entry.get("message", "")
            client_ts = entry.get("timestamp", "")
            page_url = entry.get("url", "")

            if entry_type == "audit":
                # Route audit entries through AuditLogger if available
                action = entry.get("action", "CLIENT_EVENT")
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
