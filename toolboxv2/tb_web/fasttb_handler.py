#!/usr/bin/env python3
"""
fasttb_handler.py - Request Dispatcher for FastTB

Resolves routes, injects parameters via inspect.signature,
and bridges between WSGI environ and FastTB endpoint handlers.

Integration points:
  1. server.Server — HTTP, WS and SSE on one port (specs.md §4)
  2. as_wsgi_app() — for callers with a WSGI server of their own, without WS
"""

import asyncio
import contextvars
import inspect
import os
import threading
import time
from concurrent.futures import TimeoutError as FutureTimeout       # not the built-in one before 3.11
from http import HTTPStatus
from typing import Any, Callable, Dict, List, Optional, Tuple

from toolboxv2.tb_logger import get_logger
from . import _wire, runs
from .access import csrf_rejection, is_localhost, is_open_name
from .errors import WebError
from .request import (
    ParsedRequest,
    drop_temp_files,
    fault,
    json_response,
    html_response,
    error_response,
    redirect_response,
    parse_request,
)
from .session import SessionData

logger = get_logger()
_inject_style = contextvars.ContextVar("tb_web_inject_style", default=True)     # of the app that answers

def _file_iter(file_obj, chunk_size: int = 65536):
    """Generator for streaming a file object as WSGI response body."""
    try:
        while True:
            chunk = file_obj.read(chunk_size)
            if not chunk:
                break
            yield chunk
    finally:
        file_obj.close()


def _async_gen_to_sync(async_gen, loop):
    """Convert async generator to sync iterator for WSGI streaming.

    Each __next__ blocks the WSGI thread until the next chunk arrives.
    This is unavoidable with WSGI — SSE streams occupy one thread each.

    To prevent thread starvation:
    - the server's thread count should be set high enough (50-100)
    - SSE streams should be finite (not infinite)
    - For high-concurrency SSE, use serve() instead

    Timeout per chunk: 30s. Sends SSE keepalive comment on timeout
    to prevent proxy/browser disconnect.
    """
    import asyncio

    aiter = async_gen.__aiter__()
    CHUNK_TIMEOUT = 30

    def _gen():
        while True:
            try:
                future = asyncio.run_coroutine_threadsafe(
                    aiter.__anext__(), loop
                )
                data = future.result(timeout=CHUNK_TIMEOUT)

                if isinstance(data, str):
                    yield data.encode("utf-8")
                elif isinstance(data, bytes):
                    yield data
                else:
                    yield str(data).encode("utf-8")

            except StopAsyncIteration:
                return
            except (TimeoutError, FutureTimeout):
                yield b": keepalive\n\n"
            except GeneratorExit:
                # Client disconnected — cancel the async generator
                future = asyncio.run_coroutine_threadsafe(
                    aiter.aclose(), loop
                )
                try:
                    future.result(timeout=2)
                except Exception:
                    pass
                return
            except Exception as e:
                import logging
                logging.getLogger(__name__).error(f"SSE stream error: {e}")
                return

    return _gen()

def _maybe_inject_style(html_str: str) -> str:
    """Inject Paper CSS into HTML responses that lack TBJS web_context.

    Skips injection if:
    - Not a string or empty
    - inject_style globally disabled
    - HTML already contains TBJS markers (tbjs-main, TB.init, web_context)
    - HTML already has substantial user CSS (>200 chars in a <style> block
      that isn't from _SHARED_CSS / ftb-wrap)

    Injects: fonts + main.css + paper.css + data-style="paper" on <html>.
    """
    if not html_str or not isinstance(html_str, str):
        return html_str

    if not _inject_style.get():
        return html_str

    lower = html_str[:3000].lower()

    # Already has TBJS — don't touch
    if any(m in lower for m in ("tbjs-main", "tb.init", "web_context", "tbjs.js")):
        return html_str

    # Already has substantial user styling (not our own ftb- classes)
    if "<style>" in lower:
        style_start = lower.index("<style>") + 7
        style_end = lower.find("</style>", style_start)
        if style_end == -1:
            style_end = len(lower)
        style_content = html_str[style_start:style_end]
        # Our own defaults use .ftb- prefixed classes — don't count those
        if len(style_content) > 200 and ".ftb-" not in style_content[:100]:
            return html_str

    from .fasttb_pages import _MAIN_CSS, _PAPER_CSS, _FONTS

    style_block = f"{_FONTS}\n<style>{_MAIN_CSS}</style>\n<style>{_PAPER_CSS}</style>\n"

    # Ensure data-style="paper" on <html>
    if "<html" in html_str:
        if 'data-style=' not in html_str[:500]:
            html_str = html_str.replace("<html", '<html data-style="paper"', 1)
    else:
        # No <html> tag — wrap minimally
        html_str = '<html data-style="paper">\n' + html_str

    # Inject before </head>
    if "</head>" in html_str:
        return html_str.replace("</head>", style_block + "</head>", 1)

    # Inject before <body>
    if "<body" in html_str:
        idx = html_str.index("<body")
        return html_str[:idx] + "<head>" + style_block + "</head>\n" + html_str[idx:]

    # No head/body — prepend after <html>
    idx = html_str.index(">", html_str.index("<html")) + 1
    return html_str[:idx] + "\n<head>" + style_block + "</head>\n" + html_str[idx:]

def _is_hashed_filename(path: str) -> bool:
    """Check if filename contains a content hash (e.g. main-5d3f7ed2.js).

    Hashed files are immutable and can be cached forever.
    """
    import os
    import re
    name = os.path.basename(path)
    return bool(re.search(r'[-_.][0-9a-f]{6,}\.', name))

class _LoopPool:
    """Pool of asyncio event loops, each on its own daemon thread.

    Request coroutines are spread across N loops via least-pending dispatch.
    A single blocking / CPU-bound `async def` handler then occupies only ONE
    loop instead of freezing every request on a shared loop. The GIL still
    serializes CPU work, so heavy handlers slow others — but the app stays
    responsive instead of dead-locking. For true CPU-bound work, offload to a
    process pool inside the handler (FastTB.run_cpu)."""

    def __init__(self, size: int):
        self._loops: List[asyncio.AbstractEventLoop] = []
        self._pending: List[int] = []
        self._keys: Dict[Any, int] = {}
        self._lock = threading.Lock()
        for i in range(max(1, size)):
            loop = asyncio.new_event_loop()
            threading.Thread(target=loop.run_forever, daemon=True,
                             name=f"fasttb-loop-{i}").start()
            self._loops.append(loop)
            self._pending.append(0)

    def submit(self, coro, key=None):
        """Schedule coro on the least-busy loop, or with a key always on the same one. Returns (Future, loop)."""
        with self._lock:
            i = self._keys.setdefault(key, len(self._keys) % len(self._loops)) if key is not None else (
                min(range(len(self._loops)), key=self._pending.__getitem__))
            self._pending[i] += 1
        loop = self._loops[i]
        fut = asyncio.run_coroutine_threadsafe(coro, loop)
        fut.add_done_callback(lambda _f, k=i: self._release(k))
        return fut, loop

    def _release(self, k: int):
        with self._lock:
            self._pending[k] = max(0, self._pending[k] - 1)

    def shutdown(self):
        """Stop all dispatch loops; their daemon threads exit when the loop stops."""
        for loop in self._loops:
            try:
                loop.call_soon_threadsafe(loop.stop)
            except Exception:
                pass

REQUEST_TIMEOUT = 15  # seconds a request waits for its handler


class FastTBHandler:
    """Dispatch engine for FastTB routes.

    Responsibilities:
      - Match incoming path+method to a registered Route
      - Inspect handler signature and inject the right parameters
      - Convert return values to WSGI-compatible (status, headers, body) tuples
    """

    def __init__(self, fast_tb_app):
        """
        Args:
            fast_tb_app: FastTB instance with registered routes
        """
        from .fasttb import FastTB
        self._app: FastTB = fast_tb_app

    # Device-account duty exemptions: assets of the account/login page, the pages
    # that show the right page themselves and the link flow. While first_run (no
    # profile yet) needs_account is false, so wizard profile/save stay open then.
    _ACCOUNT_EXEMPT_PREFIXES = ("/web/", "/dist/")
    _ACCOUNT_EXEMPT_PATHS = frozenset({
        ("GET", "/favicon.ico"), ("GET", "/health"),
        ("GET", "/"), ("GET", "/account"), ("GET", "/setup"),
        ("GET", "/api/wizard/state"), ("GET", "/api/account/status"),
        ("POST", "/api/account/start"),
    })

    @classmethod
    def _is_account_exempt(cls, request: ParsedRequest) -> bool:
        return (request.path.startswith(cls._ACCOUNT_EXEMPT_PREFIXES)
                or (request.method.upper(), request.path) in cls._ACCOUNT_EXEMPT_PATHS)

    @staticmethod
    def _is_login_asset(path: str) -> bool:
        """Files the login page needs. Never says yes to a route of the app."""
        return (path.startswith(("/web/", "/vendors-", "/main-"))
                or path in ("/helper.html", "/index.html", "/favicon.ico"))

    def _needs_login(self, request: ParsedRequest, match) -> bool:
        """specs.md §5: route, then app, then localhost or a function named open*."""
        if request.session is not None and request.session.is_authenticated:
            return False
        if match is None and self._is_login_asset(request.path) and not self._app.static_auth(request.path):
            return False
        for auth in (match[0].auth if match else self._app.static_auth(request.path), self._app.auth):
            if auth is not None:
                return auth
        return not (is_localhost(request.environ) or (match and is_open_name(match[0].handler.__name__)))

    def _account_missing(self, request: ParsedRequest) -> Optional[Tuple]:
        """Device-account duty (apps with require_device_account, i.e. local_ui):
        profile local/developer without a linked device account -> everything
        except the link flow is closed. State: first_run.onboarding_state()."""
        if (not getattr(self._app, "require_device_account", False) or self._is_account_exempt(request)
                or not _wire.needs_account()):
            return None
        if request.method.upper() == "GET" and "text/html" in request.headers.get("accept", "").lower():
            return redirect_response("/account", 302)
        return json_response({"error": "account required"}, status=403)

    def has_route(self, path: str, method: str) -> bool:
        """Check if FastTB can handle this path+method."""
        return self._app.has_route(path, method)

    async def handle_request(
        self,
        request: ParsedRequest,
    ) -> Tuple[int, Dict[str, str], bytes]:
        """Resolve route, inject params, execute handler, format response.

        Also serves static files from mounted directories.
        """
        mounted = self._app.mount_of(request.path)
        if mounted.get("local_only") and not is_localhost(request.environ or {}):
            return error_response("Only from this machine", 403, "Forbidden")
        match = self._app.resolve_route(request.path, request.method)
        if self._needs_login(request, match):
            # Browser -> login page with the way back; everything else -> JSON 401
            if "text/html" in request.headers.get("accept", "").lower():
                self._app._ensure_web_mounted()
                from urllib.parse import quote
                query = (request.environ or {}).get("QUERY_STRING", "")
                back = quote(request.path + (f"?{query}" if query else ""), safe="/")
                return redirect_response(f"/web/assets/login.html?next={back}", 302)
            return error_response("Authentication required", 401, "Unauthorized")

        if blocked := self._account_missing(request):
            return blocked

        result = match

        # Static file check (GET only)
        if result is None and request.method.upper() == "GET":
            static_path = self._app.resolve_static(request.path)
            if static_path is not None:
                status, headers, body = self._serve_static_file(static_path)
                if mounted.get("contained"):
                    headers["Cache-Control"] = "no-cache"   # the next version has the same address
                return status, headers, body

        if result is None:
            return error_response("Not Found", 404, "NotFound")

        route, path_params = result

        try:
            kwargs = self._build_kwargs(route.handler, request, path_params)
            return await self._execute_and_format(route.handler, kwargs)

        except Exception as e:
            return fault(e, request, f"FastTB handler {route.name}")

    # =========================================================================
    # Parameter Injection
    # =========================================================================

    def _build_kwargs(
        self,
        handler: Callable,
        request: ParsedRequest,
        path_params: Dict[str, str],
    ) -> Dict[str, Any]:
        """Inspect handler signature and build kwargs.

        Resolution order for each parameter name:
          1. "request" / type-hint ParsedRequest -> inject ParsedRequest
          2. "session" / type-hint SessionData   -> inject request.session
          3. Path parameter (from URL regex)      -> inject as str
          4. Query parameter                      -> inject from query_params
          5. Body field (from json_data)           -> inject from json_data
        """
        sig = inspect.signature(getattr(handler, '__wrapped__', handler))
        kwargs: Dict[str, Any] = {}

        for param_name, param in sig.parameters.items():
            # Skip self for bound methods
            if param_name == "self":
                continue

            # Skip *args and **kwargs — not injectable
            if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
                continue

            annotation = param.annotation
            has_default = param.default is not inspect.Parameter.empty

            # 1. Request injection
            if param_name == "request" or annotation is ParsedRequest:
                kwargs[param_name] = request
                continue

            # 2. Session injection
            if param_name == "session" or annotation is SessionData:
                kwargs[param_name] = request.session or SessionData()
                continue

            # 3. Path parameters
            if param_name in path_params:
                kwargs[param_name] = self._coerce(path_params[param_name], annotation)
                continue

            # 4. Query parameters
            if param_name in request.query_params:
                vals = request.query_params[param_name]
                raw = vals[0] if len(vals) == 1 else vals
                kwargs[param_name] = self._coerce(raw, annotation)
                continue

            # 5. JSON body fields
            if request.json_data and isinstance(request.json_data, dict):
                if param_name in request.json_data:
                    kwargs[param_name] = request.json_data[param_name]
                    continue

            # 6. Form data fields
            if request.form_data and param_name in request.form_data:
                kwargs[param_name] = self._coerce(request.form_data[param_name], annotation)
                continue

            # 7. Default or skip
            if has_default:
                continue  # inspect.signature handles default

            # Missing required parameter
            return self._missing_param_error(param_name)

        return kwargs

    @staticmethod
    def _coerce(value: str, annotation) -> Any:
        """Coerce string value to annotated type."""
        if annotation is inspect.Parameter.empty or annotation is str:
            return value
        try:
            if annotation is int:
                return int(value)
            if annotation is float:
                return float(value)
            if annotation is bool:
                return value.lower() in ("true", "1", "yes")
        except (ValueError, TypeError):
            pass
        except AttributeError:          # a list or a file
            pass
        return value

    @staticmethod
    def _missing_param_error(param_name: str):
        """Return error dict that _execute_and_format will detect."""
        raise ValueError(f"Missing required parameter: {param_name}")

    # =========================================================================
    # Execution & Response Formatting
    # =========================================================================

    async def _execute_and_format(
        self,
        handler: Callable,
        kwargs: Dict[str, Any],
    ) -> Tuple[int, Dict[str, str], bytes]:
        """Execute handler and convert return value to response tuple."""
        import functools

        # Call handler (async or sync)
        if asyncio.iscoroutinefunction(handler):
            result = await handler(**kwargs)
        else:
            result = await asyncio.to_thread(functools.partial(handler, **kwargs))

        return self._format_result(result)

    @staticmethod
    def _format_result(result) -> Tuple[int, Dict[str, str], bytes]:
        """Convert handler return value to (status, headers, body).

        Supported return types:
          - tuple(status, headers, body)  -> pass through (body can be generator/async gen)
          - tuple(status, data)           -> json with status
          - Result object                 -> delegate to _format_tb_result
          - dict / list                   -> json_response(200)
          - str starting with '<'         -> html_response
          - str                           -> json {"result": str}
          - None                          -> json {"status": "ok"}
          - bytes                         -> raw binary
          - async generator / generator   -> streaming body (SSE or raw)
        """
        if result is None:
            return json_response({"status": "ok"})

        # Explicit tuple: (status, headers, body)
        if isinstance(result, tuple):
            if len(result) == 3:
                status, headers, body = result
                if body is None or isinstance(body, (dict, list)):
                    data = json_response(body)
                    return status, {**data[1], **(headers or {})}, data[2] if body is not None else b""
                return result
            if len(result) == 2:
                status, data = result
                if isinstance(data, dict):
                    return json_response(data, status=status)
                return (status, {"Content-Type": "text/plain"}, str(data).encode())

        # ToolBoxV2 Result object (has is_error/get/result attributes)
        if hasattr(result, "is_error") and hasattr(result, "get") and hasattr(result, "result"):
            return FastTBHandler._format_tb_result(result)

        # Dict or list -> JSON
        if isinstance(result, (dict, list)):
            return json_response(result)

        # String
        if isinstance(result, str):
            if result.strip().startswith("<"):
                return html_response(_maybe_inject_style(result))
            return json_response({"result": result})

        # Bytes
        if isinstance(result, bytes):
            return (200, {"Content-Type": "application/octet-stream"}, result)

        # Async generator or generator — return as streaming body
        # The wsgi_app layer handles wrapping these
        if inspect.isasyncgen(result) or inspect.isgenerator(result):
            return (200, {"Content-Type": "application/octet-stream"}, result)

        # Fallback
        return json_response({"result": str(result)})

    @staticmethod
    def _format_tb_result(result) -> Tuple[int, Dict[str, str], Any]:
        """Convert a ToolBoxV2 Result object to (status, headers, body).

        Handles: stream, html, special_html, redirect, file_path, file, binary, json.
        """
        import mimetypes as _mt
        import os as _os

        if result.is_error():
            status = getattr(result.info, "exec_code", 500)
            if status <= 0:
                status = 500
            return error_response(
                getattr(result.info, "help_text", "Error"), status
            )

        data_type = getattr(result.result, "data_type", "")
        data = result.get()

        # Streaming (SSE or raw)
        if data_type == "stream":
            stream_info = data
            headers = stream_info.get("headers", {}).copy()
            content_type = stream_info.get("content_type", "text/event-stream")
            headers["Content-Type"] = content_type
            if content_type == "text/event-stream":
                headers.setdefault("Cache-Control", "no-cache")
                headers.setdefault("X-Accel-Buffering", "no")
            return (200, headers, stream_info.get("generator"))

        if data_type == "html":
            return html_response(_maybe_inject_style(data), status=getattr(result.info, "exec_code", 200) or 200)

        if data_type == "special_html":
            return html_response(data.get("html", ""), headers=data.get("headers", {}))

        if data_type == "redirect":
            code = getattr(result.info, "exec_code", 302)
            return (code, {"Location": data, "Content-Type": "text/plain"}, b"")

        if data_type == "file_path":
            if not isinstance(data, str) or not _os.path.isfile(data):
                return error_response(f"File not found: {data}", 404, "NotFound")

            info_str = getattr(result.result, "data_info", "")
            filename = _os.path.basename(data)
            if info_str and "filename=" in info_str:
                filename = info_str.split("filename=", 1)[1].strip()

            ct, _ = _mt.guess_type(data)
            ct = ct or "application/octet-stream"
            size = _os.path.getsize(data)

            headers = {
                "Content-Type": ct,
                "Content-Length": str(size),
                "Content-Disposition": f'attachment; filename="{filename}"',
            }
            # Return file_obj — wsgi_app handles streaming via file_wrapper
            return (200, headers, ("__file_stream__", open(data, "rb"), {}))

        if data_type == "file":
            import base64
            file_data = base64.b64decode(data) if isinstance(data, str) else data
            info_str = getattr(result.result, "data_info", "")
            filename = info_str.replace("File download: ", "") if info_str else "download"
            ct, _ = _mt.guess_type(filename)
            ct = ct or "application/octet-stream"
            return (200, {
                "Content-Type": ct,
                "Content-Length": str(len(file_data)),
                "Content-Disposition": f'attachment; filename="{filename}"',
            }, file_data)

        if data_type == "binary":
            if isinstance(data, dict):
                bd = data.get("data", b"")
                ct = data.get("content_type", "application/octet-stream")
                fn = data.get("filename")
            else:
                bd = data if isinstance(data, bytes) else str(data).encode()
                ct = "application/octet-stream"
                fn = None
            headers = {"Content-Type": ct, "Content-Length": str(len(bd))}
            if fn:
                headers["Content-Disposition"] = f'attachment; filename="{fn}"'
            return (200, headers, bd)

        # Default: JSON serialization of the full Result
        return json_response(result.as_dict() if hasattr(result, "as_dict") else {"result": str(data)})

    # =========================================================================
    # Static File Serving
    # =========================================================================

    @staticmethod
    def _serve_static_file(file_path: str) -> Tuple[int, Dict[str, str], bytes]:
        """Serve a static file with correct content-type.

        Args:
            file_path: Absolute path to the file (already validated by resolve_static)

        Returns:
            (status, headers, body)
        """
        import mimetypes
        content_type, _ = mimetypes.guess_type(file_path)
        content_type = content_type or "application/octet-stream"

        try:
            with open(file_path, "rb") as f:
                body = f.read()
        except OSError as e:
            return error_response(str(e), 500)

        headers = {
            "Content-Type": content_type,
            "Content-Length": str(len(body)),
            "Cache-Control": "public, max-age=31536000, immutable"
            if _is_hashed_filename(file_path)
            else "public, max-age=3600",
        }
        return (200, headers, body)

    # =========================================================================
    # Dispatch: FastTB routes, built-in endpoints, static files, 404 (specs.md §4)
    # =========================================================================

    def setup(self, config=None, app=None) -> "FastTBHandler":
        """Everything a request needs. Opens no port."""
        from .fasttb_pages import register_defaults
        from .server import HTTPWorker
        from .settings import load
        from .ws import hub

        config = config or load()
        app = _wire.app(app or self._app.app_instance)
        self._app.app_instance = app
        self.worker = HTTPWorker(config, app)
        hub().install(app)
        if self._app.serve_login_assets:
            self._app.mount_dist()
        size = int(os.getenv("TB_FASTTB_LOOPS", "0")) or (os.cpu_count() or 4)
        self.pool, self.ws_pool = _LoopPool(size), _LoopPool(size)
        self._app._req_loop_pool, self._app._ws_loop_pool = self.pool, self.ws_pool
        register_defaults(self._app)
        return self

    async def _handle(self, request: ParsedRequest) -> Tuple:
        runs.current_user.set(request.session.user_id if request.session.is_authenticated else "")
        _inject_style.set(self._app.inject_style)
        get_static = request.method in ("GET", "HEAD")
        if ".." in request.path.replace("\\", "/").split("/"):
            return error_response("Not Found", 404, "NotFound")
        if self._app.resolve_route(request.path, request.method) is None:
            if blocked := self._account_missing(request):
                return blocked
            answer = await self.worker.handle(request)
            if answer is not None:
                return answer
            if not (get_static and self._app.resolve_static(request.path)):
                return error_response("Not Found", 404, "NotFound")
        return await self.handle_request(request)

    def dispatch(self, environ: Dict) -> Tuple:
        """Answer one request: (status, headers, body, loop). Blocks its thread, not a loop."""
        worker, metrics, start = self.worker, self.worker._metrics, time.time()
        metrics["requests_total"] += 1
        method, path = environ["REQUEST_METHOD"], environ.get("PATH_INFO", "/")
        if method == "OPTIONS" and not self._app.resolve_route(path, method):
            return 204, worker._get_cors_headers(environ), b"", None
        if blocked := csrf_rejection(environ):
            return (*blocked, None)
        loop = None
        try:
            environ["tb.session"] = worker.session_of(environ)
            request = parse_request(environ)
            if method == "HEAD" and not self._app.resolve_route(path, method):
                request.method = "GET"
            # functions of modules keep the limit of the manifest (workers.http.timeout)
            limit = REQUEST_TIMEOUT
            if not self._app.resolve_route(path, method):
                limit = None if path.startswith("/sse/") else max(limit, worker.config.http_worker.timeout)
            future, loop = self.pool.submit(self._handle(request))
            try:
                status, headers, body = future.result(timeout=limit)
            except (TimeoutError, FutureTimeout) as e:
                msg = f"{method} {path}: " + (f"TimeoutError: {e}" if future.done() else (
                    f"no answer within {limit} s, handler still running. "
                    "Move long work into @app.background and start it with app.runs.start."))
                logger.error(msg)
                status, headers, body = error_response(msg, 500, "HandlerTimeout")
            worker.finish(request, headers)
            metrics["requests_success"] += 1
            metrics["latency_sum"] += time.time() - start
            return status, headers, body, loop
        except Exception as e:
            logger.error(f"{method} {path}: {type(e).__name__}: {e}", exc_info=True)
            metrics["requests_error"] += 1
            status, headers, body = error_response(f"{type(e).__name__}, see the log of the server", 500)
            headers.update(worker._get_cors_headers(environ))
            return status, headers, body, loop

    def as_wsgi_app(self, config=None, app=None, enable_ws: bool | None = None) -> Callable:
        """WSGI callable without WS, for callers that bring their own server."""
        if enable_ws:
            raise WebError("WSGI cannot carry WebSockets. Use app.serve(...): HTTP, WS and SSE on one port")
        if self._app._ws_routes:
            logger.warning(f"{self._app.title}: as_wsgi_app() leaves its WebSocket routes out. Use app.serve(...)")
        self.setup(config, app)

        def wsgi(environ, start_response):
            if self.worker.config.behind_proxy and environ.get("REMOTE_ADDR") in ("127.0.0.1", "::1"):
                environ["tb.behind_proxy"] = True
            try:
                status, headers, body, loop = self.dispatch(environ)
            except BaseException:
                drop_temp_files(environ)
                raise
            start_response(f"{status} {HTTPStatus(status).phrase}", list(headers.items()))
            if isinstance(body, tuple) and len(body) == 3 and body[0] == "__file_stream__":
                return self._then_drop(_file_iter(body[1]), environ)
            if inspect.isasyncgen(body):
                return self._then_drop(_async_gen_to_sync(body, loop), environ)
            if inspect.isgenerator(body):
                return self._then_drop(body, environ)
            drop_temp_files(environ)
            return [body if isinstance(body, bytes) else str(body).encode()]
        return wsgi

    @staticmethod
    def _then_drop(stream, environ):
        """The stream may read an upload: its file goes when the stream has ended."""
        try:
            yield from stream
        finally:
            drop_temp_files(environ)

    def _start_hot_reload(self, app, config, get_loop_fn):
        """Start file watcher for hot-reload in development mode.

        Uses watchdog to monitor registered directories. On file change,
        broadcasts a reload command to all connected WS clients.

        Falls back to no-op if watchdog is not installed.
        """

        watch_dirs = list(self._app._watch_dirs)

        # Auto-add the directory of the main script
        import sys
        import os
        main_mod = sys.modules.get("__main__")
        if main_mod and hasattr(main_mod, "__file__") and main_mod.__file__:
            main_dir = os.path.dirname(os.path.abspath(main_mod.__file__))
            if main_dir not in watch_dirs:
                watch_dirs.append(main_dir)

        if not watch_dirs:
            logger.info("[FastTB] Hot-reload enabled but no directories to watch")
            return

        try:
            from watchdog.observers import Observer
            from watchdog.events import FileSystemEventHandler
        except ImportError:
            logger.warning(
                "[FastTB] Hot-reload enabled but watchdog not installed. "
                "Install with: pip install watchdog"
            )
            return

        WATCH_EXTENSIONS = {".py", ".js", ".css", ".html", ".jsx", ".ts", ".tsx", ".vue", ".svelte"}
        _last_reload = [0.0]  # debounce tracker
        app_ref = self._app

        class ReloadHandler(FileSystemEventHandler):
            def on_modified(self, event):
                self._handle(event)

            def on_created(self, event):
                self._handle(event)

            def _handle(self, event):
                import time
                if event.is_directory:
                    return

                ext = os.path.splitext(event.src_path)[1].lower()
                if ext not in WATCH_EXTENSIONS:
                    return

                path_str = event.src_path.replace("\\", "/")
                if any(skip in path_str for skip in ("__pycache__", ".git/", "node_modules/", ".pyc")):
                    return

                now = time.time()
                if now - _last_reload[0] < 0.5:
                    return
                _last_reload[0] = now

                rel_path = os.path.relpath(event.src_path)
                logger.info(f"[FastTB] File changed: {rel_path}")

                # For .py files: reload the module so new code is picked up
                if ext == ".py":
                    try:
                        self._reload_python_module(event.src_path)
                    except Exception as e:
                        logger.error(f"[HMR] reload error: {e}", exc_info=True)

                # Broadcast reload to all WS clients
                if hasattr(app, "ws_broadcast_all"):
                    loop = get_loop_fn()
                    asyncio.run_coroutine_threadsafe(
                        app.ws_broadcast_all({
                            "type": "hot_reload",
                            "file": rel_path,
                            "ext": ext,
                        }),
                        loop,
                    )

            def _exec_reload(self, filepath):
                """Reload a Python file by extracting only function/class definitions.

                Parses the file AST to find top-level function and class defs,
                then compiles and executes ONLY those — skipping all module-level
                side effects (server start, global assignments, etc.).
                """
                import ast
                import types

                main_mod = sys.modules.get("__main__")
                if not main_mod:
                    return None

                with open(filepath, "r", encoding="utf-8") as f:
                    source = f.read()

                try:
                    tree = ast.parse(source, filepath)
                except SyntaxError as e:
                    logger.error(f"[HMR] Syntax error in {filepath}: {e}")
                    return None

                # Extract only FunctionDef, AsyncFunctionDef, ClassDef at top level
                safe_nodes = []
                for node in tree.body:
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        safe_nodes.append(node)
                    elif isinstance(node, (ast.Import, ast.ImportFrom)):
                        safe_nodes.append(node)

                if not safe_nodes:
                    logger.debug(f"[HMR] No reloadable definitions in {filepath}")
                    return None

                # Build a new module with only the safe definitions
                new_tree = ast.Module(body=safe_nodes, type_ignores=[])
                ast.fix_missing_locations(new_tree)

                code = compile(new_tree, filepath, "exec")

                # Execute in a namespace that inherits existing globals
                namespace = dict(vars(main_mod))
                namespace["__name__"] = "__hmr_reload__"  # prevent if __name__=="__main__" blocks

                try:
                    exec(code, namespace)
                except Exception as e:
                    logger.error(f"[HMR] Exec error in {filepath}: {e}")
                    return None

                # Update __main__ with new definitions only
                updated = []
                for k, v in namespace.items():
                    if k.startswith("_"):
                        continue
                    old = getattr(main_mod, k, None)
                    if old is None:
                        continue
                    # Only update functions and classes, not instances or data
                    if isinstance(v, type) and isinstance(old, type):
                        setattr(main_mod, k, v)
                        updated.append(k)
                    elif callable(v) and callable(old) and not isinstance(old, type):
                        setattr(main_mod, k, v)
                        updated.append(k)

                # Return a namespace-like object for route updating
                result = types.SimpleNamespace(**{k: getattr(main_mod, k) for k in updated})
                logger.info(f"[HMR] Exec-reloaded {os.path.basename(filepath)}: {', '.join(updated) or 'nothing'}")
                return result

            def _reload_python_module(self, filepath):
                """Reload a Python module and update MinuBridge view classes.

                Preserves existing view state (ReactiveState values) while
                swapping in the new class definition (render, handlers).
                """
                import importlib

                # Find the module that corresponds to this file
                abs_path = os.path.abspath(filepath)
                target_module = None
                for name, mod in list(sys.modules.items()):
                    if name == "__main__":
                        continue  # Skip __main__ — reload would re-execute everything
                    mod_file = getattr(mod, "__file__", None)
                    if mod_file and os.path.abspath(mod_file) == abs_path:
                        target_module = mod
                        break

                if not target_module:
                    # For __main__ or unregistered modules: manually exec the file
                    # to get updated function/class definitions without full re-execute
                    logger.info(f"[HMR] Exec-reloading: {filepath}")
                    try:
                        reloaded = self._exec_reload(abs_path)
                    except Exception as e:
                        logger.error(f"[HMR] Exec-reload failed: {e}")
                        return
                else:
                    mod_name = target_module.__name__
                    logger.info(f"[HMR] Reloading module: {mod_name}")
                    try:
                        reloaded = importlib.reload(target_module)
                    except Exception as e:
                        logger.error(f"[HMR] Reload failed for {mod_name}: {e}")
                        return

                # Update MinuBridge view classes with new definitions

                bridge = getattr(app_ref, '_minu_bridge', None)
                if bridge:
                    for path, meta in bridge._view_registry.items():
                        old_class = meta["class"]
                        new_class = getattr(reloaded, old_class.__name__, None)

                        if new_class is None or new_class is old_class:
                            continue

                        logger.info(f"[HMR] Updating view class: {old_class.__name__} on {path}")
                        meta["class"] = new_class

                        # Hot-swap: update existing view instances with new methods
                        # while preserving their state
                        for sid, minu_session in bridge._sessions.items():
                            lookup_key = f"_path:{path}"
                            view = minu_session.get_view_by_key(lookup_key)
                            if view is None:
                                continue

                            # Preserve state values
                            saved_state = {}
                            for attr_name, state in view._state_attrs.items():
                                saved_state[attr_name] = state.value

                            # Swap the class — this updates render(), handlers etc.
                            view.__class__ = new_class

                            # Re-init state descriptors from new class
                            # (in case new states were added)
                            ReactiveState = getattr(sys.modules.get("toolboxv2.mods.Minu.core"), "ReactiveState", ())
                            for attr_name in dir(new_class):
                                if attr_name.startswith("_"):
                                    continue
                                class_attr = getattr(new_class, attr_name, None)
                                if isinstance(class_attr, ReactiveState):
                                    if attr_name in saved_state:
                                        # Existing state — restore value
                                        if attr_name in view._state_attrs:
                                            view._state_attrs[attr_name].value = saved_state[attr_name]
                                    else:
                                        # New state added in updated code
                                        new_state = ReactiveState(
                                            class_attr._value,
                                            path=f"{view._view_id}.{attr_name}"
                                        )
                                        new_state.bind(view)
                                        setattr(view, attr_name, new_state)
                                        view._state_attrs[attr_name] = new_state

                            logger.info(
                                f"[HMR] View {view._view_id} hot-swapped "
                                f"(preserved {len(saved_state)} states)"
                            )

                # Update FastTB route handlers with new function references
                for route in app_ref._routes:
                    old_handler = route.handler
                    # Check the original function (unwrap SSE wrapper etc.)
                    orig = getattr(old_handler, '__wrapped__', old_handler)
                    handler_name = getattr(orig, '__name__', '')

                    # Find matching function in reloaded module
                    new_fn = getattr(reloaded, handler_name, None)
                    if new_fn is None or new_fn is orig:
                        continue
                    if not callable(new_fn):
                        continue

                    # For SSE-wrapped handlers, re-wrap with new function
                    if hasattr(old_handler, '__wrapped__'):
                        old_handler.__wrapped__ = new_fn
                        logger.info(
                            f"[HMR] Updated wrapped route: {route.method} {route.path} → {handler_name}")
                    else:
                        route.handler = new_fn
                        logger.info(f"[HMR] Updated route: {route.method} {route.path} → {handler_name}")

                # Mark route index as dirty so next resolve picks up changes
                app_ref._index_dirty = True

        handler = ReloadHandler()
        observer = Observer()

        for d in watch_dirs:
            observer.schedule(handler, d, recursive=True)
            logger.info(f"[FastTB] Watching: {d}")

        observer.daemon = True
        observer.start()
        logger.info(f"[FastTB] Hot-reload active ({len(watch_dirs)} directories)")
