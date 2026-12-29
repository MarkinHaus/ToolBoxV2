"""/api/<Mod>/<function>.

Copied from utils/workers/server_worker.py (specs.md §2).
"""
from __future__ import annotations

import functools
import inspect
import mimetypes
import os
from typing import Dict, Tuple

from . import _wire
from .access import AccessController, AccessLevel, is_cross_site
from .request import ParsedRequest, error_response, fault, html_response, json_response, redirect_response

from toolboxv2.tb_logger import get_logger

logger = get_logger()




@functools.lru_cache(maxsize=4)
def _inner_parameters(app_class) -> frozenset:
    """Named parameters of App.a_run_any: they steer the call and are not arguments of the function."""
    return frozenset(n for n, p in inspect.signature(app_class.a_run_any).parameters.items()
                     if p.kind is p.POSITIONAL_OR_KEYWORD and n != "self")


class ToolBoxHandler:
    """Handler for ToolBoxV2 module calls with access control."""

    def __init__(self, app, config, access_controller: AccessController, api_prefix: str = "/api"):
        self.app = app
        self.config = config
        self.access_controller = access_controller
        self.api_prefix = api_prefix

    def is_api_request(self, path: str) -> bool:
        return path.startswith(self.api_prefix + "/")

    def parse_api_path(self, path: str) -> Tuple[str | None, str | None]:
        """Parse /api/Module/function into (module, function)."""
        stripped = path[len(self.api_prefix):].strip("/")
        if not stripped:
            return None, None
        parts = stripped.split("/", 1)
        if len(parts) == 1:
            return parts[0], None
        return parts[0], parts[1]

    async def _is_exported(self, module_name: str, function_name: str) -> bool:
        """Is this function marked api=True? Loads the module first, as a_run_function does."""
        if function_name not in self.app.functions.get(module_name, {}):
            try:
                mod = self.app.get_mod(module_name)
            except ValueError:      # no such module
                return False
            if hasattr(mod, "async_initialized") and not mod.async_initialized:
                await mod
        data = self.app.functions.get(module_name, {}).get(function_name)
        return isinstance(data, dict) and data.get("api") is True

    async def handle_api_call(
        self,
        request: ParsedRequest,
    ) -> Tuple[int, Dict[str, str], bytes]:
        """Handle API call to ToolBoxV2 module with access control."""
        module_name, function_name = self.parse_api_path(request.path)

        if not module_name:
            return error_response("Missing module name", 400, "BadRequest")

        if not function_name:
            return error_response("Missing function name", 400, "BadRequest")

        # Access control check
        user_level = self.access_controller.get_user_level(request.session)
        allowed, error_msg = self.access_controller.check_access(
            module_name, function_name, user_level
        )

        if not allowed:
            logger.warning(
                f"Access denied: {module_name}.{function_name} "
                f"(user_level={user_level}): {error_msg}"
            )
            return error_response(error_msg, 401 if user_level == 0 else 403, "Forbidden")

        # Any method runs the function, so a link on a foreign page must not run it either.
        if (self.access_controller.required_level(module_name, function_name) != AccessLevel.NOT_LOGGED_IN
                and is_cross_site(request.environ or {})):
            return error_response("Cross-site request blocked", 403, "CSRFBlocked")

        # Build kwargs from request
        kwargs = {}

        if request.query_params:
            for k, v in request.query_params.items():
                kwargs[k] = v[0] if len(v) == 1 else v

        if request.form_data:
            kwargs.update(request.form_data)

        if request.json_data and isinstance(request.json_data, dict):
            kwargs.update(request.json_data)

        # NEU: Files als kwargs übergeben (UploadedFile Objekte)
        if request.files:
            kwargs["files"] = request.files

        # a_run_any has parameters of its own (args_, ...); a caller could drop the request with them.
        if inner := sorted(kwargs.keys() & _inner_parameters(type(self.app))):
            return error_response(f"Reserved parameter: {inner[0]}", 400, "BadRequest")

        # Only functions exported with api=True are reachable from outside.
        if not await self._is_exported(module_name, function_name):
            return error_response(f"Not found: {module_name}.{function_name}", 404, "NotFound")

        # Add request context - convert to RequestData object for modules
        request_dict = request.to_toolbox_request()
        kwargs["request"] = _wire.request_type().from_dict(request_dict)

        try:
            result = await self.app.a_run_any(
                (module_name, function_name),
                get_results=True,
                **kwargs
            )
            # result.print(show=True)
            data = self._process_result(result, request)
            return data
        except Exception as e:
            return fault(e, request, f"API call {module_name}.{function_name}")

    def _process_result(self, result, request: ParsedRequest) -> Tuple:
        """Process ToolBoxV2 Result into HTTP response."""
        if result is None:
            return json_response({"status": "ok"})

        # Check if Result object
        if hasattr(result, "is_error") and hasattr(result, "get"):
            if result.is_error():
                status = getattr(result.info, "exec_code", 500)
                if status <= 0:
                    status = 500
                return error_response(
                    getattr(result.info, "help_text", "Error"),
                    status
                )

            # Check result type
            data_type = getattr(result.result, "data_type", "")
            data = result.get()

            if data_type == "stream":
                # Data structure from Result.stream():
                # { "type": "stream", "generator": async_gen, "content_type": "...", "headers": {...} }
                stream_info = data

                headers = stream_info.get("headers", {}).copy()
                content_type = stream_info.get("content_type", "text/event-stream")

                headers["Content-Type"] = content_type
                # Ensure no buffering for SSE
                if content_type == "text/event-stream":
                    headers["Cache-Control"] = "no-cache"
                    headers["X-Accel-Buffering"] = "no"

                # Return tuple: (status, headers, async_generator)
                # The wsgi_app method will wrap the async_generator
                return (200, headers, stream_info.get("generator"))

            if data_type == "html":
                return html_response(data, status=getattr(result.info, "exec_code", 200) or 200)

            if data_type == "special_html":
                html_data = data.get("html", "")
                extra_headers = data.get("headers", {})
                return html_response(html_data, headers=extra_headers)

            if data_type == "redirect":
                return redirect_response(data, getattr(result.info, "exec_code", 302))

            # NEU: file_path - Streaming direkt aus Datei
            if data_type == "file_path":
                if not isinstance(data, str) or not os.path.isfile(data):
                    return error_response(f"File not found: {data}", 404, "NotFound")

                info = getattr(result.result, "data_info", "")
                # Parse filename aus data_info (Format: "filename=xyz.pdf")
                filename = os.path.basename(data)
                if info and "filename=" in info:
                    filename = info.split("filename=", 1)[1].strip()

                # Content-Type ermitteln
                content_type, _ = mimetypes.guess_type(data)
                content_type = content_type or "application/octet-stream"

                file_size = os.path.getsize(data)

                headers = {
                    "Content-Type": content_type,
                    "Content-Length": str(file_size),
                    "Content-Disposition": f'attachment; filename="{filename}"',
                }

                # File streaming - nutze wsgi.file_wrapper wenn verfügbar
                file_obj = open(data, 'rb')

                # Markiere als streaming file für wsgi_app
                return (200, headers, ("__file_stream__", file_obj, request.environ))

            if data_type == "file":
                import base64
                # Legacy: base64 encoded file data
                file_data = base64.b64decode(data) if isinstance(data, str) else data
                info = getattr(result.result, "data_info", "")
                filename = info.replace("File download: ", "") if info else "download"

                # Content-Type ermitteln
                content_type, _ = mimetypes.guess_type(filename)
                content_type = content_type or "application/octet-stream"

                return (
                    200,
                    {
                        "Content-Type": content_type,
                        "Content-Length": str(len(file_data)),
                        "Content-Disposition": f'attachment; filename="{filename}"',
                    },
                    file_data
                )

            # Binary data response (Result.binary())
            if data_type == "binary":
                # data ist dict: {"data": bytes, "content_type": str, "filename": str|None}
                if isinstance(data, dict):
                    binary_data = data.get("data", b"")
                    content_type = data.get("content_type", "application/octet-stream")
                    filename = data.get("filename")
                else:
                    # Fallback: data direkt als bytes
                    binary_data = data if isinstance(data, bytes) else str(data).encode()
                    content_type = "application/octet-stream"
                    filename = None

                headers = {
                    "Content-Type": content_type,
                    "Content-Length": str(len(binary_data)),
                }

                if filename:
                    headers["Content-Disposition"] = f'attachment; filename="{filename}"'

                return (200, headers, binary_data)

            # Default JSON response
            return json_response(result.as_dict())

        # Plain data
        if isinstance(result, (dict, list)):
            return json_response(result)

        if isinstance(result, str):
            if result.strip().startswith("<"):
                return html_response(result)
            return json_response({"result": result})

        return json_response({"result": str(result)})
