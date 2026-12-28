"""Request parsing and response helpers.

Copied from utils/workers/server_worker.py (specs.md §2).
"""
from __future__ import annotations

import json
import os
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs

try:
    from multipart import is_form_request, parse_form_data
    MULTIPART_AVAILABLE = True
except ImportError:
    MULTIPART_AVAILABLE = False

from toolboxv2.tb_logger import get_logger

logger = get_logger()


@dataclass
class UploadedFile:
    """Wrapper für hochgeladene Dateien."""
    filename: str
    content_type: str
    size: int
    temp_path: str  # Pfad zur temp Datei auf Disk
    field_name: str

    def read(self) -> bytes:
        """Liest gesamte Datei in Memory - Vorsicht bei großen Dateien!"""
        with open(self.temp_path, 'rb') as f:
            return f.read()

    def save_to(self, destination: str) -> str:
        """Verschiebt Datei zum Ziel. Gibt finalen Pfad zurück."""
        import shutil
        Path(destination).parent.mkdir(parents=True, exist_ok=True)
        shutil.move(self.temp_path, destination)
        return destination

    def copy_to(self, destination: str) -> str:
        """Kopiert Datei zum Ziel. Gibt finalen Pfad zurück."""
        import shutil
        Path(destination).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(self.temp_path, destination)
        return destination

    def stream(self, chunk_size: int = 65536):
        """Generator zum Streaming der Datei."""
        with open(self.temp_path, 'rb') as f:
            while chunk := f.read(chunk_size):
                yield chunk


@dataclass
class ParsedRequest:
    """Parsed HTTP request."""
    method: str
    path: str
    query_params: Dict[str, List[str]]
    headers: Dict[str, str]
    content_type: str
    content_length: int
    body: bytes
    form_data: Dict[str, Any] | None = None
    json_data: Any | None = None
    files: Dict[str, UploadedFile] = field(default_factory=dict)  # NEU: Uploaded files
    session: Any = None
    client_ip: str = "unknown"
    client_port: str = "unknown"
    environ: Dict = field(default_factory=dict)  # NEU: Original WSGI environ für file_wrapper

    @property
    def is_htmx(self) -> bool:
        return self.headers.get("hx-request", "").lower() == "true"

    @property
    def has_files(self) -> bool:
        """Prüft ob Files hochgeladen wurden."""
        return bool(self.files)

    def get_bearer_token(self) -> Optional[str]:
        """Extract Bearer token from Authorization header."""
        auth = self.headers.get("authorization", "")
        if auth.startswith("Bearer "):
            return auth[7:]
        return None

    def get_session_token(self) -> Optional[str]:
        """Get session token from body or Authorization header."""
        # From body (JSON)
        if self.json_data and isinstance(self.json_data, dict):
            token = self.json_data.get("session_token") or self.json_data.get("token") or self.json_data.get("Jwt_claim")
            if token:
                return token
        # From Authorization header
        return self.get_bearer_token()

    def get_user_id_from_body(self) -> Optional[str]:
        """Get user ID from body."""
        if self.json_data and isinstance(self.json_data, dict):
            return self.json_data.get("user_id") or self.json_data.get("cloudm_user_id") or self.json_data.get("Username")
        return None

    def to_toolbox_request(self) -> Dict[str, Any]:
        """Convert to ToolBoxV2 RequestData format."""
        # Files als serialisierbare Info (nicht die Objekte selbst)
        files_info = {}
        for name, uploaded_file in self.files.items():
            files_info[name] = {
                "filename": uploaded_file.filename,
                "content_type": uploaded_file.content_type,
                "size": uploaded_file.size,
                "temp_path": uploaded_file.temp_path,
            }

        return {
            "request": {
                "content_type": self.content_type,
                "headers": self.headers,
                "method": self.method,
                "path": self.path,
                "query_params": {k: v[0] if len(v) == 1 else v
                                 for k, v in self.query_params.items()},
                "form_data": self.form_data,
                "body": self.body.decode("utf-8", errors="replace") if self.body else None,
                "client_ip": self.client_ip,
                "files": files_info,  # NEU: File metadata
            },
            "session": self.session.to_dict() if self.session else {
                "SiID": "", "level": "0", "spec": "", "user_name": "anonymous",
            },
            "session_id": self.session.session_id if self.session else "",
        }


def parse_request(environ: Dict, upload_temp_dir: str = None) -> ParsedRequest:
    """Parse WSGI environ into structured request.

    Args:
        environ: WSGI environment dict
        upload_temp_dir: Temp directory for file uploads (default: system temp)
    """
    method = environ.get("REQUEST_METHOD", "GET")
    path = environ.get("PATH_INFO", "/")         # already decoded, once
    query_string = environ.get("QUERY_STRING", "")
    query_params = parse_qs(query_string, keep_blank_values=True)

    headers = {}
    for key, value in environ.items():
        if key.startswith("HTTP_"):
            headers[key[5:].replace("_", "-").lower()] = value
        elif key in ("CONTENT_TYPE", "CONTENT_LENGTH"):
            headers[key.replace("_", "-").lower()] = value

    content_type = environ.get("CONTENT_TYPE", "")
    try:
        content_length = int(environ.get("CONTENT_LENGTH", 0))
    except (ValueError, TypeError):
        content_length = 0

    body = b""
    form_data = None
    json_data = None
    files = {}

    # Multipart form-data (File Uploads) - MUSS VOR body read kommen!
    if MULTIPART_AVAILABLE and "multipart/form-data" in content_type:
        try:
            # Parse mit disk buffering für große Files
            # spool_limit: Files > 64KB werden auf Disk gespeichert
            # disk_limit: Max 1.5 GB pro Upload
            forms_multi, files_multi = parse_form_data(
                environ,
                charset='utf-8',
                disk_limit=int(1.5 * 1024 ** 3),  # 1.5 GB
                mem_limit=64 * 1024 ** 2,  # 64 MB total in memory
                memfile_limit=64 * 1024,  # 64 KB pro part bevor disk
            )

            # Forms in dict konvertieren
            form_data = {}
            for key in forms_multi:
                values = forms_multi.getall(key)
                form_data[key] = values[0] if len(values) == 1 else values

            # Files verarbeiten
            for key in files_multi:
                part = files_multi[key]
                if part.filename:  # Nur echte File-Uploads
                    # Temp file Pfad ermitteln
                    if isinstance(getattr(part.file, 'name', None), str):
                        temp_path = part.file.name
                    else:
                        # Fallback: in temp dir speichern
                        import tempfile
                        temp_dir = upload_temp_dir or tempfile.gettempdir()
                        Path(temp_dir).mkdir(parents=True, exist_ok=True)
                        temp_path = os.path.join(temp_dir, f"{uuid.uuid4()}_{Path(part.filename).name}")
                        part.save_as(temp_path)
                    # gone after the answer, unless the handler moved it (server.py)
                    environ.setdefault("tb.temp_files", []).append(temp_path)

                    files[key] = UploadedFile(
                        filename=part.filename,
                        content_type=part.content_type or 'application/octet-stream',
                        size=part.size,
                        temp_path=temp_path,
                        field_name=key,
                    )

        except Exception as e:
            logger.error(f"Multipart parsing error: {e}")
            # Fallback: body als raw lesen falls multipart failed
            wsgi_input = environ.get("wsgi.input")
            if wsgi_input and content_length > 0:
                body = wsgi_input.read(content_length)

    # Nicht-multipart: Body normal lesen
    elif content_length > 0:
        wsgi_input = environ.get("wsgi.input")
        if wsgi_input:
            body = wsgi_input.read(content_length)

        if body:
            if "application/x-www-form-urlencoded" in content_type:
                try:
                    form_data = {k: v[0] if len(v) == 1 else v
                                 for k, v in parse_qs(body.decode("utf-8")).items()}
                except Exception:
                    pass
            elif "application/json" in content_type:
                try:
                    json_data = json.loads(body.decode("utf-8"))
                except Exception:
                    pass

    session = environ.get("tb.session")

    # Extract client IP (check X-Forwarded-For for proxy)
    client_ip = environ.get("REMOTE_ADDR", "unknown")
    if environ.get("tb.behind_proxy") and client_ip in ("127.0.0.1", "::1"):    # our nginx sets it (N6)
        client_ip = headers.get("x-forwarded-for", "").split(",")[0].strip() or client_ip

    client_port = environ.get("REMOTE_PORT", "unknown")

    return ParsedRequest(
        method=method, path=path, query_params=query_params,
        headers=headers, content_type=content_type,
        content_length=content_length, body=body,
        form_data=form_data, json_data=json_data, files=files,
        session=session, client_ip=client_ip, client_port=str(client_port),
        environ=environ,  # Für wsgi.file_wrapper
    )


# ============================================================================
# Response Helpers
# ============================================================================


def json_response(data: Any, status: int = 200, headers: Dict = None) -> Tuple:
    resp_headers = {"Content-Type": "application/json"}
    if headers:
        resp_headers.update(headers)
    body = json.dumps(data, separators=(",", ":"), default=str).encode()
    return (status, resp_headers, body)


def html_response(content: str, status: int = 200, headers: Dict = None) -> Tuple:
    resp_headers = {"Content-Type": "text/html; charset=utf-8"}
    if headers:
        resp_headers.update(headers)
    return (status, resp_headers, content.encode())


def error_response(message: str, status: int = 500, error_type: str = "InternalError") -> Tuple:
    return json_response({"error": error_type, "message": message}, status=status)


def drop_temp_files(environ: Dict) -> None:
    """Uploads nobody moved away."""
    for path in environ.pop("tb.temp_files", ()):
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass
        except OSError as e:            # Windows: still open somewhere
            logger.warning(f"upload stays in the temp folder: {e}")


def fault(e: Exception, request, where: str) -> Tuple:
    """500 for an exception. The text may name paths and hosts: only this machine and admins see it."""
    from .access import is_localhost
    ref = uuid.uuid4().hex[:8]
    logger.error(f"{where} [{ref}]: {type(e).__name__}: {e}", exc_info=e)
    environ, session = request.environ or {}, request.session
    if not environ or is_localhost(environ) or getattr(session, "level", 0) == -1:
        return error_response(str(e), 500)
    return error_response(f"Something went wrong. Reference {ref} is in the log of the server", 500)


def redirect_response(url: str, status: int = 302) -> Tuple:
    return (status, {"Location": url, "Content-Type": "text/plain"}, b"")


def api_result_response(
    error: Optional[str] = None,
    origin: Optional[List[str]] = None,
    data: Any = None,
    data_info: Optional[str] = None,
    data_type: Optional[str] = None,
    exec_code: int = 0,
    help_text: str = "OK",
    status: int = 200,
) -> Tuple:
    """Create a ToolBoxV2-style API result response."""
    result = {
        "error": error,
        "origin": origin,
        "result": {
            "data_to": "API",
            "data_info": data_info,
            "data": data,
            "data_type": data_type,
        } if data is not None or data_info else None,
        "info": {
            "exec_code": exec_code,
            "help_text": help_text,
        } if exec_code != 0 or help_text != "OK" else None,
    }
    return json_response(result, status=status)


def format_sse_event(data: Any, event: str = None, event_id: str = None) -> str:
    lines = []
    if event:
        lines.append(f"event: {event}")
    if event_id:
        lines.append(f"id: {event_id}")
    data_str = json.dumps(data) if isinstance(data, dict) else str(data)
    for line in data_str.split("\n"):
        lines.append(f"data: {line}")
    lines.append("")
    lines.append("")
    return "\n".join(lines)


# ============================================================================
