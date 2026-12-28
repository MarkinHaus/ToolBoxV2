"""Who may call what (specs.md §5), CORS and CSRF.

Copied from utils/workers/server_worker.py (specs.md §2).
"""
from __future__ import annotations

import os
from typing import Dict, Optional, Tuple

from toolboxv2.tb_logger import get_logger

logger = get_logger()

from .request import error_response


class AccessLevel:
    """User access levels."""
    ADMIN = -1
    NOT_LOGGED_IN = 0
    LOGGED_IN = 1
    TRUSTED = 2


def is_open_name(name: str) -> bool:
    return bool(name) and name.lower().startswith("open")


_LOOPBACK = ("127.0.0.1", "::1")
_PROXY_KEYS = ("HTTP_X_FORWARDED_FOR", "HTTP_X_REAL_IP", "HTTP_FORWARDED")


def is_localhost(environ: Dict) -> bool:
    """Peer and Host are loopback and no proxy is in between (specs.md §5)."""
    if environ.get("REMOTE_ADDR", "") not in _LOOPBACK or any(environ.get(k) for k in _PROXY_KEYS):
        return False
    host = environ.get("HTTP_HOST", "")
    host = host.split("]")[0].strip("[") if host.startswith("[") else host.split(":")[0]
    return host.lower() in (*_LOOPBACK, "localhost")


class AccessController:
    """Which level a module function needs (specs.md §5) and whether a user has it."""

    # CloudM.Auth functions a visitor needs to log in
    LOGIN = frozenset({
        "passkey_login_start", "verify_magic_link", "check_magic_link_status", "verify_device_invite",
        "passkey_register_start", "passkey_register_finish", "passkey_login_finish",
        "verify_session_token", "get_discord_auth_url", "get_google_auth_url", "login_discord",
        "login_google", "validate_session", "refresh_token"})

    def __init__(self, config):
        self.config = config
        self._load_config()

    def _load_config(self):
        t = self.config.toolbox
        self._open_modules = {m for m in t.open_modules if m.split(".")[0] != "CloudM"}
        self._admin_modules, self._levels = set(t.admin_modules), dict(t.level_requirements)

    def required_level(self, module_name: str, function_name: str) -> int:
        """First match wins."""
        if module_name == "CloudM.Auth" and function_name in self.LOGIN:
            return AccessLevel.NOT_LOGGED_IN
        if (level := self._levels.get(f"{module_name}.{function_name}")) is not None:
            return level
        if is_open_name(function_name):
            return AccessLevel.NOT_LOGGED_IN
        if module_name in self._admin_modules:
            return AccessLevel.ADMIN
        if (level := self._levels.get(module_name)) is not None:
            return level
        if module_name in self._open_modules:
            return AccessLevel.NOT_LOGGED_IN
        return AccessLevel.LOGGED_IN

    def check_access(self, module_name: str, function_name: str, user_level: int) -> Tuple[bool, Optional[str]]:
        """-> (allowed, error message)"""
        need = self.required_level(module_name, function_name)
        if need == AccessLevel.NOT_LOGGED_IN or user_level == AccessLevel.ADMIN:
            return True, None
        if user_level == AccessLevel.NOT_LOGGED_IN:
            return False, "Authentication required"
        if need != AccessLevel.ADMIN and user_level >= need:
            return True, None
        return False, f"Insufficient permissions (level {user_level}, required {need})"

    def get_user_level(self, session) -> int:
        """Extract user level from session."""
        if not session:
            return AccessLevel.NOT_LOGGED_IN

        # Try to get level from session
        level = None
        if hasattr(session, 'level'):
            level = session.level
        elif hasattr(session, 'live_data') and isinstance(session.live_data, dict):
            level = session.live_data.get('level')
        elif hasattr(session, 'to_dict'):
            data = session.to_dict()
            level = data.get('level')

        if level is None:
            return AccessLevel.NOT_LOGGED_IN

        try:
            return int(level)
        except (ValueError, TypeError):
            return AccessLevel.NOT_LOGGED_IN


_LOCAL_ORIGIN_PREFIXES = ("http://localhost:", "http://127.0.0.1:",
                          "https://localhost:", "https://127.0.0.1:")
_STATIC_ALLOWED_ORIGINS = (
    "http://tauri.localhost", "https://tauri.localhost", "tauri://localhost",
    "http://localhost", "https://localhost", "http://127.0.0.1", "https://127.0.0.1",
    "https://simplecore.app",
)
_UNSAFE_METHODS = ("POST", "PUT", "PATCH", "DELETE")


def is_allowed_origin(origin: str, environ: Optional[Dict] = None) -> bool:
    """True for Tauri/localhost, simplecore.app (+TOOLBOXV2_REMOTE_BASE),
    TB_CORS_ORIGINS (comma-separated) and same-origin requests."""
    if not origin or origin == "null":
        return False
    extra = [o.strip().rstrip("/") for o in os.getenv("TB_CORS_ORIGINS", "").split(",") if o.strip()]
    remote = os.getenv("TOOLBOXV2_REMOTE_BASE", "").strip().rstrip("/")
    if origin in _STATIC_ALLOWED_ORIGINS or origin in extra or (remote and origin == remote):
        return True
    if origin.startswith(_LOCAL_ORIGIN_PREFIXES):
        return True
    if environ:  # same-origin (own domain behind nginx)
        host = environ.get("HTTP_X_FORWARDED_HOST") or environ.get("HTTP_HOST") or ""
        if host and origin.split("://", 1)[-1] == host.split(",")[0].strip():
            return True
    return False


def csrf_rejection(environ: Dict) -> Optional[Tuple]:
    """Block cross-site state-changing requests (incl. 'simple' POSTs that skip
    the CORS preflight). Non-browser clients (no Origin, no Sec-Fetch-Site) pass."""
    if environ.get("REQUEST_METHOD", "GET").upper() not in _UNSAFE_METHODS:
        return None
    origin = environ.get("HTTP_ORIGIN", "")
    if origin:
        if is_allowed_origin(origin, environ):
            return None
    elif environ.get("HTTP_SEC_FETCH_SITE", "").lower() != "cross-site":
        return None
    return error_response("Cross-site request blocked", 403, "CSRFBlocked")
