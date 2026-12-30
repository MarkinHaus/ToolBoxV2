"""Who may call what (specs.md §5), CORS and CSRF.

Copied from utils/workers/server_worker.py (specs.md §2).
"""
from __future__ import annotations

import os
from typing import Dict, Optional, Tuple
from urllib.parse import urlsplit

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


def _direct(environ: Dict) -> bool:
    """The caller sits on this machine and no proxy is in between."""
    return environ.get("REMOTE_ADDR", "") in _LOOPBACK and not any(environ.get(k) for k in _PROXY_KEYS)


def _is_local_name(host: str) -> bool:
    host = host.split("]")[0].strip("[") if host.startswith("[") else host.split(":")[0]
    host = host.lower()
    # Below .localhost everything is this machine (RFC 6761). A name of its own keeps a tunnelled device apart in the browser.
    return host in (*_LOOPBACK, "localhost") or host.endswith(".localhost")


def is_localhost(environ: Dict) -> bool:
    """Peer and Host are loopback and no proxy is in between (specs.md §5)."""
    return _direct(environ) and _is_local_name(environ.get("HTTP_HOST", ""))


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


_STATIC_ALLOWED_ORIGINS = (
    "http://tauri.localhost", "https://tauri.localhost", "tauri://localhost", "https://simplecore.app",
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
    try:
        parts = urlsplit(origin)
        parts.port                      # a broken port ("1.evil.test") raises here
    except ValueError:
        return False
    if parts.scheme in ("http", "https") and origin == f"{parts.scheme}://{parts.netloc}" \
            and "@" not in parts.netloc and parts.hostname in ("localhost", "127.0.0.1"):
        return True
    # Same origin (own domain behind nginx). Called directly on this machine, only a loopback name
    # is ours: a foreign name that resolves to 127.0.0.1 is DNS rebinding.
    if environ and not (_direct(environ) and environ.get("HTTP_HOST")
                        and not _is_local_name(environ["HTTP_HOST"])):
        host = environ.get("HTTP_X_FORWARDED_HOST") or environ.get("HTTP_HOST") or ""
        if host and origin.split("://", 1)[-1] == host.split(",")[0].strip():
            return True
    return False


def is_cross_site(environ: Dict) -> bool:
    """The browser says a foreign page caused this request."""
    origin = environ.get("HTTP_ORIGIN", "")
    if origin:
        return not is_allowed_origin(origin, environ)
    if site := environ.get("HTTP_SEC_FETCH_SITE", ""):
        return site.lower() == "cross-site"
    # Over plain HTTP in the LAN browsers send no Sec-Fetch-Site, but usually the page they come from.
    page = urlsplit(environ.get("HTTP_REFERER", ""))
    return bool(page.netloc) and not is_allowed_origin(f"{page.scheme}://{page.netloc}", environ)


def csrf_rejection(environ: Dict) -> Optional[Tuple]:
    """Block cross-site state-changing requests (incl. 'simple' POSTs that skip
    the CORS preflight). Non-browser clients (no Origin, no Sec-Fetch-Site) pass."""
    if environ.get("REQUEST_METHOD", "GET").upper() not in _UNSAFE_METHODS:
        return None
    if not is_cross_site(environ):
        return None
    return error_response("Cross-site request blocked", 403, "CSRFBlocked")
