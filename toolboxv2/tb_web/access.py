"""Who may call what (specs.md §5), CORS and CSRF.

Copied from utils/workers/server_worker.py (specs.md §2).
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional, Set, Tuple

from toolboxv2.tb_logger import get_logger

logger = get_logger()

from .request import error_response


class AccessLevel:
    """User access levels."""
    ADMIN = -1
    NOT_LOGGED_IN = 0
    LOGGED_IN = 1
    TRUSTED = 2


class AccessController:
    """
    Controls access to API endpoints based on:
    - open_modules: Modules that are publicly accessible
    - Function names: Functions starting with 'open' are public
    - User level: -1=Admin, 0=not logged in, 1=logged in, 2=trusted
    """

    def __init__(self, config):
        self.config = config
        self._open_modules: Set[str] = set()
        self._load_config()

    def _load_config(self):
        """Load open modules from config."""
        if hasattr(self.config, 'toolbox'):
            modules = getattr(self.config.toolbox, 'open_modules', [])
            self._open_modules = set(modules)
            logger.info(f"Open modules: {self._open_modules}")

    def is_cm_auth(self, module_name: str, function_name: str) -> bool:
        if module_name != "CloudM.Auth":
            return False

        save_fuctions = [
            "passkey_login_start", "verify_magic_link",
            "check_magic_link_status", "verify_device_invite",
            "passkey_register_start", "passkey_register_finish",
            "passkey_login_start", "passkey_login_finish",
            "verify_session_token", "get_discord_auth_url",
            "get_google_auth_url", "login_discord", "login_google",
            "validate_session", "refresh_token",
        ]
        if function_name in save_fuctions:
            return True

        return False

    def is_public_endpoint(self, module_name: str, function_name: str) -> bool:
        """Check if endpoint is publicly accessible (no auth required)."""
        # Module in open_modules list
        if module_name in self._open_modules:
            return True

        # Function starts with 'open'
        if function_name and function_name.lower().startswith("open"):
            return True

        return False

    def check_access(
        self,
        module_name: str,
        function_name: str,
        user_level: int,
        required_level: int = AccessLevel.LOGGED_IN,
    ) -> Tuple[bool, Optional[str]]:
        """
        Check if user has access to endpoint.

        Returns:
            Tuple of (allowed: bool, error_message: Optional[str])
        """
        # Public endpoints
        if self.is_public_endpoint(module_name, function_name):
            return True, None

        # ClaudM Auth
        if self.is_cm_auth(module_name, function_name):
            return True, None

        # Not logged in
        if user_level == AccessLevel.NOT_LOGGED_IN:
            return False, "Authentication required"

        # Admin has access to everything
        if user_level == AccessLevel.ADMIN:
            return True, None

        # Check level requirement
        if user_level >= required_level:
            return True, None

        return False, f"Insufficient permissions (level {user_level}, required {required_level})"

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
