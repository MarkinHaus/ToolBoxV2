"""Login endpoints.

Copied from utils/workers/server_worker.py (specs.md §2).
"""
from __future__ import annotations

import logging
from typing import Dict, Optional, Tuple

from .access import AccessLevel, is_allowed_origin
from .request import (
    ParsedRequest, api_result_response, error_response, html_response, json_response, redirect_response)
from .ws import hub

from toolboxv2.tb_logger import get_logger

logger = get_logger()


class AuthHandler:
    """
    Handles authentication endpoints:
    - /validateSession (POST) - JWT token validation
    - /IsValidSession (GET) - Session check
    - /web/logoutS (POST) - Logout with token blacklist
    - /api_user_data (GET) - User data retrieval
    - /auth/discord/url (GET) - Discord OAuth URL
    - /auth/discord/callback (GET) - Discord OAuth callback
    - /auth/google/url (GET) - Google OAuth URL
    - /auth/google/callback (GET) - Google OAuth callback
    - /auth/magic/verify (GET) - Magic link verification

    Provider-agnostic: uses config.toolbox.auth_module (default: CloudM.Auth)
    """

    def __init__(self, session_manager, app, config):
        self.session_manager = session_manager
        self.app = app
        self.config = config
        self.auth_module = getattr(config.toolbox, 'auth_module', 'CloudM.Auth')
        self.verify_func = getattr(config.toolbox, 'verify_session_func', 'validate_session')
        self._logger = logging.getLogger(f"{__name__}.AuthHandler")

    # ================================================================
    # Core Auth Endpoints
    # ================================================================

    async def validate_session(self, request: ParsedRequest) -> Tuple:
        """Validate JWT token via CloudM.Auth.validate_session."""
        client_ip = request.client_ip
        token = request.get_session_token()
        user_id = request.get_user_id_from_body()

        self._logger.info(
            f"[Session] Validation request - IP: {client_ip}, "
            f"User: {user_id}, Has Token: {token is not None}"
        )

        if not token:
            self._logger.warning("[Session] No token provided")
            if request.session:
                request.session.invalidate()
            return api_result_response(
                error="No authentication token provided",
                status=401,
            )

        session = request.session
        session_id = session.session_id if session else None

        if not session_id:
            self._logger.info("[Session] Creating new session for validation")
            session_id = self.session_manager.create_session(
                client_ip=client_ip,
                token=token,
                provider_user_id=user_id or "",
            )
            session = self.session_manager.get_session(session_id)

        valid, user_data = await self._verify_token(token)

        if not valid:
            self._logger.warning(f"[Session] Validation FAILED for session {session_id}")
            self.session_manager.delete_session(session_id)
            return api_result_response(
                error="Invalid or expired session",
                status=401,
            )

        self._logger.info(f"[Session] Validation SUCCESS for session {session_id}")

        if user_data:
            session.user_id = user_data.get("user_id", user_id or "")
            session.provider_user_id = user_data.get("user_id", "")
            session.level = user_data.get("level", AccessLevel.LOGGED_IN)
            session.user_name = user_data.get("user_name", "")
            session.validated = True
            session.anonymous = False
            self.session_manager.update_session(session)

        return api_result_response(
            error="none",
            data={
                "authenticated": True,
                "session_id": session_id,
                "user_id": session.user_id if session else "",
                "user_name": session.user_name if session else "",
                "level": session.level if session else AccessLevel.LOGGED_IN,
            },
            data_info="Valid Session",
            exec_code=0,
            help_text="Valid Session",
            status=200,
        )

    async def is_valid_session(self, request: ParsedRequest) -> Tuple:
        """Check if current session is valid."""
        session = request.session

        if session and session.validated and not session.anonymous:
            return api_result_response(
                error="none",
                data_info="Valid Session",
                exec_code=0,
                help_text="Valid Session",
                status=200,
            )
        else:
            return api_result_response(
                error="Invalid Auth data.",
                status=401,
            )

    async def logout(self, request: ParsedRequest) -> Tuple:
        """Logout: blacklist token + invalidate session."""
        session = request.session

        if not session or not session.validated:
            return api_result_response(
                error="Invalid Auth data.",
                status=403,
            )

        session_id = session.session_id

        # Blacklist token via CloudM.Auth.logout
        token = request.get_session_token()
        try:
            await self.app.a_run_any(
                (self.auth_module, "logout"),
                token=token,
                get_results=False,
            )
        except Exception as e:
            self._logger.debug(f"Auth logout call failed: {e}")

        # A request can carry a token and a cookie of an older sign-in: both end.
        cookie = self.session_manager.cookie_session.get_from_environ(request.environ)
        ended = [session] + ([cookie] if cookie and cookie.session_id != session_id
                             and cookie.user_id == session.user_id else [])
        for one in ended:
            self.session_manager.delete_session(one.session_id)
            self.session_manager.revoke(one)
            hub().push_soon({"op": "logout", "session": one.session_id})   # open WS end too, on every worker
        # The session lives in the cookie: without this header the browser stays signed in.
        status, headers, body = redirect_response("/web/assets/logout.html", status=302)
        headers["Set-Cookie"] = self.session_manager.invalidate_session(session)
        session._dirty = False  # else the response would write the cookie again
        return status, headers, body

    async def get_user_data(self, request: ParsedRequest) -> Tuple:
        """Get user data from CloudM.Auth."""
        session = request.session

        if not session or not session.validated:
            return api_result_response(
                error="Unauthorized: Session invalid.",
                status=401,
            )

        user_id = session.user_id or getattr(session, 'provider_user_id', None)
        if not user_id:
            if hasattr(session, 'live_data') and isinstance(session.live_data, dict):
                user_id = session.live_data.get('provider_user_id', '')

        if not user_id:
            return api_result_response(
                error="No user ID found in session.",
                status=400,
            )

        user_data = await self._get_user_data(user_id)

        if user_data:
            return api_result_response(
                error="none",
                data=user_data,
                data_info="User data retrieved",
                data_type="json",
                exec_code=0,
                help_text="Success",
                status=200,
            )
        else:
            return api_result_response(
                error="User data not found.",
                status=404,
            )

    # ================================================================
    # OAuth Endpoints
    # ================================================================

    async def get_discord_auth_url(self, request: ParsedRequest) -> Tuple:
        """GET /auth/discord/url - Returns Discord OAuth authorization URL."""
        redirect_after = None
        if request.query_params:
            redirect_after = request.query_params.get("redirect_after", [None])[0]

        result = await self.app.a_run_any(
            (self.auth_module, "get_discord_auth_url"),
            redirect_after=redirect_after,
            get_results=True,
        )

        if hasattr(result, 'is_error') and result.is_error():
            return error_response("Discord OAuth not configured", 500)

        data = result.get() if hasattr(result, 'get') else result
        # Return JSON with auth_url (NOT a 302 redirect) so fetch() can read it
        return json_response(data)

    async def discord_callback(self, request: ParsedRequest) -> Tuple:
        """GET /auth/discord/callback - Discord OAuth callback."""
        code = request.query_params.get("code", [None])[0] if request.query_params else None
        state = request.query_params.get("state", [None])[0] if request.query_params else None

        if not code:
            return error_response("Authorization code required", 400, "BadRequest")

        result = await self.app.a_run_any(
            (self.auth_module, "login_discord"),
            code=code,
            state=state,
            get_results=True,
        )

        return self._handle_oauth_result(result, request)

    async def get_google_auth_url(self, request: ParsedRequest) -> Tuple:
        """GET /auth/google/url - Returns Google OAuth authorization URL."""
        redirect_after = None
        if request.query_params:
            redirect_after = request.query_params.get("redirect_after", [None])[0]

        result = await self.app.a_run_any(
            (self.auth_module, "get_google_auth_url"),
            redirect_after=redirect_after,
            get_results=True,
        )

        if hasattr(result, 'is_error') and result.is_error():
            return error_response("Google OAuth not configured", 500)

        data = result.get() if hasattr(result, 'get') else result
        # Return JSON with auth_url (NOT a 302 redirect) so fetch() can read it
        return json_response(data)

    async def google_callback(self, request: ParsedRequest) -> Tuple:
        """GET /auth/google/callback - Google OAuth callback."""
        code = request.query_params.get("code", [None])[0] if request.query_params else None
        state = request.query_params.get("state", [None])[0] if request.query_params else None

        if not code:
            return error_response("Authorization code required", 400, "BadRequest")

        result = await self.app.a_run_any(
            (self.auth_module, "login_google"),
            code=code,
            state=state,
            get_results=True,
        )

        return self._handle_oauth_result(result, request)

    async def magic_link_verify(self, request: ParsedRequest) -> Tuple:
        """GET /auth/magic/verify?token=... - Verify magic link."""
        token = request.query_params.get("token", [None])[0] if request.query_params else None

        if not token:
            return error_response("Token required", 400, "BadRequest")

        result = await self.app.a_run_any(
            (self.auth_module, "verify_magic_link"),
            token=token,
            get_results=True,
        )

        return self._handle_oauth_result(result, request)

    # ================================================================
    # Internal Helpers
    # ================================================================

    def _handle_oauth_result(self, result, request: ParsedRequest) -> Tuple:
        """Process OAuth/magic link result: create session + return token bridge page.

        Returns an inline HTML page that stores auth tokens in localStorage
        and redirects to the appropriate app page. This works in both web
        and Tauri contexts since the HTML is served directly by the worker.
        """
        if hasattr(result, 'is_error') and result.is_error():
            error_msg = "Authentication failed"
            if hasattr(result, 'info') and hasattr(result.info, 'help_text'):
                error_msg = result.info.help_text
            error_html = self._build_token_bridge_html(error=error_msg)
            return html_response(error_html, status=200)

        data = result.get() if hasattr(result, 'get') else result
        if not data or not isinstance(data, dict):
            error_html = self._build_token_bridge_html(error="Authentication failed")
            return html_response(error_html, status=200)

        # Create server-side session
        user_id = data.get("user_id", "")
        username = data.get("username", "")
        level = data.get("level", AccessLevel.LOGGED_IN)

        session, cookie_header = self.session_manager.create_authenticated_session(
            user_id=user_id,
            user_name=username,
            level=level,
            provider_user_id=user_id,
        )

        access_token = data.get("access_token", "")
        refresh_token = data.get("refresh_token", "")
        email = data.get("email", "")
        redirect_after = data.get("redirect_after") or ""
        if redirect_after and not is_allowed_origin(redirect_after.rstrip("/"), request.environ or {}):
            self._logger.warning(f"redirect_after to a foreign site ignored: {redirect_after!r}")
            redirect_after = ""         # the tokens go along: never to a site we do not know

        bridge_html = self._build_token_bridge_html(
            token=access_token,
            refresh_token=refresh_token,
            user_id=user_id,
            username=username,
            email=email,
            redirect_after=redirect_after,
        )

        extra_headers = {}
        if cookie_header:
            extra_headers["Set-Cookie"] = cookie_header

        return html_response(bridge_html, status=200, headers=extra_headers)

    @staticmethod
    def _build_token_bridge_html(
        token: str = "",
        refresh_token: str = "",
        user_id: str = "",
        username: str = "",
        email: str = "",
        error: str = "",
        redirect_after: str = "",
    ) -> str:
        """Build an inline HTML page that stores auth tokens and redirects.

        The redirect_after parameter is the origin URL of the frontend that
        initiated the OAuth flow (e.g. 'http://tauri.localhost', 'http://localhost:80').
        Tokens are passed via URL params to the target origin so that
        TB.user._checkAuthCallback() or CustomAuth can pick them up.
        """
        import json as _json
        auth_data = _json.dumps({
            "token": token,
            "refresh_token": refresh_token,
            "user_id": user_id,
            "username": username,
            "email": email,
            "error": error,
            "redirect_after": redirect_after,
        }).replace("<", "\\u003c")
        return f"""<!DOCTYPE html>
<html><head><meta charset="UTF-8"><title>Authenticating...</title>
<style>
body {{ font-family: -apple-system, sans-serif; background: #1a1a2e; color: #fff;
       display: flex; align-items: center; justify-content: center; min-height: 100vh; margin: 0; }}
.card {{ background: rgba(255,255,255,0.05); border-radius: 16px; padding: 40px;
         text-align: center; max-width: 400px; border: 1px solid rgba(255,255,255,0.1); }}
.spinner {{ width: 32px; height: 32px; border: 3px solid rgba(255,255,255,0.1);
            border-top-color: #6366f1; border-radius: 50%; animation: spin 0.8s linear infinite;
            margin: 0 auto 16px; }}
@keyframes spin {{ to {{ transform: rotate(360deg); }} }}
.error {{ color: #fca5a5; }}
a {{ color: #a5b4fc; text-decoration: none; }}
a:hover {{ text-decoration: underline; }}
</style></head><body>
<div class="card" id="card">
  <div class="spinner" id="spinner"></div>
  <p id="msg">Authenticating...</p>
</div>
<script>
(function() {{
  var data = {auth_data};
  var origin = data.redirect_after || '';

  // Build token query string for cross-origin transfer
  var tokenParams = 'token=' + encodeURIComponent(data.token || '') +
    '&refresh_token=' + encodeURIComponent(data.refresh_token || '') +
    '&user_id=' + encodeURIComponent(data.user_id || '') +
    '&username=' + encodeURIComponent(data.username || '');

  if (data.error) {{
    document.getElementById('spinner').style.display = 'none';
    document.getElementById('msg').className = 'error';
    document.getElementById('msg').textContent = 'Error: ' + data.error;
    var errorTarget = (origin || '') + '/web/assets/login.html?error=' + encodeURIComponent(data.error);
    setTimeout(function() {{ window.location.href = errorTarget; }}, 2000);
    return;
  }}

  // Store auth data in localStorage (works if same origin as app)
  try {{
    var userState = {{
      isAuthenticated: true,
      token: data.token,
      refreshToken: data.refresh_token,
      userId: data.user_id,
      username: data.username,
      email: data.email,
      userLevel: 2
    }};
    localStorage.setItem('tbjs_user_session', JSON.stringify(userState));
  }} catch(e) {{ /* cross-origin — tokens will be passed via URL params */ }}

  document.getElementById('msg').textContent = 'Login successful! Redirecting...';

  // Redirect to the frontend origin with token params.
  // TB.user._checkAuthCallback() will pick up the params on the target page.
  var target;
  if (origin && origin !== window.location.origin) {{
    // Cross-origin redirect (e.g. Tauri, or nginx on different port)
    target = origin + '/web/assets/login.html?' + tokenParams;
  }} else if (origin) {{
    // Same origin — use relative path
    target = '/web/assets/login.html?' + tokenParams;
  }} else {{
    // No redirect_after provided — best effort
    // If we're on the worker port directly, stay here and show success
    if (window.location.port === '8000' || window.location.port === '5000') {{
      document.getElementById('spinner').style.display = 'none';
      document.getElementById('msg').innerHTML =
        'Login successful! Tokens saved.<br><br>' +
        '<a href="/web/assets/login.html?' + tokenParams + '">Continue to app</a>';
      return;
    }}
    target = '/web/assets/login.html?' + tokenParams;
  }}

  setTimeout(function() {{ window.location.href = target; }}, 500);
}})();
</script></body></html>"""

    async def _verify_token(self, token: str) -> Tuple[bool, Optional[Dict]]:
        """Verify JWT token via auth module."""
        try:
            result = await self.app.a_run_any(
                (self.auth_module, self.verify_func),
                token=token,
                session_token=token,
                get_results=True,
            )

            if hasattr(result, 'is_error') and result.is_error():
                self._logger.debug(f"Token verification returned error: {result}")
                return False, None

            data = result.get() if hasattr(result, 'get') else result

            if not data:
                return False, None

            is_authenticated = data.get('authenticated', data.get('valid', False))
            if not is_authenticated:
                self._logger.debug("Token verification: not authenticated")
                return False, None

            return True, data

        except Exception as e:
            self._logger.error(f"Token verification error: {e}")
            return False, None

    async def _get_user_data(self, user_id: str) -> Optional[Dict]:
        """Get user data via auth module."""
        try:
            result = await self.app.a_run_any(
                (self.auth_module, "get_user_data"),
                user_id=user_id,
                get_results=True,
            )

            if hasattr(result, 'is_error') and result.is_error():
                return None

            return result.get() if hasattr(result, 'get') else result

        except Exception as e:
            self._logger.error(f"Get user data error: {e}")
            return None


# ============================================================================
# ToolBoxV2 Handler (with Access Control)
