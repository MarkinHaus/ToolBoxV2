#!/usr/bin/env python3
"""
toolboxv2/utils/clis/local_cli.py - Terminal login (`tb login`)

Talks to the same CloudM.Auth API as the web login, never a second auth
surface. The menu (`tb`, `tb local-cli`) lives in tb_core/localCLI/menu.py.
"""

import asyncio
import os
import sys
import time
from typing import Optional

from toolboxv2 import get_app

from .cli_printing import (
    Colors, print_box_header, print_status,
)
from .cli_oauth import cli_remote_login
from .cli_input import menu_select_async
from toolboxv2.mods.CloudM.LogInSystem import _save_cli_token
# =============================================================================
# Shared helpers
# =============================================================================


def _is_remote() -> bool:
    return bool(os.environ.get("TOOLBOXV2_REMOTE_BASE"))


def _err_text(result) -> str:
    info = getattr(result, "info", None)
    return getattr(info, "help_text", "invalid") if info else "invalid"

async def _remote_auth(tb_app, choice: str) -> Optional[dict]:
    """Auth via the aiohttp Session (session.py) against TOOLBOXV2_REMOTE_BASE."""
    s = tb_app.session
    if choice in ("token", "magic"):
        if choice == "magic":
            email = _prompt("Email").strip()
            if "@" not in email:
                print_status("Valid email required", "error"); return None
            req = await s.login_with_magic_link(email)
            if req.is_error():
                print_status(f"Could not send: {_err_text(req)}", "error"); return None
            print_status("Magic link sent — paste the token from the email.", "info")
        token = _prompt("Token").strip()
        if not token:
            return None
        res = await s.verify_magic_link(token)
    elif choice == "invite":
        code = _prompt("Device invite code").strip().replace(" ", "").replace("-", "")
        if not code:
            return None
        res = await s.login_with_invite_code(code)
    else:
        return None

    if res.is_error():
        print_status(f"Auth failed: {_err_text(res)}", "error"); return None
    data = res.get() or {}
    # session.py already set s.username/.access_token/.valid and persisted (see #6).
    return {"authenticated": True, **data}

# =============================================================================
# State (one CLI session = one in-memory session)
# =============================================================================

class CLISession:
    """In-memory session holding the JWT after login."""

    def __init__(self):
        self.username: Optional[str] = None
        self.user_id: Optional[str] = None
        self.access_token: Optional[str] = None
        self.refresh_token: Optional[str] = None
        self.provider: str = ""

    def is_auth(self) -> bool:
        return bool(self.username and self.access_token)

    def adopt(self, payload: dict) -> bool:
        if not isinstance(payload, dict) or not payload.get("authenticated"):
            return False
        self.username = payload.get("username")
        self.user_id = payload.get("user_id")
        self.access_token = payload.get("access_token")
        self.refresh_token = payload.get("refresh_token")
        self.provider = payload.get("provider", "")
        return True

    def clear(self):
        self.username = None
        self.user_id = None
        self.access_token = None
        self.refresh_token = None
        self.provider = ""


# =============================================================================
# Auth screen
# =============================================================================

def _prompt(label: str, mask: bool = False) -> str:
    try:
        if mask:
            import getpass
            return getpass.getpass(f"  {Colors.CYAN}❯{Colors.RESET} {label}: ")
        return input(f"  {Colors.CYAN}❯{Colors.RESET} {label}: ")
    except (KeyboardInterrupt, EOFError):
        raise SystemExit(0)

async def _finalize(sess: CLISession, payload, tb_app, remote: bool) -> bool:
    if not payload or not sess.adopt(payload):
        print_status("Authentication failed", "error")
        return False
    if not remote:  # OAuth/Passkey authenticate against the local instance → persist local
        try:
            await _save_cli_token(tb_app, sess.username, {
                "username": sess.username, "email": payload.get("email", ""),
                "user_id": sess.user_id, "level": payload.get("level", 1),
                "access_token": sess.access_token, "refresh_token": sess.refresh_token,
                "provider": sess.provider, "authenticated_at": time.time(),
            })
        except Exception as e:
            print_status(f"Session not persisted: {e}", "warning")
    print_status(f"Signed in as {sess.username}", "success")
    await asyncio.sleep(0.6)
    return True

async def login_screen(sess: CLISession) -> bool:
    tb_app = get_app("local_cli.auth")
    remote = _is_remote()

    if not remote:
        # Zero-friction local mode: auto-login as the local root admin.
        # No token shown or required locally — tokens are remote-only (E3).
        from toolboxv2.mods.CloudM.auth.local_admin import ensure_local_admin
        from toolboxv2.mods.CloudM.auth.jwt_tokens import _generate_tokens
        user = await ensure_local_admin(tb_app)
        tokens = _generate_tokens(user, "local_admin")
        payload = {
            "authenticated": True,
            "user_id": user.user_id,
            "username": user.username,
            "email": user.email,
            "level": user.level,
            "provider": "local_admin",
            **tokens,
        }
        return await _finalize(sess, payload, tb_app, remote=False)

    print_box_header("ToolBox · Sign in · remote", "🔐")

    # "local_root" is always shown first — works only when connecting to a
    # remote stack that shares the same TB_JWT_SECRET (i.e. User A's own server).
    # No input required: the local anonymous root is auto-created at CloudM
    # startup and a token is minted in-process here (no HTTP, E3-compliant).
    options = [
        ("guest", "Just a Guest"),
        ("local_root", "This machine's local root (no password)"),
        ("magic", "Magic link by email"),
        ("invite", "Device invite code"),
        ("discord", "Discord OAuth (browser)"),
        ("google", "Google OAuth (browser)"),
        ("passkey", "Passkey (browser)"),
        ("quit", "Quit"),
    ]
    choice = await menu_select_async(
        options, title="Choose a method:",
        hint="\u2191/\u2193 or W/S to move \u00b7 Enter to select \u00b7 q/Esc to quit",
    )
    if choice in (None, "quit"):
        raise SystemExit(0)

    if choice == "guest":
        try:
            from toolboxv2.mods.CloudM.auth.local_admin import ensure_local_admin
            from toolboxv2.mods.CloudM.auth.jwt_tokens import _generate_tokens
            user = await ensure_local_admin(tb_app)
            tokens = _generate_tokens(user, "local_admin")
            s = tb_app.session
            s.username = user.username
            s._save_session_token(
                tokens["access_token"],
                tokens["refresh_token"],
                user.user_id,
            )
            payload = {
                "authenticated": True,
                "user_id": user.user_id,
                "username": s.username or user.username,
                "level": user.level,
                "provider": "local_admin",
                **tokens,
            }
            res = await _finalize(sess, payload, tb_app, remote=False)
            print(f"Finalized: {res}", "info")
            return True
        except Exception as e:
            print_status(f"Local root login failed: {e}", "error")
            return False

    if choice == "local_root":
        # Mint a token in-process for the local admin, then validate it against
        # the configured remote (same TB_JWT_SECRET required — own server only).
        try:
            from toolboxv2.mods.CloudM.auth.local_admin import ensure_local_admin
            from toolboxv2.mods.CloudM.auth.jwt_tokens import _generate_tokens
            user = await ensure_local_admin(tb_app)
            tokens = _generate_tokens(user, "local_admin")
            s = tb_app.session
            s.username = user.username
            s._save_session_token(
                tokens["access_token"],
                tokens["refresh_token"],
                user.user_id,
            )
            if not await s.login(verbose=True):
                print_status(
                    "Remote validation failed — is TB_JWT_SECRET the same on your server?",
                    "error",
                )
                return False
            payload = {
                "authenticated": True,
                "user_id": user.user_id,
                "username": s.username or user.username,
                "level": user.level,
                "provider": "local_admin",
                **tokens,
            }
            return await _finalize(sess, payload, tb_app, remote=True)
        except Exception as e:
            print_status(f"Local root login failed: {e}", "error")
            return False

    if choice in ("discord", "google", "passkey"):
        # All three run remotely on simplecore (its keys / rp_id). The remote
        # login page bridges the issued tokens back to a local loopback; the
        # resulting account is a remote account validated via app.session.
        print_status(f"Opening browser for {choice} on simplecore\u2026 complete the login, then return here.", "info")
        payload = await cli_remote_login(choice)
        print(payload) #TODO remove debuggig
        if payload:
            s = tb_app.session
            s.username = payload.get("username") or s.username
            s._save_session_token(
                payload.get("access_token", ""),
                payload.get("refresh_token", ""),
                payload.get("user_id", ""),
            )
            if not await s.login(verbose=True): #TODO ste verbose=False debuggig
                print_status("Remote session validation failed", "error")
                return False
            payload["username"] = s.username or payload.get("username", "")
        return await _finalize(sess, payload, tb_app, remote=True)

    payload = await _remote_auth(tb_app, choice)
    return await _finalize(sess, payload, tb_app, remote)


async def login():
    for i in range(3):
        sess = CLISession()
        ok = await login_screen(sess)
        if not ok:
            _prompt("Login failed (press enter)", False)
            os.system("cls" if sys.platform == "win32" else "clear")
            continue
        else:
            break
