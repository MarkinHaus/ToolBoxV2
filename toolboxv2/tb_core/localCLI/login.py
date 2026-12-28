"""Terminal login (`tb login`): the same CloudM.Auth API as the web login, never a second auth surface.

Locally it signs in as the admin of this machine; with TOOLBOXV2_REMOTE_BASE it offers the ways of that server.
Answers of the server are never printed: they hold tokens.
"""
import asyncio
import os
import sys
import time
import webbrowser

from toolboxv2 import get_app
from toolboxv2.utils.clis.cli_input import menu_select_async
from toolboxv2.utils.clis.cli_oauth import cli_remote_login
from toolboxv2.utils.clis.cli_printing import Colors, print_box_header, print_status
from ..lang import N_, T

BROWSER = {"discord": "Discord", "google": "Google", "passkey": "Passkey"}
OPTIONS = [("local", N_("Lokaler Admin dieses Rechners")),
           ("shared", N_("Lokaler Admin, vom Server geprüft (eigener Server mit gleichem TB_JWT_SECRET)")),
           ("magic", N_("Link per E-Mail")), ("invite", N_("Einladungscode eines Geräts")),
           *((k, f"{name} (Browser)") for k, name in BROWSER.items()),
           ("new_passkey", N_("Passkey einrichten (öffnet die Anmeldeseite)")), ("quit", N_("Abbrechen"))]


def _ask(label):
    try:
        return input(f"  {Colors.CYAN}❯{Colors.RESET} {label}: ").strip()
    except (KeyboardInterrupt, EOFError):
        raise SystemExit(1) from None


def _reason(result):
    return getattr(getattr(result, "info", None), "help_text", "") or T("abgelehnt")


async def _local_admin(app):
    """A token for the admin of this machine, made here without a server."""
    from toolboxv2.mods.CloudM.auth.jwt_tokens import _generate_tokens
    from toolboxv2.mods.CloudM.auth.local_admin import ensure_local_admin
    user = await ensure_local_admin(app)
    return {"user_id": user.user_id, "username": user.username, "email": user.email, "level": user.level,
            "provider": "local_admin", **_generate_tokens(user, "local_admin")}


async def _keep(app, payload):
    """Stores the session of this machine. Remote ones are stored by app.session."""
    from toolboxv2.mods.CloudM.LogInSystem import _save_cli_token
    keys = ("username", "email", "user_id", "level", "access_token", "refresh_token", "provider")
    return await _save_cli_token(app, payload["username"], {**{k: payload.get(k, "") for k in keys},
                                                            "authenticated_at": time.time()})


async def _at_server(app, payload):
    """Hands the tokens to app.session and lets the server check them."""
    s = app.session
    s.username = payload.get("username") or s.username
    s._save_session_token(payload.get("access_token", ""), payload.get("refresh_token", ""), payload.get("user_id", ""))
    if await s.login(verbose=False):
        return s.username
    print_status(T("Der Server hat die Anmeldung nicht bestätigt"), "error")
    return None


async def _with_code(app, choice):
    s = app.session
    if choice == "magic":
        email = _ask(T("E-Mail"))
        if "@" not in email:
            return print_status(T("Das ist keine E-Mail-Adresse"), "error")
        sent = await s.login_with_magic_link(email)
        if sent.is_error():
            return print_status(T("Nicht gesendet: {0}", _reason(sent)), "error")
        print_status(T("Gesendet. Füge den Token aus der E-Mail ein."), "info")
    code = _ask("Token" if choice == "magic" else "Code")
    if not code:
        return None
    res = await (s.verify_magic_link(code) if choice == "magic" else
                 s.login_with_invite_code(code.replace(" ", "").replace("-", "")))
    if res.is_error():
        return print_status(T("Anmeldung abgelehnt: {0}", _reason(res)), "error")
    return s.username or (res.get() or {}).get("username")


async def _once(app):
    """Name of the person, or None when it did not work."""
    if not os.getenv("TOOLBOXV2_REMOTE_BASE"):
        payload = await _local_admin(app)
        return payload["username"] if await _keep(app, payload) else None
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        print_status(T("Die Anmeldung am Server braucht ein Terminal"), "error")
        raise SystemExit(1)
    print_box_header(T("ToolBox · Anmelden · ") + os.environ["TOOLBOXV2_REMOTE_BASE"], "🔐")
    choice = await menu_select_async([(k, T(text)) for k, text in OPTIONS], title=T("Wie möchtest du dich anmelden?"),
                                     hint=T("↑/↓ wählen · Enter bestätigen · Esc abbrechen"))
    if choice in (None, "quit"):
        raise SystemExit(0)
    if choice == "new_passkey":
        url = os.environ["TOOLBOXV2_REMOTE_BASE"].rstrip("/") + "/web/assets/login.html"
        webbrowser.open(url)
        print(url)
        raise SystemExit(0)
    if choice in ("local", "shared"):
        payload, s = await _local_admin(app), app.session
        if choice == "shared":
            return await _at_server(app, payload)
        s.username = payload["username"]
        s._save_session_token(payload["access_token"], payload["refresh_token"], payload["user_id"])
        return payload["username"] if await _keep(app, payload) else None
    if choice in BROWSER:
        print_status(T("{0}: Schließe die Anmeldung im Browser ab und komm dann zurück.", BROWSER[choice]), "info")
        payload = await cli_remote_login(choice)
        return await _at_server(app, payload) if payload else None
    return await _with_code(app, choice)


async def login():
    app = get_app("localCLI.login")
    for _ in range(3):
        try:
            name = await _once(app)
        except Exception as e:                          # shown to the person; the next try may work
            print_status(T("Anmeldung fehlgeschlagen: {0}: {1}", type(e).__name__, e), "error")
            name = None
        if name:
            return print_status(T("Angemeldet als {0}", name), "success")
        _ask(T("Nicht angemeldet. Enter versucht es noch einmal"))
        await asyncio.sleep(0)
