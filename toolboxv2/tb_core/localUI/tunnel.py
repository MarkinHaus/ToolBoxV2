"""localUI for the browser of another device (F7, specs.md §6a). Started by its `ssh`, which also carries the tunnel.

Whoever has an account on this machine can reach every port on 127.0.0.1. So this localUI answers only to the browser
that brought a key: made here, handed over through ssh, good once and for two minutes. It ends with the connection.
"""
import hashlib
import json
import secrets
import socket
import sys
import threading
import time
from http.cookies import CookieError, SimpleCookie
from urllib.parse import parse_qs

from ..lang import T

KEY_S = 120


class Gate:
    """In front of every route, file and WebSocket (tb_web/server.py: app.gate)."""

    def __init__(self, port):
        self.cookie = f"tb_tunnel_{port}"           # ports of one name share their cookies: two CLIs, two tabs
        self._keys, self._cookies, self._lock = {}, set(), threading.Lock()

    def key(self):
        key = secrets.token_urlsafe(32)
        with self._lock:
            self._keys[key] = time.monotonic() + KEY_S
        return key

    def _spend(self, key):
        with self._lock:
            return self._keys.pop(key, 0) > time.monotonic()

    def _known(self, environ):
        try:
            got = SimpleCookie(environ.get("HTTP_COOKIE", "")).get(self.cookie)
        except CookieError:
            return False
        return bool(got) and any(secrets.compare_digest(got.value.encode(), c.encode()) for c in list(self._cookies))

    def __call__(self, environ):
        key = parse_qs(environ.get("QUERY_STRING", "")).get("key", [""])[0]
        if environ.get("PATH_INFO") == "/" and key and self._spend(key):
            cookie = secrets.token_urlsafe(32)
            self._cookies.add(cookie)
            return 302, {"Location": "/", "Cache-Control": "no-store", "Referrer-Policy": "no-referrer",
                         "Set-Cookie": f"{self.cookie}={cookie}; Path=/; HttpOnly; SameSite=Strict"}, b""
        if self._known(environ):
            return None
        return 403, {"Content-Type": "text/plain; charset=utf-8", "Cache-Control": "no-store"}, \
            T("Diese Oberfläche öffnet nur F7 in der ToolBox-CLI. Der Link gilt einmal.").encode()


def welcome(account):
    """May this account of the other device open it? -> None or the reason.

    The name is only claimed, so this prevents a mix-up and is no protection. That is the key of ssh.
    """
    from toolboxv2.tb_manifest import get_manifest

    from ..localCLI.status import account as signed_in
    here, also = signed_in(), get_manifest().services.manager.live_ui_accounts
    names = {n.casefold() for n in also}
    if not here or "*" in names or account and account.casefold() in {here.casefold(), *names}:
        return None
    return T("Dort ist {0} angemeldet, hier {1}. Mit demselben Konto anmelden (tb login) oder dort freigeben: "
             "tb manifest set services.manager.live_ui_accounts {2}", here, account or T("niemand"), account or "'*'")


def _owner_too(before):
    """Who signed in as admin with `tb login` counts here like the account the device is linked to."""
    def owner(app):
        from ..localCLI.status import admin_person
        return before and before(app) or admin_person()
    return owner


def serve(port, account=""):
    """Until the connection ends. Tells its port and a key as one JSON line; every line on stdin gives another key."""
    from toolboxv2 import get_app
    from toolboxv2.tb_web import _wire

    from .app import HOST, build, free_port, until_end
    person = sys.stdin.isatty()
    out = sys.stdout

    def tell(**what):
        print(json.dumps({"tunnel": 1, **what}) if not person else what.get("error") or T(
            "Link für den Browser auf deinem PC (gilt einmal, Enter macht einen neuen, Strg+C beendet):\n{0}",
            f"http://{name(socket.gethostname())}.localhost:{port}/?key={what['key']}"), file=out, flush=True)
    if no := welcome(account):
        tell(error=no)
        return 1
    if not port or free_port(port) != port:
        tell(error=T("Port {0} ist belegt.", port), again=True)
        return 1
    _wire.wire(device_owner=_owner_too(_wire._hooks["device_owner"]))
    app, svc = build(tb_app=get_app("localUI"), schedule=False)      # time plans belong to the one that stays
    app.gate = gate = Gate(port)
    try:
        server = app.serve(host=HOST, port=port, blocking=False, allow_specialist=False)
    except OSError as e:
        svc.close()
        tell(error=str(e), again=True)
        return 1
    app.serving_port = port

    def listen():
        for _ in sys.stdin:
            tell(key=gate.key())
        server.close()                              # the other side is gone, so are we
    tell(key=gate.key())
    threading.Thread(target=listen, daemon=True).start()
    until_end(app, svc, server)
    return 0


def name(text):
    """A host name below .localhost. nas_1 and nas-1 stay two: they would share their cookies."""
    text = text.lower()
    out = "".join(c if c.isascii() and c.isalnum() else "-" for c in text).strip("-")[:50] or "toolbox"
    return out if out == text else f"{out}-{hashlib.sha256(text.encode()).hexdigest()[:6]}"
