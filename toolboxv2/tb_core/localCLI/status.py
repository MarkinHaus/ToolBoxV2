"""The one overview: `tb status`, the head line of the CLI and the state of a device."""
import json
import os
import platform
import sys
import time
from ..lang import T


def account():
    """Name of the account of this device: linked, or signed in with `tb login`. "" without one or as the local admin."""
    from toolboxv2.mods.CloudM.auth.local_admin import LOCAL_ADMIN_USERNAME
    from toolboxv2.mods.CloudM.LogInSystem import _find_cli_session
    from toolboxv2.utils.system.profile import account_state
    from toolboxv2.utils.system.getting_and_closing_app import get_app
    found = account_state(get_app(from_="localCLI.status")).get("username") or (_find_cli_session() or {}).get("username") or ""
    return "" if found == LOCAL_ADMIN_USERNAME else found


def admin():
    return bool(admin_person())


def admin_person():
    """Is the person signed in here as admin (level -1)? The token decides, not the note next to it.
    -> {"user_id", "username"} or None

    Its signature is checked with the key of this ToolBox. An access token lives 15 minutes and is renewed as long as
    the refresh token is valid, so an expired one counts together with a valid refresh token of the same person.
    """
    import jwt

    from toolboxv2.mods.CloudM.auth.config import JWT_ALGORITHM, get_jwt_secret
    from toolboxv2.mods.CloudM.auth.db_helpers import ns
    from toolboxv2.mods.CloudM.LogInSystem import _find_cli_session
    from toolboxv2.utils.system.getting_and_closing_app import get_app
    found = _find_cli_session()
    if not found:
        return None

    def valid(token, kind, **options):
        t = jwt.decode(token or "", get_jwt_secret(), algorithms=[JWT_ALGORITHM], options=options)
        gone = f"AUTH_BLACKLIST::{t.get('jti')}"
        if t.get("type") != kind or ns(get_app("localCLI.status"), gone).get(gone) is not None:
            raise jwt.InvalidTokenError(kind)
        return t
    data = found["session_data"]
    try:
        access = valid(data.get("access_token"), "access", verify_exp=False)
        if access.get("exp", 0) < time.time() and valid(data.get("refresh_token"), "refresh").get("sub") != access.get("sub"):
            return None
    except jwt.InvalidTokenError:
        return None
    return {"user_id": access.get("sub", ""), "username": found["username"]} if access.get("level") == -1 else None


def read():
    """Without the admin question, which needs CloudM. Cheap and without an App: files and process numbers only."""
    from toolboxv2 import __version__
    from toolboxv2.tb_manifest import ManifestError, get_manifest
    from toolboxv2.utils.clis.service_manager import ServiceManager

    from ..localUI import hub
    from . import jobs
    try:
        profile = getattr(get_manifest(reload=True).app.profile, "value", None)
    except ManifestError:
        profile = None
    rows = ServiceManager().get_all_status(include_registry=True).values()
    counted = [s for s in rows if s["auto_start"] or s["running"]]
    return {"version": __version__, "device": platform.node(), "profile": profile, "admin": False,
            "remote": bool(os.getenv("SSH_CONNECTION")),
            "services": {"running": sum(s["running"] for s in counted), "expected": len(counted)},
            "errors": sum(e["count"] for e in hub.errors()), "jobs": sum(j["status"] == "running" for j in jobs.all())}


def tint_for(stream):
    """tint(text, *codes): coloured on a terminal, plain in a pipe, a file or with NO_COLOR."""
    on = stream.isatty() and not os.environ.get("NO_COLOR")
    return lambda text, *codes: f"\x1b[{';'.join(map(str, codes))}m{text}\x1b[0m" if on else text


def main(argv):
    s = {**read(), "admin": admin()}
    if argv == ["--json"]:
        print(json.dumps(s, ensure_ascii=False))
        return 0
    tint, run, told, bad = tint_for(sys.stdout), s["services"]["running"], s["services"]["expected"], s["errors"]
    print(T("{0} · {1} · {2}{3}\nDienste {4} · Fehler 24 h: {5} · laufende Aufträge: {6}", tint("ToolBox " + s["version"], 1, 36),
            s["device"], (s["profile"] or T("kein Profil")).title(), " · Admin" if s["admin"] else "",
            tint(f"{run}/{told}", 33 if run < told else 32), tint(bad, 31 if bad else 32), s["jobs"]))
    return 0
