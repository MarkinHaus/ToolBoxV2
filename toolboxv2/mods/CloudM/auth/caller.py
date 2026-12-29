"""Who is calling. The account comes from the verified session, never from the request body."""
from toolboxv2 import Result

ADMIN = -1
# Set by the ToolBox itself; they decide how an account is treated.
ADMIN_ONLY_SETTINGS = ("anonymous", "local_admin")


def signed_in_user_id(request) -> str:
    session = getattr(request, "session", None)
    if session is None or not session.validated or session.anonymous:
        return ""
    return session.user_id or ""


def is_admin(request) -> bool:
    return bool(signed_in_user_id(request)) and str(request.session.level) == str(ADMIN)


def account_of(request, wanted: str | None) -> tuple[str | None, Result | None]:
    """(user id to work on, error). wanted: the id the caller named, if any.

    request None is a call inside this process; every call over HTTP carries a request.
    """
    if request is None:
        return (wanted, None) if wanted else (None, Result.default_user_error("User ID required"))
    own = signed_in_user_id(request)
    if not own:
        return None, Result.default_user_error("Not authenticated", exec_code=401)
    if wanted and wanted != own and not is_admin(request):
        return None, Result.default_user_error("This account belongs to someone else", exec_code=403)
    return wanted or own, None
