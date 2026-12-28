from ..lang import T
"""A web request without the web: lets steps use functions that read one.

A flow describes what is sent (check). Who sends it is never part of that: the session comes from the signed-in
person of the page (person), otherwise it is a guest without any level.
"""
FIELDS = {"method": str, "path": str, "query": dict, "form": dict, "body": object, "headers": dict}
_WHO = ("user_id", "user_name", "level", "session_id", "cloudm_user_id", "spec")


def check(given):
    """The described request without empty fields. ValueError with one sentence."""
    if not isinstance(given, dict):
        raise ValueError(T("Web-Anfrage: Zuordnung erwartet, z. B. {\"query\": {\"id\": 1}}"))
    if extra := given.keys() - FIELDS.keys():
        raise ValueError(T("Web-Anfrage: {0!r} gibt es nicht, nur {1}", sorted(map(str, extra))[0], ', '.join(FIELDS)))
    out = {k: x for k, x in given.items() if x not in (None, "")}
    for k, x in out.items():
        if not isinstance(x, FIELDS[k]):
            raise ValueError(T("Web-Anfrage: {0} muss {1} sein", k, T("eine Zuordnung") if FIELDS[k] is dict else 'Text'))
    return out


def person(session):
    """What a run may know about the signed-in person, or None. session: checked by the server."""
    if not session or session.anonymous or not session.user_id:
        return None
    return {k: getattr(session, k, "") for k in _WHO}


def allowed(level, who):
    """Same rule as the web server: admin (-1) or at least the level of the function."""
    return level < 1 or who is not None and (int(who["level"]) == -1 or int(who["level"]) >= level)


def build(given, who, path):
    from toolboxv2.utils.system.types import RequestData
    g = check(given or {})
    sends = "body" in g or "form" in g
    kind = "application/json" if "body" in g else "application/x-www-form-urlencoded" if sends else ""
    # Session.from_dict gives a session without a level the one of an admin: always say it.
    session = {**who, "validated": True, "anonymous": False} if who else \
        {"session_id": "localui", "level": 0, "spec": "", "user_name": "anonymous", "validated": False, "anonymous": True}
    r = RequestData.from_dict({
        "request": {"content_type": kind, "headers": {"host": "localhost", **{str(k): str(x) for k, x in g.get("headers", {}).items()}},
                    "method": g.get("method", "POST" if sends else "GET").upper(), "path": g.get("path", path),
                    "query_params": g.get("query", {}), "form_data": g.get("form"), "body": g.get("body")},
        "session": session, "session_id": session["session_id"]})
    r.data = g.get("body", g.get("form"))
    return r
