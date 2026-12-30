"""Only this machine: peer address and Host header are loopback."""

from toolboxv2.tb_web.request import ParsedRequest


def _is_loopback(client_ip: str) -> bool:
    return client_ip in ("127.0.0.1", "::1", "localhost")


def _host_is_loopback(host: str) -> bool:
    """Host-Header (mit/ohne Port, auch '[::1]:port') ist ein Loopback-Name."""
    host = (host or "").strip().lower()
    host = host[1:].split("]")[0] if host.startswith("[") else host.split(":")[0]
    return _is_loopback(host) or host.endswith(".localhost")


def _peer_is_local(request: ParsedRequest) -> bool:
    """True nur wenn TCP-Peer UND Host-Header loopback sind (die einzige Lokal-Pruefung).

    Peer: nur environ["REMOTE_ADDR"] zaehlt (client_ip kann via X-Forwarded-For
    gefälscht sein); fehlt er, gilt die Anfrage als nicht lokal.
    Host: schuetzt gegen DNS-Rebinding (evil.example loest auf 127.0.0.1 auf, der
    Peer ist loopback, der Host-Header nicht). Ein fehlender Host-Header (kein
    Browser) wird nicht beanstandet.
    """
    environ = getattr(request, "environ", None) or {}
    if not _is_loopback(str(environ.get("REMOTE_ADDR", "") or "")):
        return False
    headers = {str(k).lower(): v for k, v in (getattr(request, "headers", None) or {}).items()}
    host = headers.get("host") or ""
    return not host or _host_is_loopback(host)


def _ensure_local(request: ParsedRequest):
    """Loopback-Guard (Peer-Adresse aus environ, nicht spoofbare Header)."""
    if not _peer_is_local(request):
        return 403, {"error": "local-only endpoint"}
    return None
