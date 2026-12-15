"""Remote manifest master client (specs.md §5, §6). Stdlib only.

Contract (header X-Access-Code on every call):
  GET    {url}                 -> manifest as YAML or JSON
  POST   {url}/instances       -> body {id, com_address, role}; register + heartbeat
  DELETE {url}/instances/{id}  -> unregister
Any network or HTTP error becomes RemoteUnavailable naming the URL (E8).
"""
import http.client
import json
import socket
import urllib.error
import urllib.parse
import urllib.request

from .errors import RemoteUnavailable

HEADER = "X-Access-Code"


def _call(method: str, url: str, access_code: str, timeout: float, body=None) -> str:
    data = None
    headers = {HEADER: access_code}
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        raise RemoteUnavailable(f"Remote manifest {method} {url} answered HTTP {e.code}") from e
    except (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError,
            http.client.HTTPException, OSError) as e:
        raise RemoteUnavailable(
            f"Remote manifest not reachable: {method} {url} ({e}). "
            f"Check remote.url / network, or clear remote.url to use the local manifest."
        ) from e


def fetch(url: str, access_code: str, timeout: float) -> str:
    """Raw manifest text (YAML or JSON) from the remote master."""
    return _call("GET", url, access_code, timeout)


def post_instance(url: str, access_code: str, timeout: float, item: dict) -> str:
    return _call("POST", url.rstrip("/") + "/instances", access_code, timeout, body=item)


def delete_instance(url: str, access_code: str, timeout: float, instance_id: str) -> str:
    quoted = urllib.parse.quote(instance_id, safe="")
    return _call("DELETE", url.rstrip("/") + "/instances/" + quoted, access_code, timeout)
