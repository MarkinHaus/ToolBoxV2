"""HTTP/1.1 POST over asyncio.open_connection (+ssl) (specs.md §7, option a; E8, E14).

No redirects, no proxy, 10 s per request, keep-alive connection reused.
"""
from __future__ import annotations

import asyncio
import base64
import ipaddress
import json
import ssl
from typing import Iterable, Optional, Tuple
from urllib.parse import urlsplit

REQUEST_TIMEOUT = 10.0
_MAX_HEADER = 64 * 1024


class EndpointRefused(ValueError):
    """The endpoint is not allowed (plain http to a non-loopback host, bad URL)."""


def is_loopback(host: str) -> bool:
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return False


class Endpoint:
    """Parsed and checked ingest endpoint."""

    def __init__(self, url: str, *, allow_http_hosts: Iterable[str] = (),
                 verify_ssl: bool = True, ca_file: str = ""):
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise EndpointRefused(f"endpoint must be https://host[:port], got {parts.scheme or '?'}://")
        if parts.username or parts.password:
            raise EndpointRefused("endpoint must not contain user:password; "
                                  "use OPENOBSERVE_INGEST_USER/TOKEN in .env")
        self.scheme = parts.scheme
        self.host = parts.hostname
        self.port = parts.port or (443 if self.scheme == "https" else 80)
        self.base_path = parts.path.rstrip("/")
        allowed = {h.lower() for h in allow_http_hosts}
        trusted_net = is_loopback(self.host) or self.host.lower() in allowed
        if self.scheme == "http" and not trusted_net:
            raise EndpointRefused(
                f"plain http to {self.host} refused: use https, or add the host to "
                f"observability.ingest.allow_http_hosts")
        self.ssl: Optional[ssl.SSLContext] = None
        if self.scheme == "https":
            ctx = ssl.create_default_context()
            if ca_file:
                ctx.load_verify_locations(cafile=ca_file)
            if not verify_ssl:
                if not trusted_net:
                    raise EndpointRefused(
                        f"verify_ssl: false refused for {self.host}: only for loopback or "
                        f"observability.ingest.allow_http_hosts")
                ctx.check_hostname = False
                ctx.verify_mode = ssl.CERT_NONE
            self.ssl = ctx

    @property
    def display(self) -> str:
        return f"{self.scheme}://{self.host}:{self.port}"

    def path(self, *segments: str) -> str:
        return self.base_path + "/" + "/".join(s.strip("/") for s in segments)


def basic_auth(user: str, token: str) -> str:
    return "Basic " + base64.b64encode(f"{user}:{token}".encode()).decode()


class HttpError(Exception):
    """Transport-level failure (connect, TLS, timeout, broken response)."""


class Client:
    """One keep-alive connection to one endpoint."""

    def __init__(self, endpoint: Endpoint):
        self.ep = endpoint
        self._reader: Optional[asyncio.StreamReader] = None
        self._writer: Optional[asyncio.StreamWriter] = None

    async def close(self) -> None:
        w, self._reader, self._writer = self._writer, None, None
        if w is not None:
            w.close()
            try:
                await asyncio.wait_for(w.wait_closed(), 1.0)
            except (OSError, asyncio.TimeoutError, ssl.SSLError):
                return

    def abort(self) -> None:
        """Synchronous close (cancellation path)."""
        w, self._reader, self._writer = self._writer, None, None
        if w is not None:
            w.close()

    async def request(self, method: str, path: str, body: bytes = b"",
                      headers: Optional[dict] = None) -> Tuple[int, bytes]:
        try:
            return await asyncio.wait_for(self._request(method, path, body, headers or {}),
                                          REQUEST_TIMEOUT)
        except asyncio.TimeoutError:
            self.abort()
            raise HttpError(f"timeout after {REQUEST_TIMEOUT:.0f}s") from None
        except (OSError, ssl.SSLError, asyncio.IncompleteReadError, ValueError) as e:
            self.abort()
            raise HttpError(f"{type(e).__name__}: {e}") from e

    async def _connect(self) -> None:
        ep = self.ep
        self._reader, self._writer = await asyncio.open_connection(
            ep.host, ep.port, ssl=ep.ssl, server_hostname=ep.host if ep.ssl else None)

    async def _request(self, method, path, body, headers) -> Tuple[int, bytes]:
        reused = self._writer is not None and not self._reader.at_eof()
        if not reused:
            await self.close()
            await self._connect()
        head = [f"{method} {path} HTTP/1.1", f"Host: {self.ep.host}:{self.ep.port}",
                f"Content-Length: {len(body)}", "Connection: keep-alive",
                "User-Agent: tb-logger"]
        head += [f"{k}: {v}" for k, v in headers.items()]
        data = ("\r\n".join(head) + "\r\n\r\n").encode("latin-1") + body
        try:
            self._writer.write(data)
            await self._writer.drain()
            status_line = await self._reader.readline()
        except (OSError, ssl.SSLError):
            if not reused:
                raise
            status_line = b""
        if not status_line and reused:
            # stale keep-alive connection closed by the server before it read anything
            await self.close()
            await self._connect()
            self._writer.write(data)
            await self._writer.drain()
            status_line = await self._reader.readline()
        return await self._read_response(status_line)

    async def _read_response(self, status_line: bytes) -> Tuple[int, bytes]:
        parts = status_line.decode("latin-1").split(None, 2)
        if len(parts) < 2 or not parts[0].startswith("HTTP/"):
            raise ValueError(f"bad status line {status_line[:60]!r}")
        status = int(parts[1])
        headers = {}
        size = 0
        while True:
            line = await self._reader.readline()
            size += len(line)
            if size > _MAX_HEADER:
                raise ValueError("response headers too large")
            if line in (b"\r\n", b"\n", b""):
                break
            k, _, v = line.decode("latin-1").partition(":")
            headers[k.strip().lower()] = v.strip()
        if headers.get("transfer-encoding", "").lower() == "chunked":
            body = b""
            while True:
                n = int((await self._reader.readline()).split(b";")[0].strip(), 16)
                if n == 0:
                    while (await self._reader.readline()) not in (b"\r\n", b"\n", b""):
                        pass
                    break
                body += await self._reader.readexactly(n)
                await self._reader.readexactly(2)
        elif "content-length" in headers:
            body = await self._reader.readexactly(int(headers["content-length"]))
        else:
            body = await self._reader.read()
            await self.close()
            return status, body
        if headers.get("connection", "").lower() == "close":
            await self.close()
        return status, body


def failed_count(body: bytes) -> Tuple[int, str]:
    """O2 ingest answer: sum of status[].failed and the first error text."""
    try:
        data = json.loads(body or b"{}")
    except ValueError:
        return 0, ""
    failed, error = 0, ""
    for item in (data.get("status") or []) if isinstance(data, dict) else []:
        if isinstance(item, dict):
            failed += int(item.get("failed") or 0)
            error = error or str(item.get("error") or "")
    return failed, error


def message_of(body: bytes) -> str:
    try:
        data = json.loads(body or b"{}")
        if isinstance(data, dict):
            return str(data.get("message") or data.get("error") or "")[:200]
    except ValueError:
        pass
    return body[:200].decode("utf-8", "replace")
