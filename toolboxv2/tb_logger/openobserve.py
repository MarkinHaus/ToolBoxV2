"""OpenObserve: run it locally in Docker, connect a remote one (specs.md §9, E9, E14, P13).

Root/admin credentials are used once to create an ingestion token and are never
written anywhere. The token goes to TB_HOME/.env, the endpoint to the manifest.
"""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from toolboxv2 import tb_manifest as tm
from toolboxv2.tb_manifest.schema import OPENOBSERVE_IMAGE

from .sender import Client, Endpoint, EndpointRefused, HttpError, basic_auth, message_of
from .settings import read_env_file

CONTAINER = "tb-openobserve"
TOKEN_PREFIX = "tb-logger"
USER_ENV = "OPENOBSERVE_INGEST_USER"
TOKEN_ENV = "OPENOBSERVE_INGEST_TOKEN"
HEALTH_TIMEOUT = 90.0
STATE_EVERY = 5.0          # look at the container state while waiting for /healthz
RESTARTS_GIVE_UP = 3
DOCKER_TIMEOUT = 600


class ServerSetupError(RuntimeError):
    """Setting up or connecting OpenObserve failed; the message says what to do."""


# -- helpers ----------------------------------------------------------------------------------

def _load_env_file() -> None:
    """Values from TB_HOME/.env for variables the process does not have yet (no override)."""
    for k, v in read_env_file(tm.env_file()).items():
        os.environ.setdefault(k, v)


def _manifest():
    _load_env_file()
    return tm.get_manifest(reload=True)


_PLAIN = re.compile(r"^[A-Za-z0-9_./:@+,=%-]*$")


def set_env_vars(values: Dict[str, str], comment: str) -> None:
    """Set keys in TB_HOME/.env (replace or append), mode 0600, and in os.environ."""
    path = tm.env_file()
    for k, v in values.items():
        if "\n" in v or "'" in v:
            raise ServerSetupError(f"value for {k} contains a newline or quote")
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    todo = dict(values)
    out = []
    for line in lines:
        key = line.split("=", 1)[0].strip()
        if key.startswith("export "):
            key = key[7:].strip()
        if "=" in line and not line.lstrip().startswith("#") and key in todo:
            out.append(f"{key}={_quote(todo.pop(key))}")
        else:
            out.append(line)
    if todo:
        out += ["", comment] + [f"{k}={_quote(v)}" for k, v in todo.items()]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".env.{os.getpid()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    os.replace(tmp, path)
    os.environ.update(values)


def _quote(v: str) -> str:
    return v if _PLAIN.match(v) else f"'{v}'"


def _http(endpoint: Endpoint, method: str, path: str, body: bytes = b"",
          headers: Optional[dict] = None) -> Tuple[int, bytes]:
    async def go():
        c = Client(endpoint)
        try:
            return await c.request(method, path, body, headers or {})
        finally:
            await c.close()
    try:
        return asyncio.run(go())
    except HttpError as e:
        raise ServerSetupError(f"{endpoint.display}: {e}") from e


def _endpoint(url: str, ingest) -> Endpoint:
    try:
        return Endpoint(url, allow_http_hosts=ingest.allow_http_hosts,
                        verify_ssl=ingest.verify_ssl, ca_file=ingest.ca_file or "")
    except (EndpointRefused, OSError, ValueError) as e:
        raise ServerSetupError(str(e)) from e


def healthy(endpoint: Endpoint) -> bool:
    try:
        code, _ = _http(endpoint, "GET", endpoint.path("healthz"))
    except ServerSetupError:
        return False
    return code == 200


def token_name(m) -> str:
    """D13: one token name per installation, stable across runs.

    O2 refuses a second token with the same name (HTTP 400) and cannot delete tokens, so a
    fixed name would lock out every further installation. `instance_id` keeps it readable
    (default `tbv2_main` is shared by many installs); the tag comes from this installation's
    TB_LOG_SALT (HMAC, the salt cannot be recovered). O2 allows [A-Za-z0-9_-], <= 256 chars.
    """
    from .settings import ensure_salt
    salt = ensure_salt(m.observability.salt or "")
    inst = re.sub(r"[^A-Za-z0-9_-]+", "-", str(m.app.instance_id or "")).strip("-_")[:40]
    tag = hmac.new(salt.encode(), b"o2-ingest-token", hashlib.sha256).hexdigest()[:8]
    return f"{TOKEN_PREFIX}-{inst}-{tag}" if inst else f"{TOKEN_PREFIX}-{tag}"


# the pinned image (tb_manifest) is the tested one
TESTED_VERSION = OPENOBSERVE_IMAGE.rsplit(":", 1)[-1]


def _vtuple(v: str) -> tuple:
    m = re.match(r"v?(\d+)\.(\d+)\.(\d+)", str(v or "").strip())
    return tuple(int(x) for x in m.groups()) if m else ()


def server_version(endpoint: Endpoint) -> str:
    """GET /config -> "v1.2.0"; "" if unknown."""
    try:
        code, resp = _http(endpoint, "GET", endpoint.path("config"))
        return str(json.loads(resp).get("version", "")) if code == 200 else ""
    except (ServerSetupError, ValueError, AttributeError, TypeError):
        return ""


def organizations(endpoint: Endpoint, auth: str) -> List[Tuple[str, str]]:
    """GET /api/organizations -> [(identifier, name)] the account can see; [] if unknown."""
    try:
        code, resp = _http(endpoint, "GET", endpoint.path("api", "organizations"), b"",
                           {"Authorization": auth})
        if code != 200:
            return []
        return [(str(o.get("identifier", "")), str(o.get("name", "")))
                for o in json.loads(resp).get("data", []) if o.get("identifier")]
    except (ServerSetupError, ValueError, AttributeError, TypeError):
        return []


def _org_hint(endpoint: Endpoint, auth: str, org: str) -> str:
    """O2 creates an org only on a root ingest, never for a token: name the ones that exist (F48)."""
    orgs = organizations(endpoint, auth)
    if org in [i for i, _ in orgs]:
        ver = server_version(endpoint)
        if _vtuple(ver) and _vtuple(ver) < _vtuple(TESTED_VERSION):
            return (f"; OpenObserve {ver} lists `{org}` but refuses it here: this version has no "
                    f"ingestion-token API. tb_logger is tested with {TESTED_VERSION}: update the "
                    f"container (`tb logs server up` installs {TESTED_VERSION})")
        return (f"; OpenObserve {ver or '(unknown version)'} lists `{org}` but refuses it here: "
                f"`{org}` has never received data (O2 creates an org on its first ingest by root)")
    if not orgs:
        return (f"; organization `{org}` does not exist and this account sees none: create one "
                f"in the OpenObserve web UI, then pass its identifier with --org")
    listed = ", ".join(f"`{i}`" + (f" ({n})" if n and n != i else "") for i, n in orgs)
    return (f"; organization `{org}` does not exist. Organizations of this account: {listed}. "
            f"Use: tb logs connect {endpoint.display} --org {orgs[0][0]}")


def create_token(endpoint: Endpoint, org: str, user: str, password: str,
                 name: str) -> Tuple[str, str]:
    """POST /api/{org}/ingestion-tokens -> (name, token). Needs an admin/root account."""
    body = json.dumps({"name": name,
                       "description": "tb_logger: send logs from ToolBoxV2"}).encode()
    auth = basic_auth(user, password)
    code, resp = _http(endpoint, "POST", endpoint.path("api", org, "ingestion-tokens"), body,
                       {"Authorization": auth, "Content-Type": "application/json"})
    if code != 200:
        hint = ""
        if code == 401:
            hint = (f"; login refused for `{user}`: use the e-mail and password you sign in to "
                    f"the OpenObserve web UI with")
        elif code == 404 and "organization not found" in str(resp).lower():
            hint = _org_hint(endpoint, auth, org)
        elif "already exists" in str(resp):
            hint = (f"; token `{name}` belongs to this installation: if {tm.env_file()} lost "
                    f"OPENOBSERVE_INGEST_TOKEN, disable `{name}` in OpenObserve and set "
                    f"app.instance_id to a new value")
        raise ServerSetupError(f"creating the ingestion token on {endpoint.display} failed: "
                               f"HTTP {code} {message_of(resp)}{hint}")
    try:
        data = json.loads(resp)["data"]
        return str(data["name"]), str(data["token"])
    except (ValueError, KeyError, TypeError) as e:
        raise ServerSetupError(f"unexpected answer from {endpoint.display}: {resp[:200]!r}") from e


def _docker(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    exe = shutil.which("docker")
    if not exe:
        raise ServerSetupError("docker not found on PATH; install Docker to run OpenObserve locally")
    # docker writes UTF-8; the Windows default (cp1252) would raise on some bytes (F46)
    proc = subprocess.run([exe, *args], capture_output=True, text=True, encoding="utf-8",
                          errors="replace", timeout=DOCKER_TIMEOUT)
    if check and proc.returncode != 0:
        raise ServerSetupError(f"docker {args[0]} failed ({proc.returncode}): "
                               f"{(proc.stderr or proc.stdout).strip()[:500]}")
    return proc


def _local_endpoint(server) -> Endpoint:
    host = "127.0.0.1" if server.bind in ("0.0.0.0", "", "::") else server.bind
    return Endpoint(f"http://{host}:{server.port}")


def _save_ingest(**fields) -> None:
    m = tm.get_manifest(reload=True)
    for k, v in fields.items():
        setattr(m.observability.ingest, k, v)
    tm.save_manifest(m)


# -- local server -----------------------------------------------------------------------------

def server_status() -> dict:
    m = _manifest()
    proc = _docker("inspect", CONTAINER, check=False)
    running = False
    if proc.returncode == 0:
        try:
            running = bool(json.loads(proc.stdout)[0]["State"]["Running"])
        except (ValueError, KeyError, IndexError, TypeError):
            running = False
    ok = running and healthy(_local_endpoint(m.observability.server))
    return {"running": running, "healthy": ok}


def password_problem(password: str) -> str:
    """O2 v1.2.0 rule for ZO_ROOT_USER_PASSWORD (config/src/utils/password.rs); "" if fine."""
    pw = str(password or "")
    if not 8 <= len(pw) <= 128:
        return "it must have 8-128 characters"
    need = [("a lowercase letter", any(c.isascii() and c.islower() for c in pw)),
            ("an uppercase letter", any(c.isascii() and c.isupper() for c in pw)),
            ("a digit", any(c.isascii() and c.isdigit() for c in pw)),
            ("a special character", any(not (c.isascii() and c.isalnum()) for c in pw))]
    missing = [what for what, ok in need if not ok]
    return "it needs " + ", ".join(missing) if missing else ""


def _container_state() -> str:
    """'running', 'exited (code 1)', 'missing' ... for error messages (no logs: they may hold secrets)."""
    proc = _docker("inspect", CONTAINER, check=False)
    try:
        info = json.loads(proc.stdout or "[]")[0]
        st = info.get("State", {})
    except (ValueError, IndexError, AttributeError):
        return "missing" if proc.returncode else "unknown"
    status = str(st.get("Status") or ("running" if st.get("Running") else "unknown"))
    if status != "running" and "ExitCode" in st:
        status += f" (code {st['ExitCode']})"
    if info.get("RestartCount"):                       # top level in `docker inspect`, not in State
        status += f", restarts {info['RestartCount']}"
    return status


def server_up() -> dict:
    """docker run (pinned image, port only on bind), wait for /healthz, token into .env."""
    m = _manifest()
    srv, ing = m.observability.server, m.observability.ingest
    password = srv.root_password if "${" not in srv.root_password else ""
    email = srv.root_email if "${" not in srv.root_email else ""
    if not password:
        raise ServerSetupError(f"OPENOBSERVE_ROOT_PASSWORD is not set: add it to {tm.env_file()} "
                               f"(observability.server.root_password)")
    if not email:
        raise ServerSetupError("OPENOBSERVE_ROOT_EMAIL is not set (observability.server.root_email)")
    if ":" not in srv.image.rsplit("/", 1)[-1] or srv.image.endswith(":latest"):
        raise ServerSetupError(f"observability.server.image must be pinned to a version: {srv.image}")
    local = _local_endpoint(srv)
    if not server_status()["running"]:
        weak = password_problem(password)
        if weak:                       # O2 v1.2.0 would panic at start and restart forever (F50)
            raise ServerSetupError(f"OPENOBSERVE_ROOT_PASSWORD in {tm.env_file()} is too weak for "
                                   f"OpenObserve: {weak}. Set a stronger one, then run again")
        _docker("rm", "-f", CONTAINER, check=False)
        data_dir = tm.resolve(srv.data_dir).resolve()
        data_dir.mkdir(parents=True, exist_ok=True)
        fd, env_path = tempfile.mkstemp(prefix=".o2-env-", dir=str(tm.home()))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(f"ZO_ROOT_USER_EMAIL={email}\nZO_ROOT_USER_PASSWORD={password}\n"
                        f"ZO_DATA_DIR=/data\n")
            os.chmod(env_path, 0o600)
            _docker("run", "-d", "--name", CONTAINER, "--restart", "unless-stopped",
                    "-p", f"{srv.bind}:{srv.port}:5080",
                    "-v", f"{data_dir}:/data",
                    "--env-file", env_path, srv.image)
        finally:
            os.unlink(env_path)
    end = time.monotonic() + HEALTH_TIMEOUT
    next_look = time.monotonic() + STATE_EVERY
    while not healthy(local):
        if time.monotonic() > next_look:      # a crash loop will not answer: say so early (F50)
            next_look = time.monotonic() + STATE_EVERY
            state = _container_state()
            m_rs = re.search(r"restarts (\d+)", state)
            if m_rs and int(m_rs.group(1)) >= RESTARTS_GIVE_UP:
                raise ServerSetupError(f"OpenObserve keeps crashing on start: container {state}; "
                                       f"the reason is in `docker logs {CONTAINER}`")
        if time.monotonic() > end:
            raise ServerSetupError(f"OpenObserve did not answer on {local.display}/healthz within "
                                   f"{HEALTH_TIMEOUT:.0f}s; container {_container_state()}; "
                                   f"see `docker logs {CONTAINER}`")
        time.sleep(1.0)
    env = read_env_file(tm.env_file())
    if not env.get(TOKEN_ENV):
        name, token = create_token(local, ing.org or "default", email, password, token_name(m))
        set_env_vars({USER_ENV: name, TOKEN_ENV: token},
                     "# tb_logger: OpenObserve ingestion token (tb logs server up)")
    endpoint = ing.endpoint if "${" not in ing.endpoint else ""
    if not endpoint:
        endpoint = f"http://{local.host}:{local.port}"
        _save_ingest(endpoint=endpoint)
    return {"running": True, "healthy": True, "endpoint": endpoint}


def server_down() -> None:
    _docker("stop", CONTAINER, check=False)
    _docker("rm", CONTAINER, check=False)


# -- remote -----------------------------------------------------------------------------------

def connect(endpoint: str, org: str = "default", *, admin_user: Optional[str] = None,
            admin_password: Optional[str] = None) -> dict:
    """Create an ingestion token on a remote O2; token -> .env, endpoint -> manifest."""
    m = _manifest()
    ing = m.observability.ingest
    ep = _endpoint(endpoint.rstrip("/"), ing)
    if admin_user is None:
        admin_user = input(f"OpenObserve admin e-mail for {ep.display}: ").strip()
    if admin_password is None:
        import getpass
        admin_password = getpass.getpass("Password (used once, not stored): ")
    name, token = create_token(ep, org, admin_user, admin_password, token_name(m))
    set_env_vars({USER_ENV: name, TOKEN_ENV: token},
                 "# tb_logger: OpenObserve ingestion token (tb logs connect)")
    _save_ingest(endpoint=endpoint.rstrip("/"), org=org)
    return {"endpoint": endpoint.rstrip("/"), "org": org, "token_name": name}
