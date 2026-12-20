#!/usr/bin/env python3
"""tb_logger OODA 5 (D12 d): check OpenObserve for real, on the owner's machine.

What it does (all in a temporary TB_HOME; your real TB_HOME is never touched):
  1. `tb logs server up`: OpenObserve (pinned image) in Docker on a free local port
  2. sends system/audit/error entries from a child process, reads them back
     through the O2 search API: arrived, exactly once, anonymized, same as the file
  3. O2 stopped -> app does not block, says it once, keeps everything -> O2 back -> sent once
  4. a second and third installation `connect` to the same O2 (own token name each, D13),
     TLS remote through a local TLS proxy with the test CA, wrong CA refused
  5. `tb logs server down`

--existing http://localhost:5080: use an O2 that already runs (e.g. the old container
`toolbox-openobserve`). No container is created, stopped or removed: "O2 down" is a local
proxy that is switched off. Asks for the admin password (or O2CHECK_PASSWORD), says up front
what stays in that O2 (test entries, tokens), and disables its tokens at the end.
Result: o2_check_report.md (no passwords or tokens in it). Please send me that file.

Run from the repository checkout (branch claude/optimistic-faraday-3eky5l):
    uv run python scripts/o2_check.py            # or: python scripts/o2_check.py in the venv
    python scripts/o2_check.py --existing http://localhost:5080 --user <admin-e-mail>
Options: --image <ref> (e.g. openobserve/openobserve:v1.2.0), --keep (leave temp dirs/container),
         --org <org> (default: default), --yes (--existing: do not ask),
         --out <file>, --workdir <dir> (base for temp dirs; must be shared with Docker).
Needs: Docker running, Python 3.10+, toolboxv2 from this checkout importable.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import getpass
import json
import os
import platform
import secrets
import shutil
import socket
import ssl
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CERTS = REPO / "toolboxv2" / "tb_logger" / "tests" / "certs"
CONTAINER = "tb-openobserve"
STREAMS = {"system": "system_logs", "audit": "audit_logs", "error": "error_logs"}
ROOT_EMAIL = "root@example.com"
RAW = {  # sensitive values the child logs; none of them may reach O2
    "email": "bob@example.com", "audit_user": "alice@example.com", "ip": "10.20.30.40",
    "api_key": "sk-ant-abcdefghijklmnop1234", "password": "hunter2hunter2",
    "bearer": "abcdefabcdef0123456789",
}
OUTAGE_N = 50

# --------------------------------------------------------------------------- report

RESULTS: list = []
SECRETS_SEEN: set = set()


_ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
MARK = "@@o2check="   # child processes print their value on a marked line


def value_of(p: subprocess.CompletedProcess) -> str:
    """The marked value from a child's stdout; other output (colour resets, banners) is ignored."""
    for line in reversed(p.stdout.splitlines()):
        line = _ANSI.sub("", line).strip()
        if line.startswith(MARK):
            return line[len(MARK):]
    return ""


def mask(text: str) -> str:
    text = _ANSI.sub("", text)
    for s in SECRETS_SEEN:
        if s:
            text = text.replace(s, "***")
    home = str(Path.home())
    return text.replace(home, "~") if len(home) > 3 else text


def record(nr: str, what: str, ok, detail: str = "") -> None:
    mark = {True: "PASS", False: "FAIL", None: "INFO"}.get(ok, str(ok))
    detail = mask(" ".join(str(detail).split()))[:600 if nr != "1.2a" else 2000]
    RESULTS.append((nr, what, mark, detail))
    print(f"[{mark}] {nr} {what}" + (f" — {detail}" if detail else ""), flush=True)


class Abort(Exception):
    pass


# --------------------------------------------------------------------------- helpers

def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def child_env(home: Path, **extra) -> dict:
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("OPENOBSERVE_", "TB_LOG_", "TB_HOME", "ZO_"))
           and k != "TOOLBOX_LOGGING_LEVEL"}
    env["TB_HOME"] = str(home)
    env["PYTHONIOENCODING"] = "utf-8"
    env.update(extra)
    return env


def run_py(home: Path, code: str, *args, timeout=300, **extra) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-c", code, *map(str, args)], cwd=str(home),
                          env=child_env(home, **extra), capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=timeout)


def run_tb(home: Path, *args, timeout=900) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "toolboxv2", *args], cwd=str(home),
                          env=child_env(home), capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=timeout)


def docker(*args, timeout=900, check=False) -> subprocess.CompletedProcess:
    p = subprocess.run(["docker", *args], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=timeout)
    if check and p.returncode != 0:
        raise Abort(f"docker {' '.join(args[:2])}: {(p.stderr or p.stdout).strip()[:300]}")
    return p


def write_env(path: Path, text: str) -> None:
    """Owner-only from the start, like tb_logger expects (D11)."""
    path.write_text(text, encoding="utf-8")
    if os.name == "posix":
        path.chmod(0o600)


def read_env(path: Path) -> dict:
    out = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                out[k.strip()] = v.strip().strip("'\"")
    return out


def tb_lines(text: str) -> list:
    return [l for l in (_ANSI.sub("", x) for x in text.splitlines()) if l.startswith("[tb_logger]")]


SETUP = r"""
import sys
from toolboxv2 import tb_manifest as tm
port, endpoint, ca, image, instance_id, org = sys.argv[1:7]
m = tm.get_manifest()
m.app.instance_id = instance_id
o = m.observability
o.ingest.org = org
o.server.port = int(port)
if image:
    o.server.image = image
o.send.system = o.send.audit = o.send.error = True
o.ingest.flush_interval_ms = 100
if endpoint:
    o.ingest.endpoint = endpoint
if ca != "-":
    o.ingest.ca_file = ca
tm.save_manifest(m)
print(tm.manifest_file())
"""

SEND = r"""
import json, sys
from pathlib import Path
import toolboxv2.tb_logger as t
marker, n, flush_s = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
raw = json.loads(sys.argv[4])
home = str(Path.home())
log = t.start()
if n == 0:                      # one entry per category
    log.warning("%s system user %s from %s in %s key %s", marker, raw["email"], raw["ip"],
                home + "/projekt", raw["api_key"])
    t.AuditLogger(log).log_action(user_id=raw["audit_user"], action="LOGIN",
                                  resource="/auth/" + marker, status="SUCCESS",
                                  details={"ip": raw["ip"], "password": raw["password"]})
    try:
        raise ValueError(marker + " boom Bearer " + raw["bearer"])
    except ValueError:
        log.error("%s error", marker, exc_info=True)
else:
    for i in range(n):
        log.error("%s outage %d", marker, i)
t0 = __import__("time").monotonic()
ok = t.flush(timeout=flush_s)
took = __import__("time").monotonic() - t0
t.shutdown(timeout=1.0)
print(json.dumps({"flush": ok, "flush_s": round(took, 2), "status": t.status()}))
"""

CONNECT = r"""
import json, os, sys
from toolboxv2.tb_logger import openobserve as o2
try:
    r = o2.connect(sys.argv[1], sys.argv[3], admin_user=sys.argv[2],
                   admin_password=os.environ["O2CHECK_ADMIN_PW"])
    print(json.dumps({"ok": True, **r}))
except o2.ServerSetupError as e:
    print(json.dumps({"ok": False, "error": str(e)}))
"""


def last_json(p: subprocess.CompletedProcess) -> dict:
    for line in reversed(p.stdout.splitlines()):
        line = _ANSI.sub("", line).strip()
        if line.startswith("{"):
            try:
                return json.loads(line)
            except ValueError:
                pass
    return {}


# --------------------------------------------------------------------------- O2 HTTP

def _vtuple(v: str) -> tuple:
    m = re.match(r"v?(\d+)\.(\d+)\.(\d+)", str(v or "").strip())
    return tuple(int(x) for x in m.groups()) if m else ()


def tested_version() -> str:
    try:
        from toolboxv2.tb_manifest.schema import OPENOBSERVE_IMAGE
        return OPENOBSERVE_IMAGE.rsplit(":", 1)[-1]
    except Exception:
        return "v1.2.0"


class O2:
    def __init__(self, base: str, user: str, password: str, org: str = "default"):
        self.base = base.rstrip("/")
        self.org = urllib.parse.quote(org, safe="")
        auth = base64.b64encode(f"{user}:{password}".encode()).decode()
        self.headers = {"Authorization": f"Basic {auth}", "Content-Type": "application/json"}
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def call(self, method, path, body=None, timeout=30):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.base + path, data=data, method=method,
                                     headers=self.headers)
        try:
            with self.opener.open(req, timeout=timeout) as r:
                return r.status, json.loads(r.read() or b"null")
        except urllib.error.HTTPError as e:
            return e.code, e.read()[:300].decode("utf-8", "replace")

    def healthy(self) -> bool:
        try:
            with self.opener.open(self.base + "/healthz", timeout=5) as r:
                return r.status == 200
        except (OSError, urllib.error.URLError):
            return False

    def organizations(self):
        """(http code, [(identifier, name)]) of the orgs this login sees."""
        code, body = self.call("GET", "/api/organizations")
        if code != 200 or not isinstance(body, dict):
            return code, []
        return code, [(str(o.get("identifier", "")), str(o.get("name", "")))
                      for o in body.get("data", []) if isinstance(o, dict) and o.get("identifier")]

    def streams(self) -> set:
        code, body = self.call("GET", f"/api/{self.org}/streams?type=logs")
        if code != 200 or not isinstance(body, dict):
            return set()
        return {s.get("name") for s in body.get("list", []) if isinstance(s, dict)}

    def hits(self, stream: str, since_us: int) -> list:
        q = {"query": {"sql": f'SELECT * FROM "{stream}"', "start_time": since_us,
                       "end_time": int((time.time() + 3600) * 1e6), "from": 0, "size": 5000}}
        code, body = self.call("POST", f"/api/{self.org}/_search?type=logs", q)
        if code != 200 or not isinstance(body, dict):
            return []
        return body.get("hits", [])

    def wait_hits(self, stream, since_us, marker, n, timeout=90.0) -> list:
        end = time.monotonic() + timeout
        found = []
        while time.monotonic() < end:
            found = [h for h in self.hits(stream, since_us) if marker in json.dumps(h)]
            if len(found) >= n:
                time.sleep(3)                  # late duplicates would show up now
                return [h for h in self.hits(stream, since_us) if marker in json.dumps(h)]
            time.sleep(2)
        return found

    def disable_token(self, name: str) -> int:
        """O2 v1.2.0 has no DELETE for ingestion tokens; PATCH {enabled: false} is the cleanup."""
        code, _ = self.call("PATCH", f"/api/{self.org}/ingestion-tokens/{urllib.parse.quote(name)}",
                            {"enabled": False})
        return code

    def version(self) -> str:
        code, body = self.call("GET", "/config")
        return str(body.get("version", "?")) if code == 200 and isinstance(body, dict) else f"? (HTTP {code})"


# --------------------------------------------------------------------------- TLS proxy

class Proxy:
    """TCP forwarder in front of an O2 (optionally TLS with the test CA). `stop()` closes every
    open connection, like a stopped container; `Proxy(..., port=old.port)` brings it back."""

    def __init__(self, target_host: str, target_port: int, *, tls: bool = False, port: int = 0):
        self.target = (target_host, target_port)
        self.tls = tls
        self.port = port or free_port()
        self.loop = asyncio.new_event_loop()
        self.ready = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.writers = set()
        self.error = None

    async def _pipe(self, r, w):
        try:
            while data := await r.read(65536):
                w.write(data)
                await w.drain()
        except (ConnectionError, asyncio.IncompleteReadError, ssl.SSLError, OSError):
            pass
        finally:
            w.close()

    async def _handle(self, r, w):
        self.writers.add(w)
        try:
            tr, tw = await asyncio.open_connection(*self.target)
        except OSError:
            w.close()
            return
        self.writers.add(tw)
        await asyncio.gather(self._pipe(r, tw), self._pipe(tr, w))

    def _run(self):
        asyncio.set_event_loop(self.loop)
        ctx = None
        if self.tls:
            ctx = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
            ctx.load_cert_chain(str(CERTS / "server.pem"), str(CERTS / "server.key"))
        try:
            self.srv = self.loop.run_until_complete(
                asyncio.start_server(self._handle, "127.0.0.1", self.port, ssl=ctx))
        except OSError as e:
            self.error = e
            self.ready.set()
            return
        self.ready.set()
        self.loop.run_forever()

    def start(self):
        self.thread.start()
        self.ready.wait(10)
        if self.error:
            raise Abort(f"Proxy auf Port {self.port} nicht startbar: {self.error}")
        return self

    def stop(self):
        async def _close():
            self.srv.close()
            for w in list(self.writers):
                w.close()
            await asyncio.sleep(0.2)
            self.loop.stop()
        if self.thread.is_alive():
            asyncio.run_coroutine_threadsafe(_close(), self.loop)
            self.thread.join(10)


# --------------------------------------------------------------------------- checks

def check_anonymized(nr, hits: list, home: str) -> None:
    blob = json.dumps(hits, ensure_ascii=False)
    leaked = [k for k, v in RAW.items() if v in blob]
    homes = {home, home.replace("\\", "/"), json.dumps(home)[1:-1]}
    if len(home) > 3 and any(h in blob for h in homes):
        leaked.append("home path")
    want = {"pseudonym u_": "u_" in blob, "ip /24": "10.20.30.0" in blob,
            "[REDACTED]": "[REDACTED]" in blob, "~/projekt": "~/projekt" in blob}
    missing = [k for k, ok in want.items() if not ok]
    record(nr, "in O2 anonymisiert (keine Rohwerte, Pseudonym, IP /24, Secrets geschwärzt, ~)",
           not leaked and not missing,
           f"Rohwerte gefunden: {leaked}; fehlt: {missing}" if leaked or missing else "")


def local_entries(home: Path, cat: str, marker: str) -> list:
    out = []
    for f in sorted((home / "logs").glob(f"{cat}-*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            if marker in line:
                out.append(json.loads(line))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", default="")
    ap.add_argument("--existing", default="", metavar="URL",
                    help="use an OpenObserve that already runs (e.g. http://localhost:5080); "
                         "no container is created, stopped or removed")
    ap.add_argument("--user", default=ROOT_EMAIL, help="admin e-mail of the existing O2")
    ap.add_argument("--org", default="default")
    ap.add_argument("--yes", action="store_true", help="--existing: do not ask before writing to it")
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--out", default="o2_check_report.md")
    ap.add_argument("--workdir", default="")
    a = ap.parse_args()
    ex = a.existing.rstrip("/")

    started = time.time()
    since_us = int((started - 300) * 1e6)          # only this run's entries (busy O2: no 5000-row cap)
    run_id = secrets.token_hex(4)
    instance = f"o2check-{run_id}"
    if ex:
        password = os.environ.get("O2CHECK_PASSWORD") or getpass.getpass(
            f"Passwort für {a.user} auf {ex} (nur für diesen Lauf, wird nicht gespeichert): ")
        user = a.user
        print(f"\nDas schreibt in dein OpenObserve {ex}, Organisation `{a.org}`:\n"
              f"  - bis zu 4 Ingestion-Tokens `tb-logger-{instance}-…` (am Ende deaktiviert; "
              f"O2 kann Tokens nicht löschen)\n"
              f"  - etwa {OUTAGE_N + 10} Test-Einträge mit `o2c-{run_id}` in "
              f"{', '.join(STREAMS.values())} (O2 kann einzelne Einträge nicht löschen)\n"
              f"  Dein Container wird nicht angefasst.")
        if not a.yes and input("Weiter? [ja/nein] ").strip().lower() not in ("ja", "j", "yes", "y"):
            print("abgebrochen, nichts geschrieben")
            return 2
    else:
        password, user = "Tb1-" + secrets.token_hex(12), ROOT_EMAIL   # O2 v1.2.0: lower, upper, digit, special (F50)
    SECRETS_SEEN.add(password)
    base = Path(tempfile.mkdtemp(prefix=f"o2check_{run_id}_", dir=a.workdir or None)).resolve()
    homes = {k: base / k for k in ("local", "second", "tls", "wrongca")}
    for h in homes.values():
        h.mkdir()
    port = free_port()
    created_container = False
    proxy = gate = None                          # TLS proxy; plain proxy = switchable "O2 down"
    tokens = {}                                  # name -> home, to disable afterwards (--existing)
    head = []
    pw_env = {"O2CHECK_ADMIN_PW": password}
    try:
        # ---- 0 environment
        head.append(f"- Zeit: {time.strftime('%Y-%m-%d %H:%M:%S %z')}, Lauf `{run_id}`")
        head.append(f"- System: {platform.platform()}, Python {platform.python_version()}")
        git = subprocess.run(["git", "-C", str(REPO), "log", "-1", "--format=%h %s"],
                             capture_output=True, encoding="utf-8", errors="replace")
        stand = " ".join(git.stdout.split())
        stand = stand[:80] + ("…" if len(stand) > 80 else "")
        dirty = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, encoding="utf-8", errors="replace").stdout.strip()
        head.append(f"- Stand: `{stand or 'unbekannt'}`" + (" + lokale Änderungen (z. B. Patch)" if dirty else ""))
        head.append("- Modus: " + (f"vorhandenes O2 `{ex}`, Org `{a.org}`" if ex else "neuer Container"))
        if not ex:
            if not shutil.which("docker"):
                raise Abort("docker nicht im PATH")
            dv = docker("version", "--format", "{{.Server.Version}}")
            if dv.returncode != 0:
                raise Abort("Docker-Daemon nicht erreichbar: " + dv.stderr.strip()[:200])
            head.append(f"- Docker: {dv.stdout.strip()}")
            if docker("inspect", CONTAINER).returncode == 0:
                raise Abort(f"Container {CONTAINER} existiert schon. Er wird nicht angefasst; "
                            f"bitte erst stoppen/umbenennen (docker rm -f {CONTAINER}), dann neu starten")
        imp = run_py(homes["local"], f"import toolboxv2.tb_logger as t; print({MARK!r} + t.__file__)")
        if imp.returncode != 0:
            raise Abort("toolboxv2 nicht importierbar: " + imp.stderr.strip()[-300:])
        tbl_file = value_of(imp)
        if not tbl_file:
            raise Abort("tb_logger-Pfad nicht lesbar: " + mask(imp.stdout + imp.stderr)[-300:])
        head.append(f"- tb_logger: `{tbl_file}`")
        env_file = homes["local"] / ".env"

        if ex:
            # ---- 1 (existing) reach it, connect through a switchable local proxy
            target = urllib.parse.urlsplit(ex)
            if target.scheme != "http" or target.hostname not in ("localhost", "127.0.0.1", "::1"):
                raise Abort("--existing: nur http://localhost:<port> (für https-Ziele gibt es Punkt 4)")
            o2 = O2(ex, user, password, a.org)
            record("1.1", f"O2 erreichbar ({ex}/healthz)", o2.healthy(), "")
            if not o2.healthy():
                raise Abort("O2 antwortet nicht auf /healthz")
            ver = o2.version()
            head.append(f"- O2-Version: {ver}")
            # F49: tb_logger needs the ingestion-token API of the pinned version
            tested = tested_version()
            if _vtuple(ver) and _vtuple(ver) < _vtuple(tested):
                record("1.1a", f"O2-Version {ver}", False,
                       f"älter als getestet ({tested}): keine Ingestion-Tokens. Container aktualisieren "
                       f"oder neu mit `tb logs server up` (installiert {tested})")
                raise Abort(f"O2 {ver} zu alt")
            # F48: login and org first, before anything is written to the O2
            code, orgs = o2.organizations()
            if code == 401:
                record("1.1b", f"Login `{user}`", False,
                       "HTTP 401: E-Mail/Passwort wie beim Login in der O2-Weboberfläche")
                raise Abort("Login abgelehnt")
            ids = [i for i, _ in orgs]
            listed = ", ".join(f"`{i}`" + (f" ({n})" if n and n != i else "") for i, n in orgs) or "keine"
            record("1.1b", f"Login und Organisation `{a.org}`", a.org in ids, f"Organisationen: {listed}")
            if a.org not in ids:
                raise Abort(f"Organisation `{a.org}` gibt es nicht. Neu starten mit --org "
                            f"{ids[0] if ids else '<identifier>'}" + ("" if ids else
                            " (erst in der O2-Weboberfläche eine Organisation anlegen)"))
            gate = Proxy(target.hostname, target.port or 80).start()
            via = f"http://127.0.0.1:{gate.port}"
            p = run_py(homes["local"], SETUP, port, "", "-", "", instance, a.org)
            if p.returncode != 0:
                raise Abort("Manifest anlegen: " + p.stderr.strip()[-400:])
            p = run_py(homes["local"], CONNECT, via, user, a.org, **pw_env)
            r = last_json(p)
            record("1.2", "`connect` an das vorhandene O2 (Admin-Login, legt Token an)", r.get("ok") is True,
                   json.dumps(r)[:300] or p.stderr.strip()[-300:])
            if not r.get("ok"):
                raise Abort("connect gescheitert")
            want_endpoint = via
        else:
            # ---- 1 setup + server up
            write_env(env_file, f"OPENOBSERVE_ROOT_EMAIL={ROOT_EMAIL}\n"
                                f"OPENOBSERVE_ROOT_PASSWORD={password}\n")
            p = run_py(homes["local"], SETUP, port, "", "-", a.image, instance, a.org)
            if p.returncode != 0:
                raise Abort("Manifest anlegen: " + p.stderr.strip()[-400:])
            image = a.image or _manifest_value(homes["local"], "image")
            if not image:
                raise Abort("Image-Name nicht aus dem Manifest lesbar")
            head.append(f"- Image: `{image}`")
            t0 = time.monotonic()
            if docker("image", "inspect", image).returncode == 0:
                pull = subprocess.CompletedProcess([], 0, "", "")
                record("1.1", f"Image ({image})", True, "lokal vorhanden")
            else:
                pull = docker("pull", image, timeout=1800)
                record("1.1", f"Image laden ({image})", pull.returncode == 0,
                       f"{time.monotonic() - t0:.0f}s " + (pull.stderr.strip()[-300:] if pull.returncode else ""))
            if pull.returncode != 0:
                raise Abort("Image nicht ladbar; mit --image einen anderen Ort angeben")
            t0 = time.monotonic()
            p = run_tb(homes["local"], "logs", "server", "up")
            created_container = docker("inspect", CONTAINER).returncode == 0
            record("1.2", "`tb logs server up`", p.returncode == 0,
                   f"rc {p.returncode}, {time.monotonic() - t0:.0f}s; " + (p.stdout + p.stderr).strip()[-300:])
            if p.returncode != 0:
                if created_container:
                    st = docker("inspect", CONTAINER, "--format",
                                "{{.State.Status}} exit={{.State.ExitCode}} restarts={{.RestartCount}} "
                                "oom={{.State.OOMKilled}} error={{.State.Error}}")
                    logs = docker("logs", "--tail", "40", CONTAINER, timeout=60)
                    record("1.2a", "Container-Zustand und `docker logs --tail 40`", None,
                           st.stdout.strip() + " || " + (logs.stdout + logs.stderr).strip()[-1500:])
                raise Abort("server up gescheitert")
            o2 = O2(f"http://127.0.0.1:{port}", user, password, a.org)
            head.append(f"- O2-Version: {o2.version()}")
            want_endpoint = f"http://127.0.0.1:{port}"

        env = read_env(env_file)
        SECRETS_SEEN.add(env.get("OPENOBSERVE_INGEST_TOKEN", ""))
        tokens[env.get("OPENOBSERVE_INGEST_USER", "")] = "local"
        manifest_text = (homes["local"] / "tb-manifest.yaml").read_text(encoding="utf-8")
        mode_ok = os.name != "posix" or (env_file.stat().st_mode & 0o077) == 0
        name_ok = re.fullmatch(rf"tb-logger-{re.escape(instance)}-[0-9a-f]{{8}}",
                               env.get("OPENOBSERVE_INGEST_USER", "")) is not None
        record("1.3", "Token in .env (0600), Name je Installation (E23), Endpoint im Manifest, "
               "kein Passwort/Token im Manifest",
               bool(env.get("OPENOBSERVE_INGEST_TOKEN")) and mode_ok and name_ok
               and want_endpoint in manifest_text
               and password not in manifest_text
               and env.get("OPENOBSERVE_INGEST_TOKEN", "x") not in manifest_text,
               f"Token-Name {env.get('OPENOBSERVE_INGEST_USER')}, .env-Modus "
               f"{oct(env_file.stat().st_mode & 0o777) if os.name == 'posix' else 'n/a'}")
        if not ex:
            leftovers = list(homes["local"].glob(".o2-env-*"))
            insp = docker("inspect", CONTAINER, "--format", "{{json .Args}} {{json .Config.Cmd}}")
            record("1.4", "temporäre --env-file gelöscht, Passwort nicht in den Container-Argumenten",
                   not leftovers and password not in insp.stdout, f"übrig: {leftovers}")
            st = run_tb(homes["local"], "logs", "server", "status")
            record("1.5", "`tb logs server status`", st.returncode == 0 and "healthy: True" in st.stdout,
                   st.stdout.strip()[-200:])

        # ---- 2 send + read back
        marker = f"o2c-{run_id}-a"
        p = run_py(homes["local"], SEND, marker, 0, 30, json.dumps(RAW))
        r = last_json(p)
        pend = {c: v.get("pending") for c, v in r.get("status", {}).items()}
        record("2.1", "Senden: flush True, nichts offen", p.returncode == 0 and r.get("flush") is True
               and all(v == 0 for v in pend.values()),
               f"rc {p.returncode}, {r.get('flush_s')}s, offen {pend}; " + "; ".join(tb_lines(p.stderr))[:300])
        got = {c: o2.wait_hits(s, since_us, marker, 1) for c, s in STREAMS.items()}
        names = o2.streams()
        record("2.2", "Streams automatisch angelegt", set(STREAMS.values()) <= names,
               f"vorhanden: {sorted(n for n in names if n)}")
        counts = {c: len(h) for c, h in got.items()}
        record("2.3", "je Kategorie genau 1 Eintrag angekommen (keine Duplikate)",
               counts == {"system": 1, "audit": 1, "error": 1}, f"{counts}")
        all_hits = [h for hs in got.values() for h in hs]
        check_anonymized("2.4", all_hits, str(Path.home()))
        same, diffs = True, []
        for c, hs in got.items():
            loc = local_entries(homes["local"], c, marker)
            if not hs or not loc:
                same = False
                diffs.append(f"{c}: fehlt")
                continue
            h, l = hs[0], loc[0]
            if h.get("msg") != l.get("msg") or int(h.get("_timestamp", 0)) != int(l["_timestamp"]):
                same = False
                diffs.append(f"{c}: msg/_timestamp verschieden")
        record("2.5", "O2 = lokale Datei (msg und _timestamp gleich)", same, "; ".join(diffs))
        if got["audit"]:
            keys = sorted(k for k in got["audit"][0] if k.startswith("audit"))
            record("2.6", "Audit-Felder in O2 (flach)", None, ", ".join(keys)[:300])

        # ---- 3 outage
        if ex:
            gate.stop()                        # "O2 down" without touching the owner's container
        else:
            docker("stop", CONTAINER, timeout=120)
        marker_o = f"o2c-{run_id}-o"
        t0 = time.monotonic()
        p = run_py(homes["local"], SEND, marker_o, OUTAGE_N, 3, json.dumps(RAW))
        took = time.monotonic() - t0
        r = last_json(p)
        said = [l for l in tb_lines(p.stderr) if "cannot send" in l or "error:" in l]
        local_n = len(local_entries(homes["local"], "error", marker_o))
        record("3.1", f"O2 aus: App blockiert nicht, {OUTAGE_N} Einträge lokal, flush False",
               p.returncode == 0 and r.get("flush") is False and local_n == OUTAGE_N and took < 30,
               f"Prozess {took:.1f}s, flush {r.get('flush')} in {r.get('flush_s')}s, lokal {local_n}")
        record("3.2", "genau eine laute Zeile auf stderr", len(said) == 1, " | ".join(said)[:400])
        pend = r.get("status", {}).get("error", {}).get("pending", 0)
        record("3.3", "`status`: error hat Offenes", pend > 0, f"offen {pend} Bytes")
        if ex:
            gate = Proxy(target.hostname, target.port or 80, port=gate.port).start()
        else:
            docker("start", CONTAINER, timeout=120)
        end = time.monotonic() + 120
        while not o2.healthy() and time.monotonic() < end:
            time.sleep(1)
        p = run_py(homes["local"], SEND, marker_o + "-x", 1, 60, json.dumps(RAW))
        r = last_json(p)
        hits = o2.wait_hits(STREAMS["error"], since_us, marker_o + " ", OUTAGE_N, timeout=120)
        record("3.4", f"O2 wieder da: Rückstand gesendet, genau {OUTAGE_N}, keine Duplikate",
               r.get("flush") is True and len(hits) == OUTAGE_N,
               f"flush {r.get('flush')}, in O2 {len(hits)}; " + "; ".join(tb_lines(p.stderr))[:200])

        # ---- 4 second connect (token name taken) + TLS remote
        direct = ex or f"http://127.0.0.1:{port}"
        p = run_py(homes["second"], SETUP, free_port(), "", "-", a.image, instance, a.org)
        p = run_py(homes["second"], CONNECT, direct, user, a.org, **pw_env)
        r = last_json(p)
        env2 = read_env(homes["second"] / ".env")
        second_token = env2.get("OPENOBSERVE_INGEST_TOKEN", "")
        SECRETS_SEEN.add(second_token)
        tokens[env2.get("OPENOBSERVE_INGEST_USER", "")] = "second"
        record("4.1", "2. Installation am selben O2: `connect` klappt, eigener Token-Name (D13/E23)",
               r.get("ok") is True and r.get("token_name") != env.get("OPENOBSERVE_INGEST_USER"),
               json.dumps(r)[:400] or p.stderr.strip()[-300:])
        if r.get("ok"):
            m2 = f"o2c-{run_id}-b"
            p = run_py(homes["second"], SEND, m2, 0, 30, json.dumps(RAW))
            hits = o2.wait_hits(STREAMS["error"], since_us, m2, 1)
            record("4.2", "Senden mit dem 2. Token", last_json(p).get("flush") is True and len(hits) == 1,
                   f"in O2 {len(hits)}; gleicher Token wie 1.: {second_token == env.get('OPENOBSERVE_INGEST_TOKEN')}")

        proxy = Proxy(target.hostname if ex else "127.0.0.1", (target.port or 80) if ex else port,
                      tls=True).start()
        tls_url = f"https://127.0.0.1:{proxy.port}"
        p = run_py(homes["tls"], SETUP, free_port(), "", str(CERTS / "ca.pem"), a.image, instance, a.org)
        p = run_py(homes["tls"], CONNECT, tls_url, user, a.org, **pw_env)
        r = last_json(p)
        record("4.3", "`connect` über TLS mit eigener CA (3. Installation, eigener Token)",
               r.get("ok") is True, json.dumps(r)[:300] or p.stderr.strip()[-300:])
        tokens[read_env(homes["tls"] / ".env").get("OPENOBSERVE_INGEST_USER", "")] = "tls"
        if not r.get("ok"):                    # still test sending over TLS with the first token
            write_env(homes["tls"] / ".env",
                      f"OPENOBSERVE_INGEST_USER={env.get('OPENOBSERVE_INGEST_USER')}\n"
                      f"OPENOBSERVE_INGEST_TOKEN={env.get('OPENOBSERVE_INGEST_TOKEN')}\n")
            run_py(homes["tls"], SETUP, free_port(), tls_url, str(CERTS / "ca.pem"), a.image, instance, a.org)
        SECRETS_SEEN.add(read_env(homes["tls"] / ".env").get("OPENOBSERVE_INGEST_TOKEN", ""))
        m3 = f"o2c-{run_id}-t"
        p = run_py(homes["tls"], SEND, m3, 0, 30, json.dumps(RAW))
        counts = {c: len(o2.wait_hits(s, since_us, m3, 1)) for c, s in STREAMS.items()}
        record("4.4", "Senden über TLS mit Zertifikatsprüfung", last_json(p).get("flush") is True
               and counts == {"system": 1, "audit": 1, "error": 1},
               f"{counts}; " + "; ".join(tb_lines(p.stderr))[:200])

        write_env(homes["wrongca"] / ".env",
                  f"OPENOBSERVE_INGEST_USER={env.get('OPENOBSERVE_INGEST_USER')}\n"
                  f"OPENOBSERVE_INGEST_TOKEN={env.get('OPENOBSERVE_INGEST_TOKEN')}\n")
        run_py(homes["wrongca"], SETUP, free_port(), tls_url, "", a.image, instance, a.org)   # system CAs only
        m4 = f"o2c-{run_id}-w"
        p = run_py(homes["wrongca"], SEND, m4, 0, 5, json.dumps(RAW))
        r = last_json(p)
        time.sleep(5)
        arrived = sum(len([h for h in o2.hits(s, since_us) if m4 in json.dumps(h)]) for s in STREAMS.values())
        said = [l for l in tb_lines(p.stderr) if "cannot send" in l]
        record("4.5", "falsche CA: nichts gesendet, laut (Zertifikat), lokal vorhanden",
               r.get("flush") is False and arrived == 0 and len(said) >= 1
               and any("CERTIFICATE" in l.upper() for l in said)
               and len(local_entries(homes["wrongca"], "error", m4)) == 1,
               f"in O2 {arrived}; " + " | ".join(said)[:300])

        # ---- 5 down / clean up
        if ex:
            codes = {n: o2.disable_token(n) for n in tokens if n}
            tokens.clear()
            record("5.1", "Test-Tokens im vorhandenen O2 deaktiviert (O2 kann nicht löschen)",
                   bool(codes) and all(c == 200 for c in codes.values()), json.dumps(codes))
        else:
            p = run_tb(homes["local"], "logs", "server", "down")
            gone = docker("inspect", CONTAINER).returncode != 0
            data_left = any((homes["local"] / ".data" / "openobserve").glob("*"))
            record("5.1", "`tb logs server down`: Container weg, Daten bleiben", p.returncode == 0 and gone
                   and data_left, f"rc {p.returncode}, Container weg {gone}, Daten da {data_left}")
            created_container = not gone
    except Abort as e:
        record("X", "abgebrochen", False, str(e))
    except Exception as e:                     # report what broke, then clean up
        record("X", "unerwarteter Fehler im Skript", False, f"{type(e).__name__}: {e}")
    finally:
        if proxy:
            proxy.stop()
        if gate:
            gate.stop()
        if ex and tokens:                      # aborted half-way: still switch our tokens off
            for n in [n for n in tokens if n]:
                try:
                    O2(ex, user, password, a.org).disable_token(n)
                except Exception:
                    pass
        if created_container and not a.keep:
            docker("rm", "-f", CONTAINER, timeout=120)
        if not a.keep:
            shutil.rmtree(base, ignore_errors=True)

    write_report(Path(a.out), head, time.time() - started, base if a.keep else None)
    failed = [r for r in RESULTS if r[2] == "FAIL"]
    print(f"\n{len(RESULTS)} Prüfungen, {len(failed)} FAIL. Bericht: {Path(a.out).resolve()}")
    return 1 if failed else 0


def _manifest_value(home: Path, key: str) -> str:
    p = run_py(home, "from toolboxv2 import tb_manifest as tm; "
                     f"print({MARK!r} + str(tm.get_manifest().observability.server.{key}))")
    return value_of(p) if p.returncode == 0 else ""


def write_report(out: Path, head: list, secs: float, kept) -> None:
    lines = ["# tb_logger — O2-Prüfung auf dem Owner-Rechner", ""] + head
    lines += [f"- Dauer: {secs:.0f}s" + (f", Ordner behalten: `{kept}`" if kept else ""), "",
              "| Nr | Prüfung | Ergebnis | Detail |", "|---|---|---|---|"]
    for nr, what, mark, detail in RESULTS:
        lines.append(f"| {nr} | {what} | {mark} | {detail.replace('|', '/')} |")
    lines += ["", "Bitte diese Datei an Claude zurückgeben. Passwörter und Tokens sind durch *** ersetzt."]
    out.write_text(mask("\n".join(lines)) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
