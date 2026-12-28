#!/usr/bin/env python3
"""
cli_worker_manager.py - `tb workers`: starts, watches and stops the processes of tb_web

| Process | Command | When |
|---|---|---|
| web | python -m toolboxv2.tb_web web <app> | nginx on: workers.http[0].workers times, one port each |
| bg | python -m toolboxv2.tb_web bg <app> | nginx on: workers.background.min..max, by load (tb_web specs §8) |
| ui | python -m toolboxv2.tb_core.localUI.desktop | always: localUI on 127.0.0.1:8467, one owner, the rest stand by |

Every process ends when its stdin closes, so none survives the manager.
"""

import argparse
import http.client
import json
import logging
import os
import platform
import secrets
import signal
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, field
from enum import Enum
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer
from pathlib import Path
from threading import Lock, RLock, Thread
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

from toolboxv2 import get_logger
from toolboxv2.tb_web.nginx import DEFAULT_BOX_AVAILABLE, DEFAULT_BOX_ENABLED, DEFAULT_CONF_PATH, NginxManager
from toolboxv2.utils.clis.cli_printing import (
    print_box_footer,
    print_box_header,
    print_separator,
    print_table_header,
    print_table_row,
)

logger = get_logger()

SYSTEM = platform.system().lower()
IS_WINDOWS = SYSTEM == "windows"
DEFAULT_APP = "toolboxv2.tb_web.default_app:app"
START_S = 60.0          # imports of a big app on a slow disk
NOTHING_TO_DO = 3       # exit code of a bg worker whose app registers no task (tb_web/__main__.py)
STOP_S = 15.0           # a worker gives running requests 5 s, a run is handed back at once
NGINX_AVOIDS_S = 5.5    # fail_timeout in tb_web/nginx.py is 5 s


class WorkerType(str, Enum):
    WEB = "web"
    BG = "bg"
    UI = "ui"


class WorkerState(str, Enum):
    STARTING = "starting"
    RUNNING = "running"
    STOPPING = "stopping"
    STOPPED = "stopped"
    FAILED = "failed"


def _type(name: Optional[str]) -> WorkerType:
    """"http" is the old name of web."""
    return WorkerType({"http": "web", None: "web"}.get(name, name))


def _nobody_on(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(1)
        return s.connect_ex(("127.0.0.1", port)) != 0


def _port(value: Any) -> int:
    port = int(value or 0)
    if not 0 <= port < 65536:
        raise ValueError(f"no port: {value!r}")
    return port


@dataclass
class WorkerInfo:
    worker_id: str
    worker_type: WorkerType
    process: subprocess.Popen
    port: int = 0
    state: WorkerState = WorkerState.STARTING
    started_at: float = field(default_factory=time.time)
    restart_count: int = 0
    health_latency_ms: float = 0.0
    healthy: bool = False
    fails: int = 0
    metrics: Dict[str, Any] = field(default_factory=dict)

    @property
    def pid(self) -> int:
        return self.process.pid

    def to_dict(self) -> Dict:
        return {
            "worker_id": self.worker_id, "worker_type": self.worker_type.value, "pid": self.pid,
            "port": self.port, "state": self.state.value, "started_at": self.started_at,
            "restart_count": self.restart_count, "health_latency_ms": self.health_latency_ms,
            "healthy": self.healthy, "node": "local", "uptime": time.time() - self.started_at,
            "metrics": self.metrics,
        }


@dataclass
class ClusterNode:
    node_id: str
    host: str
    port: int
    secret: str
    healthy: bool = False
    last_seen: float = 0.0
    workers: List[Dict] = field(default_factory=list)


# ============================================================================
# Cluster Manager
# ============================================================================

class ClusterManager:
    def __init__(self, secret: str = None):
        self._nodes: Dict[str, ClusterNode] = {}
        env_secret = os.environ.get("CLUSTER_SECRET")
        self._secret = secret or env_secret or secrets.token_hex(16)
        self._lock = Lock()
        self._running = False
        self._thread: Thread | None = None

    def add_node(self, host: str, port: int, secret: str) -> bool:
        node_id = f"{host}:{port}"
        try:
            conn = http.client.HTTPConnection(host, port, timeout=5)
            conn.request("GET", "/admin/manager/api/cluster/verify", headers={"X-Cluster-Secret": secret})
            resp = conn.getresponse()
            conn.close()
            if resp.status != 200:
                return False
        except Exception:
            return False

        with self._lock:
            self._nodes[node_id] = ClusterNode(node_id=node_id, host=host, port=port, secret=secret, healthy=True, last_seen=time.time())
        logger.info(f"Cluster: Added node {node_id}")
        return True

    def remove_node(self, node_id: str):
        with self._lock:
            self._nodes.pop(node_id, None)

    def start(self):
        if self._running:
            return
        self._running = True
        self._thread = Thread(target=self._monitor_loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False

    def _monitor_loop(self):
        while self._running:
            for node_id, node in list(self._nodes.items()):
                try:
                    conn = http.client.HTTPConnection(node.host, node.port, timeout=5)
                    conn.request("GET", "/admin/manager/api/workers", headers={"X-Cluster-Secret": node.secret})
                    resp = conn.getresponse()
                    data = json.loads(resp.read().decode())
                    conn.close()
                    for w in data:
                        w["node"] = node_id
                        w["port"] = _port(w.get("port"))        # goes into the nginx file
                    with self._lock:
                        node.workers = data
                        node.healthy = True
                        node.last_seen = time.time()
                except Exception:
                    with self._lock:
                        node.healthy = False
            time.sleep(10)

    def get_all_workers(self) -> List[Dict]:
        with self._lock:
            return [w for n in self._nodes.values() if n.healthy for w in n.workers]

    def get_remote_addresses(self) -> List[Tuple[str, int]]:
        with self._lock:
            return [(n.host, w["port"]) for n in self._nodes.values() if n.healthy
                    for w in n.workers if w.get("worker_type") == "web" and w.get("state") == "running"]

    @property
    def nodes(self) -> Dict[str, ClusterNode]:
        with self._lock:
            return dict(self._nodes)

    @property
    def secret(self) -> str:
        return self._secret


def live_ui_bind_host(config) -> str:
    """The live UI (dist + tray/wizard API) is never exposed: remote access goes
    through nginx -> web workers, not through 8467."""
    host = getattr(config.manager, "live_ui_host", "127.0.0.1") or "127.0.0.1"
    if host not in ("127.0.0.1", "localhost", "::1"):
        logger.warning(f"Live-UI: live_ui_host={host!r} ignored — binding 127.0.0.1 only")
        return "127.0.0.1"
    return host


# ============================================================================
# Worker Manager
# ============================================================================

class WorkerManager:
    def __init__(self, config, app: str = ""):
        self.config = config
        self.app = app or getattr(config, "app", "") or DEFAULT_APP
        self._workers: Dict[str, WorkerInfo] = {}
        self._lock = RLock()            # guards _workers
        self._nginx = NginxManager(config)
        self._cluster = ClusterManager()
        self._running = False
        self._no_background = False     # the app has neither background() nor service()

    # ------------------------------------------------------------------ one process

    def _command(self, kind: WorkerType, port: int) -> List[str]:
        py = [sys.executable, "-m"]
        if kind is WorkerType.UI:
            return [*py, "toolboxv2.tb_core.localUI.desktop", "--host", live_ui_bind_host(self.config),
                    "--port", str(port), "--standby", "--with-parent"]
        cmd = [*py, "toolboxv2.tb_web", kind.value, self.app, "--with-parent"]
        return cmd + ["--host", self.config.http_worker.host, "--port", str(port)] if port else cmd

    def _web_ports(self) -> range:
        """What nginx knows. The site file is written once, so it lists the most there can be."""
        first = int(self.config.http_worker.port)
        return range(first, first + max(self.config.http_worker.workers, self.config.nginx.max_http_workers))

    def _free_port(self) -> int:
        with self._lock:
            used = {w.port for w in self._workers.values() if w.worker_type is WorkerType.WEB}
        return next((p for p in self._web_ports() if p not in used and _nobody_on(p)), 0)

    def start(self, kind: WorkerType, port: int = 0, worker_id: str = "") -> Optional[WorkerInfo]:
        if kind is WorkerType.UI:
            port = self.config.manager.live_ui_port         # every replica waits for the same port
        elif kind is WorkerType.WEB:
            port = port or self._free_port()
            if not port:
                logger.error(f"No free web port in {self._web_ports()}. Raise nginx.max_http_workers in the "
                             "manifest, then: tb workers nginx-config --force")
                return None
        from toolboxv2.init_onboarding import ensure_secret
        ensure_secret()                 # into our environment, so that login and cookies of all workers share one
        worker_id = worker_id or f"{kind.value}_{secrets.token_hex(4)}"
        # A group of its own: Ctrl+C reaches only the manager, which then stops the workers in order.
        group = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if IS_WINDOWS else {"start_new_session": True}
        process = subprocess.Popen(self._command(kind, port), stdin=subprocess.PIPE, **group)
        info = WorkerInfo(worker_id, kind, process, port)
        with self._lock:
            self._workers[worker_id] = info
        logger.info(f"{kind.value} worker started: {worker_id} (PID {process.pid}, port {port or '-'})")
        return info

    def stop_worker(self, worker_id: str) -> bool:
        with self._lock:
            info = self._workers.pop(worker_id, None)
        if info is None:
            return False
        self._ask_to_end(info)
        self._wait_end(info)
        return True

    @staticmethod
    def _ask_to_end(info: WorkerInfo) -> None:
        info.state = WorkerState.STOPPING
        try:
            info.process.stdin.close()
        except OSError:
            pass

    @staticmethod
    def _wait_end(info: WorkerInfo) -> None:
        try:
            info.process.wait(STOP_S)
        except subprocess.TimeoutExpired:
            logger.warning(f"{info.worker_id} does not end within {STOP_S:.0f} s — killed")
            info.process.kill()
            info.process.wait()
        info.state = WorkerState.STOPPED
        logger.info(f"Worker stopped: {info.worker_id}")

    def restart_worker(self, worker_id: str) -> Optional[WorkerInfo]:
        with self._lock:
            info = self._workers.get(worker_id)
        if info is None:
            return None
        self.stop_worker(worker_id)
        return self.start(info.worker_type, info.port, worker_id)

    def _of(self, *kinds: WorkerType) -> List[WorkerInfo]:
        with self._lock:
            return [w for w in self._workers.values() if w.worker_type in kinds]

    # ------------------------------------------------------------------ watching

    def _watch(self) -> None:
        """Health, restarts and the number of background workers."""
        next_check = next_nodes = 0.0
        while self._running:
            now = time.monotonic()
            with self._lock:
                workers = list(self._workers.values())
            for w in workers:
                code = w.process.poll()
                if code is not None:
                    self._ended(w, code)
                elif now >= next_check:
                    self._check(w)
            if now >= next_check:
                next_check = now + self.config.manager.health_check_interval
            if self._web_count() and not self._no_background and now >= next_nodes:
                next_nodes = now + 2
                try:
                    self._scale_background()
                except Exception as e:                      # storage busy or broken: the workers go on
                    logger.warning(f"background workers: load unknown: {e}")
            time.sleep(0.5)

    def _ended(self, w: WorkerInfo, code: int) -> None:
        with self._lock:
            if self._workers.get(w.worker_id) is not w or not self._running:
                return                                      # stopped on purpose meanwhile
            del self._workers[w.worker_id]
        if w.worker_type is WorkerType.BG and code == NOTHING_TO_DO:
            self._no_background = True
            logger.info(f"{self.app} has no background tasks — no bg workers")
            return
        most = self.config.manager.max_restart_attempts
        if w.restart_count >= most:
            logger.error(f"[supervise] {w.worker_id} ended {most + 1} times (exit {code}) — giving up")
            w.state, w.healthy = WorkerState.FAILED, False
            with self._lock:
                self._workers[w.worker_id + ".failed"] = w
            return
        logger.warning(f"[supervise] {w.worker_id} ended (exit {code}) — restart {w.restart_count + 1}/{most}")
        time.sleep(self.config.manager.restart_delay)
        if self._running and (new := self.start(w.worker_type, w.port, w.worker_id)):
            new.restart_count = w.restart_count + 1

    def _check(self, w: WorkerInfo) -> None:
        if w.state is WorkerState.FAILED:
            return
        if w.worker_type is WorkerType.WEB:
            start = time.perf_counter()
            health = _ask(w.port, "/health", 2)
            w.healthy = bool(health and health.get("pid") == w.pid)
            w.health_latency_ms = (time.perf_counter() - start) * 1000
            if w.healthy:
                m = _ask(w.port, "/metrics", 2) or {}
                w.metrics = {"requests": m.get("requests_total", 0), "connections": m.get("ws_connections", 0),
                             "errors": m.get("requests_error", 0), "avg_latency_ms": m.get("avg_latency_ms", 0)}
        else:
            w.healthy = True            # bg has no port, a standby UI shares one: only the process counts
        if w.healthy:
            w.state, w.fails = WorkerState.RUNNING, 0
            if time.time() - w.started_at > 60:
                w.restart_count = 0     # only a worker that keeps failing is given up
        elif time.time() - w.started_at > START_S:
            w.fails += 1
            if w.fails >= 3:
                logger.warning(f"[supervise] {w.worker_id} does not answer — killed")
                w.process.kill()        # _ended() starts it again

    def _scale_background(self) -> None:
        """tb_web says how many are needed, the manifest gives the limits (E19)."""
        from toolboxv2.tb_web import bg
        own = self._of(WorkerType.BG)
        if any(time.time() - w.started_at < START_S and w.pid not in _beating() for w in own):
            return                      # the last one is still starting
        load, pids = bg.load(), {w.pid: w for w in own}
        free = [w for pid in load["free"] if (w := pids.get(pid))]
        want = bg.desired(len(own), load["waiting_s"], load["idle_s"] if free else 0)
        if want > len(own):
            for _ in range(want - len(own)):
                self.start(WorkerType.BG)
        elif want < len(own) and free:
            self.stop_worker(free[0].worker_id)

    # ------------------------------------------------------------------ all of them

    def _web_count(self) -> int:
        """Without nginx localUI answers itself and runs its tasks in its process: no web workers, unless
        there is an own app to serve."""
        return self.config.http_worker.workers if self.config.nginx.enabled or self.app != DEFAULT_APP else 0

    def start_all(self) -> bool:
        logger.info(f"Starting all services for {self.app}...")
        self._running = True
        self._start_processes()
        Thread(target=self._watch, daemon=True, name="tb-workers-watch").start()
        self._cluster.start()
        if self.config.nginx.enabled:
            self.write_nginx_config()
            if not self._nginx.is_installed():
                self._nginx.install()
            if not self._nginx.ensure_nginx_ready():
                logger.warning("nginx not fully configured — workers running but nginx may not route traffic")
            elif self._nginx.test_config() and not self._nginx.reload():
                self._nginx.start()
        return True

    def _start_processes(self) -> None:
        for port in list(self._web_ports())[:self._web_count()]:
            self.start(WorkerType.WEB, port)
        if self._web_count() and not self._no_background:
            for _ in range(self.config.background.min):
                self.start(WorkerType.BG)
        for _ in range(max(1, self.config.manager.live_ui_replicas)):
            self.start(WorkerType.UI)

    def _stop_processes(self) -> None:
        with self._lock:
            workers = list(self._workers.values())
            self._workers.clear()
        for w in workers:
            self._ask_to_end(w)
        for w in workers:
            self._wait_end(w)

    def stop_all(self) -> None:
        logger.info("Stopping all services...")
        self._running = False
        self._cluster.stop()
        self._stop_processes()
        state_file().unlink(missing_ok=True)
        logger.info("All services stopped")

    def restart_all(self) -> bool:
        """All workers anew, the manager, its API and its PID stay. Short outage; update has none."""
        logger.info("Restarting all services in-place...")
        self._no_background = False
        self._stop_processes()
        self._start_processes()
        return True

    def rolling_update(self) -> None:
        """One web worker after the other, on its own port. A single one gets its successor first, on a
        free port. nginx avoids a port for a while after it was dead, so the next old worker ends only
        after that."""
        logger.info("Starting rolling update...")
        web = self._of(WorkerType.WEB)
        for w in web:
            free = self._free_port() if len(web) == 1 else 0
            new = self.start(WorkerType.WEB, free) if free else self.restart_worker(w.worker_id)
            end = time.monotonic() + START_S
            while new and not (_ask(new.port, "/health", 2) or {}).get("pid") == new.pid:
                if time.monotonic() > end or new.process.poll() is not None:
                    if free:
                        self.stop_worker(new.worker_id)
                    logger.error(f"Rolling update stopped: the new {new.worker_id} does not answer. The others "
                                 "still run the old version")
                    return
                time.sleep(0.2)
            time.sleep(NGINX_AVOIDS_S)
            if free:
                self.stop_worker(w.worker_id)
        for w in self._of(WorkerType.UI):           # the new one waits for the port and takes over
            self.start(WorkerType.UI)
            self.stop_worker(w.worker_id)
        for w in self._of(WorkerType.BG):
            self.restart_worker(w.worker_id)
        logger.info("Rolling update complete")

    def scale_workers(self, kind: WorkerType, target: int) -> Dict[str, Any]:
        if kind is WorkerType.UI:
            return {"status": "error", "message": "ui is scaled by services.manager.live_ui_replicas"}
        current, started, stopped = self._of(kind), [], []
        for _ in range(target - len(current)):
            if info := self.start(kind):
                started.append(info.worker_id)
        for w in current[max(0, target):]:
            self.stop_worker(w.worker_id)
            stopped.append(w.worker_id)
        return {"status": "ok" if len(current) + len(started) - len(stopped) == target else "error",
                "started": started, "stopped": stopped}

    # ------------------------------------------------------------------ nginx and cluster

    def write_nginx_config(self, force: bool = False) -> bool:
        """Only once: certbot owns the file afterwards."""
        ports = self._web_ports()
        return self._nginx.write_site_config(len(ports), ports.start, force=force,
                                             remote_nodes=self._cluster.get_remote_addresses(),
                                             own_app=self.app != DEFAULT_APP)

    def reload_nginx(self) -> bool:
        if self._nginx.test_config():
            return self._nginx.reload()
        logger.error("Nginx config test failed — reload skipped")
        return False

    def add_cluster_node(self, host: str, port: int, secret: str) -> bool:
        """Its web workers become backup servers in the site file; certbot lines there are lost."""
        if not self._cluster.add_node(host, port, secret):
            return False
        return self.write_nginx_config(force=True) and self.reload_nginx() if self.config.nginx.enabled else True

    @property
    def cluster_secret(self) -> str:
        return self._cluster.secret

    # ------------------------------------------------------------------ reports

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            workers = {wid: w.to_dict() for wid, w in self._workers.items()}
        nodes = self._cluster.nodes
        return {
            "running": self._running, "platform": SYSTEM, "platform_warning": self._nginx.platform_warning,
            "app": self.app, "workers": workers,
            "nginx": {"installed": self._nginx.is_installed(), "ssl_available": self._nginx.ssl_available,
                      "version": self._nginx.get_version()},
            "cluster": {"nodes": len(nodes), "healthy_nodes": sum(n.healthy for n in nodes.values())},
        }

    def get_workers(self) -> List[Dict]:
        with self._lock:
            local = [w.to_dict() for w in self._workers.values()]
        return local + self._cluster.get_all_workers()

    def get_metrics(self) -> Dict[str, Any]:
        web = self._of(WorkerType.WEB)
        return {
            "total_workers": len(self._of(*WorkerType)), "http_workers": len(web),
            "bg_workers": len(self._of(WorkerType.BG)),
            **{f"total_{k}": sum(w.metrics.get(k, 0) for w in web) for k in ("requests", "connections", "errors")},
            "avg_latency_ms": sum(w.metrics.get("avg_latency_ms", 0) for w in web) / len(web) if web else 0,
        }

    def get_health(self) -> Dict[str, Any]:
        with self._lock:
            workers = list(self._workers.values())
        return {
            "healthy": bool(workers) and all(w.healthy for w in workers),
            "workers": {w.worker_id: {"healthy": w.healthy, "state": w.state.value,
                                      "latency_ms": w.health_latency_ms} for w in workers},
            "nginx": {"installed": self._nginx.is_installed(), "ssl": self._nginx.ssl_available},
        }


def _ask(port: int, path: str, timeout: float) -> Optional[dict]:
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
        conn.request("GET", path)
        resp = conn.getresponse()
        return json.loads(resp.read()) if resp.status == 200 else None
    except (OSError, ValueError, http.client.HTTPException):
        return None


def _beating() -> set:
    """PIDs of the background workers that have reported."""
    from toolboxv2.tb_web import runs
    ns = runs._ns()
    return {w["pid"] for k in ns.list("w::") if (w := ns.get_json(k))}


# ============================================================================
# Web UI
# ============================================================================

class ManagerAPI(BaseHTTPRequestHandler):
    manager: 'WorkerManager' = None

    def log_message(self, format, *args):
        pass  # Silent

    def _check_auth(self) -> bool:
        """Routes mit Secret-Pflicht; GET / + /api/health sind offen (Status-Homepage, kein Secret-Spill).

        Browser kann keinen X-Cluster-Secret-Header senden -> bisher 403 auf /.
        ponytail: UI-Login (localStorage->Header) spaeter, wenn UI-Formulare kommen.
        """
        path = urlparse(self.path).path
        path = path.rstrip("/") or "/"
        if self.command == "GET" and path in ("/", "/api/health"):
            return True
        secret = self.headers.get("X-Cluster-Secret", "")
        if secret and secret == self.manager.cluster_secret:
            return True
        self.send_response(403)
        self.end_headers()
        return False

    def do_GET(self):
        if not self._check_auth():
            return
        path = urlparse(self.path).path
        if path.startswith("/admin/manager"):
            path = path[14:]  # Strip legacy prefix for cluster compat
        path = path.rstrip("/") or "/"

        if path == "/":
            # ponytail: Status-Homepage statt 404 (Browser-Ziel 9010). Echtes UI spaeter.
            self._json({"service": "ToolBoxV2 Worker Manager", "status": "running",
                        "auth": "API routes require X-Cluster-Secret header",
                        "endpoints": ["/api/status", "/api/workers", "/api/metrics", "/api/health"]})
        elif path == "/api/status":
            self._json(self.manager.get_status())
        elif path == "/api/workers":
            self._json(self.manager.get_workers())
        elif path == "/api/metrics":
            self._json(self.manager.get_metrics())
        elif path == "/api/health":
            self._json(self.manager.get_health())
        elif path == "/api/cluster/verify":
            secret = self.headers.get("X-Cluster-Secret")
            if secret == self.manager.cluster_secret:
                self._json({"status": "ok"})
            else:
                self.send_response(403)
                self.end_headers()
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        if not self._check_auth():
            return
        path = urlparse(self.path).path
        if path.startswith("/admin/manager"):
            path = path[14:]
        path = path.rstrip("/") or "/"
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length) if length else b""
        try:
            data = json.loads(body) if body else {}
        except Exception:
            data = {}

        if path == "/api/workers/start":
            results = []
            for _ in range(data.get("count", 1)):
                info = self.manager.start(_type(data.get("type")))
                if info:
                    results.append(info.to_dict())
            self._json({"status": "ok", "workers": results})
        elif path == "/api/workers/stop":
            done = self.manager.stop_worker(data.get("worker_id"))
            self._json({"status": "ok"} if done else {"status": "error", "message": "unknown worker_id"})
        elif path == "/api/workers/restart":
            info = self.manager.restart_worker(data.get("worker_id"))
            self._json({"status": "ok", "worker": info.to_dict() if info else None})
        elif path == "/api/rolling-update":
            Thread(target=self.manager.rolling_update, daemon=True).start()
            self._json({"status": "ok"})
        elif path == "/api/restart":
            Thread(target=self.manager.restart_all, daemon=True).start()
            self._json({"status": "ok"})
        elif path == "/api/scale":
            try:
                kind, count = _type(data.get("type")), int(data.get("count", 1))
            except (TypeError, ValueError) as e:
                return self._json({"status": "error", "message": str(e)}, 400)
            self._json(self.manager.scale_workers(kind, count))
        elif path == "/api/shutdown":
            self.manager._running = False       # the main thread stops everything
            self._json({"status": "ok"})
        elif path == "/api/nginx/reload":
            self._json({"status": "ok" if self.manager.reload_nginx() else "error"})
        elif path == "/api/cluster/join":
            self._json({"status": "ok" if self.manager.add_cluster_node(data.get("host"), data.get("port", 9000),
                                                                        data.get("secret")) else "error"})
        else:
            self.send_response(404)
            self.end_headers()

    def _json(self, data: Any, status: int = 200):
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(data, default=str).encode())


def run_manager_api(manager: WorkerManager, host: str, port: int) -> HTTPServer:
    """Listens on the first free port of five; the state file says which."""
    ManagerAPI.manager = manager
    for i in range(5):
        try:
            server = ThreadingHTTPServer((host, port + i), ManagerAPI)
            break
        except OSError:
            if i == 4:
                raise
    Thread(target=server.serve_forever, daemon=True, name="tb-workers-api").start()
    logger.info(f"Cluster API listening on {host}:{server.server_port}")
    return server


# ============================================================================
# CLI
# ============================================================================

def state_file() -> Path:
    """Port, PID and secret of the running manager; tb_web reads it for /live/mgr."""
    from toolboxv2.tb_manifest import info_dir
    return info_dir() / "tb_workers.json"


def _read_manager_state() -> Optional[dict]:
    try:
        return json.loads(state_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _write_manager_state(state: dict) -> None:
    path = state_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    # It holds the API secret: owner-only from the first byte.
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w", encoding="utf-8") as f:
        json.dump(state, f)
    os.chmod(path, 0o600)


def _is_process_alive(pid: int) -> bool:
    if pid is None:
        return False
    if IS_WINDOWS:
        # os.kill(pid, 0) raises OSError WinError 87 on Windows — unusable.
        try:
            import ctypes
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            STILL_ACTIVE = 259
            h = ctypes.windll.kernel32.OpenProcess(
                PROCESS_QUERY_LIMITED_INFORMATION, False, pid
            )
            if not h:
                return False
            try:
                exit_code = ctypes.c_ulong()
                if ctypes.windll.kernel32.GetExitCodeProcess(
                    h, ctypes.byref(exit_code)
                ):
                    return exit_code.value == STILL_ACTIVE
                return False
            finally:
                ctypes.windll.kernel32.CloseHandle(h)
        except Exception:
            return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _print_status_table(d: dict) -> None:
    """Render worker status (get_status dict) as human-readable tables."""
    w = d.get("workers", {})
    if not isinstance(w, dict):
        w = {x.get("worker_id", "?"): x for x in w}
    wlist = list(w.values())
    healthy = sum(1 for x in wlist if x.get("healthy"))
    ng, cl = d.get("nginx", {}), d.get("cluster", {})

    print_box_header("SYSTEM STATUS", "*")
    sys_w = [20, 50]
    print_table_header([("Property", 20), ("Value", 50)], sys_w)
    for k, v in (
        ("Platform", str(d.get("platform", "?"))),
        ("Running", "yes" if d.get("running") else "no"),
        ("Nginx", f"{'installed' if ng.get('installed') else 'missing'} "
                  f"({'SSL' if ng.get('ssl_available') else 'no SSL'})"),
        ("App", str(d.get("app", "?"))),
        ("Cluster", f"{cl.get('nodes', 0)} ({cl.get('healthy_nodes', 0)} healthy)"),
        ("Workers", f"{len(wlist)} ({healthy} ok, {len(wlist) - healthy} fail)"),
    ):
        print_table_row([k, v], sys_w, ["cyan", "white"])
    print_separator("-", 76)

    print_box_header("WORKERS", "*")
    wk_w = [20, 8, 8, 6, 14, 8]
    print_table_header(
        [("Worker ID", 20), ("Typ", 8), ("PID", 8), ("Port", 6),
         ("State", 14), ("Uptime", 8)], wk_w)
    for wid, x in sorted(w.items(), key=lambda kv: (kv[1].get("worker_type", ""), kv[0])):
        s = int(x.get("uptime") or 0)
        upt = f"{s // 3600}h{(s % 3600) // 60:02d}m" if s >= 3600 else f"{s // 60}m"
        ok = x.get("healthy")
        print_table_row(
            [str(wid)[:20], str(x.get("worker_type", "?"))[:8],
             str(x.get("pid", "-"))[:8], str(x.get("port", "-"))[:6],
             f"{'OK' if ok else 'FAIL'} {x.get('state', '?')}"[:14], upt[:8]],
            wk_w,
            ["white", "cyan", "white", "white", "green" if ok else "red", "white"])
    print_box_footer()


def _call_manager(method: str, path: str, body: Optional[dict] = None, timeout: float = 60) -> Any:
    """Ask the running manager; ends with a clear line when there is none."""
    state = _read_manager_state()
    if not state or not _is_process_alive(state.get("pid")):
        print("✗ Kein laufender Manager gefunden. Start: tb workers start")
        sys.exit(1)
    try:
        conn = http.client.HTTPConnection(state["api_host"], state["api_port"], timeout=timeout)
        conn.request(method, path, json.dumps(body or {}) if method == "POST" else None,
                     {"X-Cluster-Secret": state.get("secret", "")})
        resp = conn.getresponse()
        data = resp.read()
    except OSError as e:
        print(f"✗ Manager nicht erreichbar ({state['api_host']}:{state['api_port']}): {e}")
        sys.exit(1)
    if resp.status != 200:
        print(f"✗ API-Fehler: {resp.status} {resp.reason}")
        sys.exit(1)
    return json.loads(data)


def stop_running() -> bool:
    """Stop the manager of this TB_HOME, if one runs."""
    state = _read_manager_state()
    if not state or not _is_process_alive(state.get("pid")) or not _manager_answers(state):
        return False
    _call_manager("POST", "/api/shutdown")
    end = time.monotonic() + STOP_S + 5
    while state_file().exists() and time.monotonic() < end:
        time.sleep(0.1)
    return not state_file().exists()


def _start(manager: WorkerManager) -> None:
    state = _read_manager_state()
    if state and _is_process_alive(state.get("pid")) and _manager_answers(state):
        print(f"⚠️  Manager läuft bereits (PID {state['pid']}). Keine neuen Worker gestartet.")
        return

    def end(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, end)
    try:
        api = run_manager_api(manager, manager.config.manager.web_ui_host, manager.config.manager.web_ui_port)
        _write_manager_state({"pid": os.getpid(), "api_host": manager.config.manager.web_ui_host,
                              "api_port": api.server_port, "started_at": time.time(),
                              "secret": manager.cluster_secret})
        manager.start_all()
        while manager._running:
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)        # a second Ctrl+C must not leave workers behind
        manager.stop_all()


def _manager_answers(state: dict) -> bool:
    try:
        conn = http.client.HTTPConnection(state["api_host"], state["api_port"], timeout=2)
        conn.request("GET", "/api/status", headers={"X-Cluster-Secret": state.get("secret", "")})
        return conn.getresponse().status == 200
    except (OSError, http.client.HTTPException, KeyError):
        return False


def _nginx_init(nginx: NginxManager) -> None:
    """Adds the box-enabled include to nginx.conf if missing; never rewrites the file."""
    checks = nginx._check_nginx_includes()
    if not checks["conf_exists"]:
        print(f"✗ nginx.conf not found at {DEFAULT_CONF_PATH}")
        sys.exit(1)
    if checks["box_enabled"]:
        print("✓ nginx.conf already contains include box-enabled — nothing to do")
        return
    print(f"  nginx.conf at {DEFAULT_CONF_PATH} missing include box-enabled")
    print("  Patching (backup → nginx.conf.bak)...")
    if not nginx.patch_nginx_conf_include():
        print("✗ Patch failed — add manually to http block in nginx.conf:")
        print("      include /etc/nginx/box-enabled/*;")
        sys.exit(1)
    print("✓ Patched successfully")
    if not nginx.test_config():
        print("✗ nginx config test failed after patch — check manually")
        sys.exit(1)
    nginx.reload()
    print("✓ nginx reloaded")


def _nginx_check(nginx: NginxManager, patch: bool) -> None:
    checks = nginx._check_nginx_includes()

    def mark(ok):
        return "✓" if ok else "✗"
    print(f"nginx.conf path:     {DEFAULT_CONF_PATH}")
    print(f"conf exists:         {mark(checks['conf_exists'])}")
    print(f"box-enabled include: {mark(checks['box_enabled'])}")
    print(f"box-available dir:   {mark(Path(DEFAULT_BOX_AVAILABLE).exists())}")
    print(f"box-enabled dir:     {mark(Path(DEFAULT_BOX_ENABLED).exists())}")
    print(f"toolbox config:      {mark((Path(DEFAULT_BOX_AVAILABLE) / 'toolbox').exists())}")
    print(f"toolbox symlink:     {mark((Path(DEFAULT_BOX_ENABLED) / 'toolbox').exists())}")
    print(f"nginx installed:     {mark(nginx.is_installed())}")
    print(f"nginx version:       {nginx.get_version() or 'n/a'}")
    if checks["box_enabled"]:
        return
    if not patch:
        print("\n  Run: tb workers nginx-init   to patch automatically")
        sys.exit(1)
    print("\n  --patch set: patching nginx.conf...")
    if not nginx.patch_nginx_conf_include():
        sys.exit(1)
    print("✓ Done")


def main():
    parser = argparse.ArgumentParser(
        description="ToolBoxV2 Worker Manager",
        prog="tb workers",
        usage="""
tb workers start [--app mod:app]   Startet alle Worker (ohne --app: workers.app aus dem Manifest)
tb workers stop | restart          Stoppt alles / alle Worker neu, gleiche PID
tb workers status                  Tabellarische Übersicht (--json für raw JSON)
tb workers update                  Web-Worker nacheinander neu, ohne Ausfall

tb workers worker-start -t web|bg  Startet einen Worker im laufenden Manager
tb workers worker-stop -w <id>     Stoppt einen Worker
tb workers cluster-join --host H --port P --secret S

tb workers nginx-init              Patcht nginx.conf include (einmalig, non-invasiv)
tb workers nginx-check [--patch]   Status aller nginx Pfade
tb workers nginx-config [--force]  Schreibt box-available/toolbox
tb workers nginx-reload            test + reload

tb workers live                    Öffnet das /live Dashboard
tb workers debug [--port 8080]     Eine App im Vordergrund, neu laden bei Änderung""")
    parser.add_argument("command", nargs="?", default="start", choices=[
        "start", "stop", "restart", "status", "update", "worker-start", "worker-stop", "cluster-join",
        "nginx-init", "nginx-config", "nginx-reload", "nginx-check", "live", "debug"])
    parser.add_argument("--app", default="", help="start/debug: <Modul>:<Name der FastTB-App>")
    parser.add_argument("--force", action="store_true", help="nginx-config: Overwrite existing site config")
    parser.add_argument("--patch", action="store_true", help="nginx-check: Patch nginx.conf include if missing")
    parser.add_argument("-w", "--worker-id", help="worker-stop: Worker ID")
    parser.add_argument("-t", "--type", choices=["web", "bg", "http"], default="web", help="worker-start: Worker type")
    parser.add_argument("--host", help="cluster-join: Remote host")
    parser.add_argument("--port", type=int, help="cluster-join: Remote port / debug: port")
    parser.add_argument("--secret", help="cluster-join: Cluster secret")
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument("--json", action="store_true", help="status: raw JSON output instead of table")
    args = parser.parse_args()

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    from toolboxv2.tb_web.settings import load
    config = load()

    if args.command == "start":
        _start(WorkerManager(config, args.app))
    elif args.command == "stop":
        _call_manager("GET", "/api/status")         # says so when there is none
        print("✅ Gestoppt." if stop_running() else "⚠️  Stoppt noch, siehe Log.")
    elif args.command == "restart":
        _call_manager("POST", "/api/restart")
        print("✅ In-place Restart gestartet (async, gleiche PID).")
    elif args.command == "status":
        data = _call_manager("GET", "/api/status")
        print(json.dumps(data, indent=2)) if args.json else _print_status_table(data)
    elif args.command == "update":
        _call_manager("POST", "/api/rolling-update")
        print("✅ Rolling Update gestartet (async).")
    elif args.command == "worker-start":
        print(json.dumps(_call_manager("POST", "/api/workers/start", {"type": args.type}), indent=2))
    elif args.command == "worker-stop":
        answer = _call_manager("POST", "/api/workers/stop", {"worker_id": args.worker_id})
        print(json.dumps(answer))
        sys.exit(answer["status"] != "ok")
    elif args.command == "cluster-join":
        if not args.host:
            print("✗ --host required")
            sys.exit(1)
        body = {"host": args.host, "port": args.port or 9000, "secret": args.secret}
        if _call_manager("POST", "/api/cluster/join", body)["status"] != "ok":
            print("✗ Join failed")
            sys.exit(1)
        print(f"✓ Joined {body['host']}:{body['port']}")
    elif args.command == "nginx-init":
        _nginx_init(NginxManager(config))
    elif args.command == "nginx-check":
        _nginx_check(NginxManager(config), args.patch)
    elif args.command == "nginx-config":
        manager = WorkerManager(config)
        if not manager.write_nginx_config(force=args.force):
            print("✗ Failed — check logs")
            sys.exit(1)
        print(f"✓ Site config written (force={args.force})")
        if not manager._nginx.test_config():
            print("✗ nginx config test failed")
            sys.exit(1)
        print("✓ nginx config test passed")
    elif args.command == "nginx-reload":
        if not WorkerManager(config).reload_nginx():
            print("✗ config test or reload failed")
            sys.exit(1)
        print("✓ nginx reloaded")
    elif args.command == "live":
        workers = _call_manager("GET", "/api/status")["workers"].values()
        port = next((w["port"] for w in workers if w["worker_type"] == "web" and w["healthy"]),
                    config.manager.live_ui_port)
        url = f"http://127.0.0.1:{port}/live"
        print(f"  /live dashboard: {url}")
        import webbrowser
        webbrowser.open(url)
    elif args.command == "debug":
        import importlib
        module, _, attr = (args.app or config.app).partition(":")
        app = getattr(importlib.import_module(module), attr or "app")
        app.hot_reload = True
        app.serve(host="127.0.0.1", port=args.port or 8080)


if __name__ == "__main__":
    main()
