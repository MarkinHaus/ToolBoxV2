"""nginx in front of the web workers (specs.md §10).

Copied from NginxManager in utils/clis/cli_worker_manager.py (specs.md §2).
"""
from __future__ import annotations

import os
import platform
import shutil
import socket
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from toolboxv2.tb_logger import get_logger

logger = get_logger()

IS_WINDOWS, IS_MACOS = platform.system() == "Windows", platform.system() == "Darwin"
DEFAULT_NGINX_PATHS = ["/usr/sbin/nginx", "/usr/local/bin/nginx", "/opt/homebrew/bin/nginx", "C:\\nginx\\nginx.exe"]
DEFAULT_CONF_PATH = "C:\\nginx\\conf\\nginx.conf" if IS_WINDOWS else "/etc/nginx/nginx.conf"
_LOG = "logs/access.log" if IS_WINDOWS or IS_MACOS else "/var/log/nginx/access.log"
DEFAULT_BOX_AVAILABLE, DEFAULT_BOX_ENABLED = "/etc/nginx/box-available", "/etc/nginx/box-enabled"


def _has_ipv6() -> bool:
    try:
        with socket.socket(socket.AF_INET6) as s:
            s.bind(("::1", 0))
        return True
    except OSError:
        return False


class NginxManager:
    def __init__(self, config):
        self.config = config.nginx
        self._nginx_path = self._find_nginx()

    def _find_nginx(self) -> str | None:
        env_path = os.environ.get("NGINX_PATH")
        if env_path and os.path.exists(env_path):
            return env_path
        found = shutil.which("nginx")
        if found:
            return found
        for path in DEFAULT_NGINX_PATHS:
            if os.path.exists(path):
                return path
        return None

    def is_installed(self) -> bool:
        return self._nginx_path is not None

    def get_version(self) -> str | None:
        if not self._nginx_path:
            return None
        try:
            result = subprocess.run([self._nginx_path, "-v"], capture_output=True, text=True)
            return result.stderr.strip()
        except Exception:
            return None

    def install(self) -> bool:
        if IS_WINDOWS:
            logger.error("Windows: Download nginx from https://nginx.org/en/download.html")
            return False
        if IS_MACOS:
            try:
                subprocess.run(["brew", "install", "nginx"], check=True, capture_output=True)
                self._nginx_path = self._find_nginx()
                return self._nginx_path is not None
            except Exception:
                return False
        try:
            if shutil.which("apt-get"):
                subprocess.run(["sudo", "apt-get", "update"], check=True, capture_output=True)
                subprocess.run(["sudo", "apt-get", "install", "-y", "nginx"], check=True, capture_output=True)
            elif shutil.which("yum"):
                subprocess.run(["sudo", "yum", "install", "-y", "nginx"], check=True, capture_output=True)
            elif shutil.which("dnf"):
                subprocess.run(["sudo", "dnf", "install", "-y", "nginx"], check=True, capture_output=True)
            else:
                return False
            self._nginx_path = self._find_nginx()
            return self._nginx_path is not None
        except subprocess.CalledProcessError:
            return False
    # =========================================================================
    # NEW: Generate site config (for sites-available/toolbox)
    # =========================================================================
    def generate_site_config(self, workers: int, base_port: int, *, static_root: str = "",
                             remote_nodes: Optional[List[Tuple[str, int]]] = None, own_app: bool = False) -> str:
        """One worker group for HTTP, SSE and WS (specs.md §10). Goes into the http block.
        own_app: not the main site. Its routes come before files (§4), so nginx serves no files itself."""
        c = self.config
        if not static_root:
            from .endpoint import dist_dir
            static_root = str(dist_dir() or "/var/www/toolbox")
        group = "\n".join(
            [f"    server 127.0.0.1:{base_port + i} max_fails=1 fail_timeout=5s;" for i in range(workers)]
            + [f"    server {host}:{port} backup;" for host, port in remote_nodes or []])
        api = f"limit_req zone={c.rate_limit_zone} burst={c.rate_limit_burst} nodelay;" if c.rate_limit_enabled else ""
        auth = "limit_req zone=tb_auth_limit burst=10 nodelay;" if c.rate_limit_enabled else ""
        stream = "limit_req zone=tb_open_limit burst=60 nodelay;" if c.rate_limit_enabled else ""
        v6 = f"\n    listen [::]:{c.listen_port};" if _has_ipv6() else ""
        files = "    location / { proxy_pass http://tb_web; }" if own_app else f"""    root {static_root};

    location = / {{ try_files /index.html @tb_web; }}
    location / {{ try_files $uri @tb_web; }}
    location @tb_web {{ proxy_pass http://tb_web; }}"""
        return f"""# ToolBoxV2 site, written by tb_web. Workers: {base_port}-{base_port + workers - 1}
limit_req_zone $binary_remote_addr zone={c.rate_limit_zone}:10m rate={c.rate_limit_rate};
limit_req_zone $binary_remote_addr zone=tb_auth_limit:10m rate=1r/s;
limit_req_zone $binary_remote_addr zone=tb_open_limit:10m rate=10r/s;

log_format tb_web '$remote_addr [$time_local] "$request_method $uri" $status $body_bytes_sent';     # no query: tokens

map $http_upgrade $tb_connection {{ default upgrade; "" ""; }}
# Static files only: names with a hash never change, everything else is checked for a newer version.
map "$upstream_addr|$uri" $tb_cache {{
    default "";
    "~^\\|.*[-_.][0-9a-f]{{8,}}\\.(js|css|woff2|png|svg)$" "public, max-age=31536000, immutable";
    "~^\\|" "no-cache";
}}

upstream tb_web {{
    least_conn;
{group}
    keepalive 256;                  # open connections to the workers, a new one per request costs time
    keepalive_requests 100000;
}}

server {{
    listen {c.listen_port};{v6}
    server_name {c.server_name};
    server_tokens off;
    access_log {_LOG} tb_web;
    client_max_body_size 1536m;
    limit_req_status 429;

    add_header X-Frame-Options "SAMEORIGIN" always;
    add_header X-Content-Type-Options "nosniff" always;
    add_header Referrer-Policy "strict-origin-when-cross-origin" always;
    add_header Cache-Control $tb_cache always;      # no add_header below: it would drop all of these

    proxy_http_version 1.1;
    proxy_set_header Host $http_host;               # with the port, the origin check compares it
    proxy_set_header Upgrade $http_upgrade;
    proxy_set_header Connection $tb_connection;
    proxy_set_header X-Real-IP $remote_addr;
    proxy_set_header X-Forwarded-For $remote_addr;  # not what the client claims
    proxy_set_header X-Forwarded-Proto $scheme;
    proxy_set_header X-Forwarded-Host "";
    proxy_connect_timeout 5s;
    proxy_read_timeout 60s;

{files}

    location /api/ {{ {api} proxy_pass http://tb_web; }}
    location ~ ^/(validateSession|web/logoutS|auth/.*)$ {{ {auth} proxy_pass http://tb_web; }}
    location ~ ^/(sse/|ws(/|$)) {{
        {stream}
        proxy_buffering off;
        proxy_read_timeout 3600s;
        proxy_send_timeout 3600s;
        proxy_pass http://tb_web;
    }}

    error_page 429 @tb_limited;
    location @tb_limited {{
        default_type application/json;
        return 429 '{{"error":"TooManyRequests","message":"Rate limit exceeded"}}';
    }}
}}
# certbot managed SSL block appears below - DO NOT REMOVE THIS LINE
"""

    def _check_nginx_includes(self) -> Dict[str, bool]:
        """
        Liest nginx.conf readonly — prüft ob box-enabled include vorhanden.
        Schreibt NICHTS. Gibt zurück was fehlt.
        """
        conf_path = Path(DEFAULT_CONF_PATH)
        if not conf_path.exists():
            return {"conf_exists": False, "box_enabled": False}
        try:
            content = conf_path.read_text()
            return {
                "conf_exists": True,
                "box_enabled": "box-enabled" in content,
            }
        except PermissionError:
            logger.warning(f"Cannot read {conf_path} — permission denied")
            return {"conf_exists": True, "box_enabled": False}

    def patch_nginx_conf_include(self) -> bool:
        """
        NON-INVASIV: Fügt NUR die fehlende include-Zeile in den http-Block ein.
        Schreibt nie die gesamte nginx.conf neu.
        Bricht ab wenn http-Block nicht eindeutig erkennbar.
        """
        if IS_WINDOWS:
            logger.warning("patch_nginx_conf_include not supported on Windows")
            return False

        conf_path = Path(DEFAULT_CONF_PATH)
        if not conf_path.exists():
            logger.error(f"nginx.conf not found at {conf_path}")
            return False

        try:
            content = conf_path.read_text()
        except PermissionError:
            logger.error(f"Cannot read {conf_path} — run with sudo")
            return False

        if "box-enabled" in content:
            logger.info("include box-enabled already present — nothing to do")
            return True

        # Suche das letzte '}' im http-Block — hänge include davor
        # Strategie: letztes '}' das auf eigener Zeile steht
        lines = content.splitlines()
        insert_at = None
        for i in range(len(lines) - 1, -1, -1):
            if lines[i].strip() == "}":
                insert_at = i
                break

        if insert_at is None:
            logger.error("Could not locate closing brace of http block — aborting patch")
            return False

        include_lines = [
            "",
            "    # ToolBoxV2 box configs — managed by cli_worker_manager",
            "    include /etc/nginx/box-enabled/*;",
        ]
        for j, line in enumerate(include_lines):
            lines.insert(insert_at + j, line)

        new_content = "\n".join(lines) + "\n"

        # Backup vor dem Schreiben
        backup_path = conf_path.with_suffix(".conf.bak")
        try:
            backup_path.write_text(content)
            logger.info(f"nginx.conf backup → {backup_path}")
        except Exception as e:
            logger.warning(f"Could not write backup: {e}")

        try:
            conf_path.write_text(new_content)
            logger.info(f"Patched {conf_path} — include box-enabled added")
            return True
        except PermissionError:
            logger.error("Cannot write nginx.conf — run with sudo")
            return False
        except Exception as e:
            logger.error(f"Patch failed: {e}")
            return False

    def ensure_nginx_ready(self) -> bool:
        """
        Einmalig beim Start: prüft Include, warnt oder patcht.
        Aufgerufen von start_all() und nginx-init CLI.
        Gibt False zurück wenn nginx nicht bereit ist.
        """
        checks = self._check_nginx_includes()

        if not checks["conf_exists"]:
            logger.error(
                f"nginx.conf not found at {DEFAULT_CONF_PATH}. "
                "Install nginx first: sudo apt install nginx"
            )
            return False

        if not checks["box_enabled"]:
            logger.warning(
                "nginx.conf missing: include /etc/nginx/box-enabled/*\n"
                "  Auto-patching... (backup saved as nginx.conf.bak)\n"
                "  To do this manually run: tb workers nginx-init"
            )
            if not self.patch_nginx_conf_include():
                logger.error(
                    "Auto-patch failed. Add manually to http block in nginx.conf:\n"
                    "    include /etc/nginx/box-enabled/*;"
                )
                return False

        return True

    # =========================================================================
    # Write methods
    # =========================================================================


    def write_site_config(self, workers: int, base_port: int, *, remote_nodes=None,
                          site_name: str = "toolbox", force: bool = False, own_app: bool = False) -> bool:
        available_dir = Path(DEFAULT_BOX_AVAILABLE)
        enabled_dir = Path(DEFAULT_BOX_ENABLED)
        config_path = available_dir / site_name
        symlink_path = enabled_dir / site_name

        if config_path.exists() and not force:
            if "toolbox_ws" in config_path.read_text(encoding="utf-8", errors="replace"):
                logger.error(f"{config_path} is from before tb_web and sends /ws to ports nobody listens on: "
                             "WebSockets do not work. Write it anew: tb workers nginx-config --force (then run "
                             "certbot again, if it had changed the file)")
            elif own_app == ("location = /" in config_path.read_text(encoding="utf-8", errors="replace")):
                logger.error(f"{config_path} was written for {'the main site' if own_app else 'another app'}. "
                             "Write it anew: tb workers nginx-config --force (then run certbot again)")
            else:
                logger.info(f"Site config exists at {config_path} — skipping (use force=True)")
            self._ensure_symlink(config_path, symlink_path)
            return True

        content = self.generate_site_config(workers, base_port, remote_nodes=remote_nodes, own_app=own_app)
        try:
            available_dir.mkdir(parents=True, exist_ok=True)
            config_path.write_text(content)
            self._ensure_symlink(config_path, symlink_path)
            logger.info(f"Site config written → {config_path}")
            return True
        except PermissionError:
            logger.error("Permission denied — run with sudo")
            return False
        except Exception as e:
            logger.error(f"Failed to write site config: {e}")
            return False

    def _ensure_symlink(self, src: Path, dst: Path) -> None:
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.is_symlink() or dst.exists():
            return
        try:
            os.symlink(src, dst)
        except (OSError, NotImplementedError):
            # Windows ohne DevMode/Admin: symlink unzulaessig -> Copy-Fallback
            shutil.copyfile(src, dst)
            logger.warning(f"Symlink denied - copied {src} to {dst}")
            return
        logger.info(f"Symlink created: {dst}")
    def test_config(self) -> bool:
        if not self._nginx_path:
            return False
        try:
            result = subprocess.run([self._nginx_path, "-t"], capture_output=True, text=True)
            if result.returncode != 0:
                logger.error(f"Nginx config test failed: {result.stderr}")
            return result.returncode == 0
        except Exception as e:
            logger.error(f"Config test error: {e}")
            return False

    def reload(self) -> bool:
        if not self._nginx_path:
            return False
        try:
            subprocess.run([self._nginx_path, "-s", "reload"], check=True, capture_output=True)
            logger.info("Nginx reloaded")
            return True
        except subprocess.CalledProcessError as e:
            logger.error(f"Nginx reload failed: {e.stderr}")
            return False

    def start(self) -> bool:
        if not self._nginx_path:
            return False
        try:
            subprocess.run([self._nginx_path], check=True, capture_output=True)
            return True
        except subprocess.CalledProcessError:
            return False

    def stop(self) -> bool:
        if not self._nginx_path:
            return False
        try:
            subprocess.run([self._nginx_path, "-s", "stop"], check=True, capture_output=True)
            return True
        except subprocess.CalledProcessError:
            return False

    @property
    def ssl_available(self) -> bool:
        return bool(self.config.ssl_certificate and os.path.exists(self.config.ssl_certificate))

    @property
    def platform_warning(self) -> str | None:
        if IS_WINDOWS:
            return "Nginx on Windows uses select() - expect ~10x slower than Linux"
        return None

# ============================================================================
# Metrics Collector
# ============================================================================
