"""Manifest block `observability` (specs.md §8) -> LogSettings; salt (§5, P8); secrets (P7)."""
from __future__ import annotations

import logging
import os
import secrets
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from toolboxv2 import tb_manifest as tm

from .record import CATEGORIES

LEGACY_LEVEL_ENV = "TOOLBOX_LOGGING_LEVEL"
SALT_ENV = "TB_LOG_SALT"
_warned_legacy = False


def say(msg: str) -> None:
    """One loud line on stderr (P9). stderr is the last channel left."""
    line = f"[tb_logger] {msg}\n"
    try:
        sys.stderr.write(line)
        sys.stderr.flush()
    except (OSError, ValueError, AttributeError):          # stderr closed/replaced
        try:
            os.write(2, line.encode("utf-8", "replace"))
        except OSError:
            # fd 2 is gone too: there is no channel left to report on.
            return


@dataclass
class LogSettings:
    logs_dir: Path
    file_level: int = logging.INFO
    terminal_level: int = logging.WARNING
    instance: str = "tbv2_main"
    debug: bool = False
    salt: str = ""
    send: Dict[str, bool] = field(default_factory=lambda: {"system": False, "audit": False,
                                                           "error": True})
    endpoint: str = ""
    org: str = "default"
    user: str = ""
    token: str = ""
    streams: Dict[str, str] = field(default_factory=lambda: {
        "system": "system_logs", "audit": "audit_logs", "error": "error_logs"})
    verify_ssl: bool = True
    ca_file: str = ""
    allow_http_hosts: List[str] = field(default_factory=list)
    flush_interval: float = 0.2
    batch_max_bytes: int = 1024 * 1024
    max_age_days: int = 30
    max_size_mb: int = 500
    keep_audit: bool = True
    secret_values: Tuple[str, ...] = ()

    @property
    def shutdown_timeout(self) -> float:
        return 30.0 if self.debug else 3.0

    def sending(self, cat: str) -> bool:
        """Category is actually sent: switched on and an endpoint is set."""
        return bool(self.endpoint) and bool(self.send.get(cat))


def _level(value, default: int) -> int:
    name = getattr(value, "value", value)
    lvl = logging.getLevelName(str(name).upper()) if name else default
    return lvl if isinstance(lvl, int) else default


def _unresolved(value: str) -> bool:
    return "${" in value


def read_env_file(path: Path) -> Dict[str, str]:
    """Minimal .env reader (KEY=value, optional quotes, # comments). stdlib only."""
    out: Dict[str, str] = {}
    try:
        text = Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        return out
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        key, _, value = line.partition("=")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        elif " #" in value:
            value = value.split(" #", 1)[0].rstrip()
        out[key.strip()] = value
    return out


def _owner_only(env_path: Path) -> None:
    """D11: the .env holds the salt and other secrets; older installers made it 0644."""
    if os.name != "posix":
        return
    try:
        mode = env_path.stat().st_mode & 0o777
        if mode & 0o077:
            env_path.chmod(0o600)
            say(f"{env_path} was readable by others ({mode:o}); set to 600")
    except FileNotFoundError:
        return
    except OSError as e:
        say(f"{env_path} is readable by others and cannot be changed ({e}); "
            f"run: chmod 600 {env_path}")


def ensure_salt(configured: str) -> str:
    """Resolved salt, or one from .env, or a new one written to .env + os.environ (P8)."""
    _owner_only(tm.env_file())                      # D11
    if configured and not _unresolved(configured):
        return configured
    salt = os.environ.get(SALT_ENV, "")             # e.g. this process's own (F32)
    if salt:
        return salt
    env_path = tm.env_file()
    try:
        salt = read_env_file(env_path).get(SALT_ENV, "")
        if not salt:
            from toolboxv2.tb_manifest.converter import append_env_vars
            salt = secrets.token_hex(32)
            env_path.parent.mkdir(parents=True, exist_ok=True)
            append_env_vars(env_path, {SALT_ENV: salt},
                            "# tb_logger: salt for pseudonyms (never share)")
    except OSError as e:                            # TB_HOME not writable (F32, E10)
        salt = salt or secrets.token_hex(32)
        say(f"cannot store {SALT_ENV} in {env_path} ({type(e).__name__}: {e}); "
            f"using one for this process only, pseudonyms change at every start")
    os.environ[SALT_ENV] = salt
    return salt


def _warn_legacy_env() -> None:
    global _warned_legacy
    if os.environ.get(LEGACY_LEVEL_ENV) and not _warned_legacy:
        _warned_legacy = True
        say(f"{LEGACY_LEVEL_ENV} is set but has no effect any more; use app.log_level / "
            f"observability.terminal_level in tb-manifest.yaml or --debug")


def load(manifest=None, *, debug: bool = False) -> LogSettings:
    """LogSettings from the (effective) manifest (P1)."""
    m = manifest if manifest is not None else tm.get_manifest()
    _warn_legacy_env()
    o = m.observability
    ing = o.ingest
    salt = ensure_salt(o.salt or "")
    file_level = logging.DEBUG if debug else _level(m.app.log_level, logging.INFO)
    term_level = logging.DEBUG if debug else _level(o.terminal_level, logging.WARNING)
    token = "" if _unresolved(ing.token) else ing.token
    user = "" if _unresolved(ing.user) else ing.user
    endpoint = "" if _unresolved(ing.endpoint) else ing.endpoint.strip().rstrip("/")
    env_values = [v for v in read_env_file(tm.env_file()).values() if len(v) >= 8]
    secret_values = tuple(v for v in (*env_values, token, user, salt) if v and len(v) >= 8)
    streams = {c: (ing.streams or {}).get(c) or f"{c}_logs" for c in CATEGORIES}
    return LogSettings(
        logs_dir=tm.resolve(m.paths.logs_dir),
        file_level=file_level,
        terminal_level=term_level,
        instance=m.app.instance_id,
        debug=debug,
        salt=salt,
        send={c: bool(getattr(o.send, c)) for c in CATEGORIES},
        endpoint=endpoint,
        org=ing.org or "default",
        user=user,
        token=token,
        streams=streams,
        verify_ssl=bool(ing.verify_ssl),
        ca_file="" if _unresolved(ing.ca_file or "") else (ing.ca_file or ""),
        allow_http_hosts=[h.lower() for h in (ing.allow_http_hosts or [])],
        flush_interval=max(ing.flush_interval_ms, 10) / 1000.0,
        batch_max_bytes=max(ing.batch_max_kb, 1) * 1024,
        max_age_days=o.cleanup.max_age_days,
        max_size_mb=o.cleanup.max_size_mb,
        keep_audit=o.cleanup.keep_audit,
        secret_values=secret_values,
    )


def default_settings(logs_dir: Optional[Path] = None) -> LogSettings:
    return LogSettings(logs_dir=logs_dir or tm.resolve("./logs"))
