"""Load, validate and save tb-manifest.yaml (specs.md §4, §5, §11).

get_manifest(): local file (default created if missing) -> ${VAR} resolved ->
remote master if remote.url is set (cache on success, cache on failure,
RemoteUnavailable without cache). One process cache per manifest path,
refreshed when the file changes or with reload=True.
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml
from pydantic import BaseModel, ValidationError

from . import paths, remote
from ._fileio import atomic_write_text, file_lock
from .errors import ManifestError, ManifestValidationError, RemoteUnavailable
from .schema import OLD_KEYS, OLD_KEYS_FIX, ExternalKeyMode, TBManifest

HEADER = """\
# ═══════════════════════════════════════════════════════════════════════════════
# tb-manifest.yaml - ToolBoxV2 Unified Configuration Manifest
# ═══════════════════════════════════════════════════════════════════════════════
# Single source of truth for this ToolBox installation (TB_HOME).
# Validate: tb manifest validate   Apply: tb manifest apply
#
# external_key_mode: open   -> unknown keys are kept, validate() warns
#                    strict -> unknown keys are a load error
# database: tb_data store settings (old database.mode: tb data migrate --manifest)
# ═══════════════════════════════════════════════════════════════════════════════

"""

# path -> (file signature, effective manifest)
_CACHE: Dict[Path, Tuple[Tuple[int, int], TBManifest]] = {}


# =============================================================================
# ${VAR} / ${VAR:default}
# =============================================================================

ENV_VAR_PATTERN = re.compile(r"\$\{([^}:]+)(?::([^}]*))?\}")


def resolve_env_vars(value: Any) -> Any:
    """${VAR} -> env or kept literal; ${VAR:default} -> env or default."""
    if isinstance(value, str):
        def replacer(match):
            env_value = os.environ.get(match.group(1))
            if env_value is not None:
                return env_value
            if match.group(2) is not None:
                return match.group(2)
            return match.group(0)
        return ENV_VAR_PATTERN.sub(replacer, value)
    if isinstance(value, dict):
        return {k: resolve_env_vars(v) for k, v in value.items()}
    if isinstance(value, list):
        return [resolve_env_vars(v) for v in value]
    return value


# =============================================================================
# raw file access
# =============================================================================

def read_raw(path: Path) -> dict:
    """YAML -> dict. Broken YAML is a ManifestError, never 'no manifest' (E8)."""
    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        raise ManifestError(f"Manifest is not valid YAML: {path}\n{e}") from e
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ManifestValidationError(f"Manifest top level must be a mapping: {path}")
    return data


def write_raw(path: Path, data: dict) -> None:
    """Atomic write of a plain dict with the standard header. Caller holds the lock."""
    text = HEADER + yaml.safe_dump(data, default_flow_style=False,
                                   allow_unicode=True, sort_keys=False)
    atomic_write_text(path, text)


def _signature(path: Path) -> Tuple[int, int]:
    st = path.stat()
    return st.st_mtime_ns, st.st_size


def default_manifest_data() -> dict:
    """Content of a newly created manifest. No profile -> first-run still runs."""
    return {
        "manifest_version": "1.0.0",
        "external_key_mode": ExternalKeyMode.STRICT.value,
        "app": {"name": "ToolBoxV2", "environment": "development"},
        "mods": {
            "installed": {"CloudM": "^0.1.0", "DB": "^0.0.3"},
            "init_modules": ["CloudM", "DB"],
            "open_modules": ["CloudM.AuthHelper", "CloudM.Auth"],
        },
        "services": {"enabled": ["workers", "db"]},
    }


def ensure_manifest_file() -> Path:
    """Create the default manifest if (and only if) no file exists (P7)."""
    path = paths.manifest_file()
    if path.exists():
        return path
    with file_lock(path):
        if not path.exists():
            write_raw(path, default_manifest_data())
    return path


# =============================================================================
# validation helpers
# =============================================================================

def unknown_keys(model: BaseModel, prefix: str = "") -> List[str]:
    """Dotted paths of all keys the schema does not know (model_extra, recursive)."""
    found: List[str] = []
    for key in (model.model_extra or {}):
        found.append(f"{prefix}{key}")
    for name in type(model).model_fields:
        value = getattr(model, name, None)
        found.extend(_unknown_in(value, f"{prefix}{name}"))
    return found


def _unknown_in(value: Any, path: str) -> List[str]:
    if isinstance(value, BaseModel):
        return unknown_keys(value, path + ".")
    if isinstance(value, list):
        out = []
        for i, item in enumerate(value):
            out.extend(_unknown_in(item, f"{path}[{i}]"))
        return out
    if isinstance(value, dict):
        out = []
        for k, item in value.items():
            out.extend(_unknown_in(item, f"{path}.{k}"))
        return out
    return []


def _model(data: dict, source: str) -> TBManifest:
    try:
        return TBManifest.model_validate(data)
    except ValidationError as e:
        raise ManifestValidationError(f"Invalid manifest ({source}):\n{e}") from e


def old_keys(raw: dict) -> List[str]:
    """OLD_KEYS present in a raw manifest (tb_manifest specs §12 N4)."""
    return [k for k in OLD_KEYS
            if isinstance(raw.get(k.split(".")[0]), dict) and k.split(".")[1] in raw[k.split(".")[0]]]


def build_manifest(raw: dict, source: str) -> TBManifest:
    """raw dict -> validated, strict-checked, ${VAR}-resolved TBManifest."""
    unresolved = _model(raw, source)
    old = old_keys(raw)
    if unresolved.external_key_mode == ExternalKeyMode.STRICT:
        if old:
            raise ManifestValidationError(
                f"Old keys in manifest ({source}) have no effect any more: {', '.join(old)}. "
                f"Remove them with: {OLD_KEYS_FIX} (keeps tb-manifest.yaml.bak)")
        unknown = unknown_keys(unresolved)
        if unknown:
            raise ManifestValidationError(
                f"Unknown keys in manifest ({source}) with external_key_mode=strict: "
                + ", ".join(unknown))
    resolved = _model(resolve_env_vars(unresolved.model_dump(mode="json")), source)
    resolved._old_keys = old
    return resolved


# =============================================================================
# public API
# =============================================================================

def get_manifest(reload: bool = False) -> TBManifest:
    """Effective manifest: remote > cache > local (specs.md §5)."""
    path = ensure_manifest_file()
    signature = _signature(path)
    cached = _CACHE.get(path)
    if not reload and cached and cached[0] == signature:
        return cached[1]

    raw = read_raw(path)
    local = build_manifest(raw, str(path))
    manifest = _with_remote(local, raw) if local.remote.url else local
    _CACHE[path] = (signature, manifest)
    return manifest


def _with_remote(local: TBManifest, local_raw: dict) -> TBManifest:
    cfg = local.remote
    local_remote_block = local_raw.get("remote") or {}
    cache = paths.cache_file()
    try:
        text = remote.fetch(cfg.url, cfg.access_code, cfg.timeout_s)
        try:
            remote_raw = yaml.safe_load(text) or {}
        except yaml.YAMLError as e:
            raise ManifestValidationError(f"Remote manifest is not YAML/JSON: {cfg.url}\n{e}") from e
        if not isinstance(remote_raw, dict):
            raise ManifestValidationError(f"Remote manifest top level must be a mapping: {cfg.url}")
        manifest = build_manifest({**remote_raw, "remote": local_remote_block}, cfg.url)
        with file_lock(cache):
            write_raw(cache, remote_raw)
        return manifest
    except RemoteUnavailable:
        if not cache.exists():
            raise
        cached_raw = read_raw(cache)
        return build_manifest({**cached_raw, "remote": local_remote_block}, str(cache))


def _template_data(template_path: Path) -> Tuple[dict, dict]:
    """(templates, resolved) of a manifest file plus schema defaults.

    templates keeps every ${VAR} string as written (file or schema default);
    resolved is the same data after ${VAR} resolution, coerced by the schema
    exactly like build_manifest() does, so it compares 1:1 with a model dump.
    A missing file means schema defaults only. An unreadable file (e.g. the
    broken one an explicit overwrite replaces) is reported on stderr and
    also falls back to schema defaults.
    """
    try:
        raw = read_raw(template_path) if template_path.exists() else {}
        templates = _model(raw, str(template_path)).model_dump(mode="json", exclude_none=True)
    except ManifestError as e:
        print(f"[tb_manifest] save: template {template_path} unreadable, "
              f"keeping ${{VAR}} only from schema defaults: {e}", file=sys.stderr)
        templates = _model({}, "schema defaults").model_dump(mode="json", exclude_none=True)
    resolved = _model(resolve_env_vars(templates), str(template_path)).model_dump(
        mode="json", exclude_none=True)
    return templates, resolved


def _restore_env_syntax(value: Any, template: Any, resolved: Any) -> Any:
    """Write ${VAR} back where the value is still what the template resolves to (P9)."""
    if isinstance(value, dict) and isinstance(template, dict) and isinstance(resolved, dict):
        return {k: (_restore_env_syntax(v, template[k], resolved[k])
                    if k in template and k in resolved else v)
                for k, v in value.items()}
    if (isinstance(value, list) and isinstance(template, list) and isinstance(resolved, list)
            and len(value) == len(template) == len(resolved)):
        return [_restore_env_syntax(v, t, r) for v, t, r in zip(value, template, resolved)]
    if isinstance(template, str) and ENV_VAR_PATTERN.search(template) \
            and (value == resolved or value == template):
        return template
    return value


def save_manifest(manifest: TBManifest, path: Optional[Path] = None,
                  template_from: Optional[Path] = None) -> Path:
    """Atomic write under lock; keeps ${VAR} syntax (P9). Unknown keys are kept.

    path:          target file, default manifest_file().
    template_from: file whose ${VAR} templates are restored, default = path.
    A value equal to its resolved template is written as the template, so
    secrets from the .env never land in the file. A value the caller set
    itself is written as it is.
    """
    path = Path(path) if path is not None else paths.manifest_file()
    template_path = Path(template_from) if template_from is not None else path
    data = manifest.model_dump(mode="json", exclude_none=True)
    for key in OLD_KEYS:                       # N2/N3: read until Phase 8, never written
        (data.get(key.split(".")[0]) or {}).pop(key.split(".")[1], None)
    with file_lock(path):
        templates, resolved = _template_data(template_path)
        write_raw(path, _restore_env_syntax(data, templates, resolved))
    _CACHE.pop(path, None)
    return path


def set_values(updates: Dict[str, Any], path: Optional[Path] = None) -> Dict[str, Any]:
    """Set dotted keys ("app.profile": "local") in the manifest file; returns the old values.

    The one way for callers to change single keys: raw file under lock, so ${VAR}
    and unknown keys stay as written; the result is validated first (strict rules
    and old keys included) and an invalid result raises and writes nothing.
    """
    path = Path(path) if path is not None else paths.manifest_file()
    if not path.exists():
        raise ManifestError(f"No manifest at {path}. Create it with: tb manifest init")
    with file_lock(path):
        data = read_raw(path)
        old: Dict[str, Any] = {}
        for dotted, value in updates.items():
            node = data
            *parents, leaf = dotted.split(".")
            for k in parents:
                if not isinstance(node.get(k), dict):
                    node[k] = {}
                node = node[k]
            old[dotted] = node.get(leaf)
            node[leaf] = value
        build_manifest(data, str(path))          # raises on an invalid result
        write_raw(path, data)
    _CACHE.pop(path, None)
    return old


def validate(manifest: Optional[TBManifest] = None) -> Tuple[bool, List[str]]:
    """(ok, messages). Messages start with ERROR: or WARN:; ok = no ERROR (§4, P4)."""
    m = manifest if manifest is not None else get_manifest()
    msgs: List[str] = []
    err = lambda text: msgs.append("ERROR: " + text)

    level = "ERROR" if m.external_key_mode == ExternalKeyMode.STRICT else "WARN"
    for key in unknown_keys(m):
        msgs.append(f"{level}: unknown key '{key}'")
    for key in m._old_keys:
        msgs.append(f"{level}: old key '{key}' has no effect any more; remove with: {OLD_KEYS_FIX}")

    for mod, deps in m.mods.dependencies.items():
        if mod not in m.mods.installed:
            err(f"Dependency defined for non-installed mod: {mod}")
        for dep in deps:
            dep_name = re.split(r"[<>=!]", dep)[0]
            if dep_name not in m.mods.installed:
                err(f"Mod '{mod}' depends on '{dep_name}' which is not installed")
    for mod in m.mods.init_modules:
        if mod.split(".")[0] not in m.mods.installed:
            err(f"init_module '{mod}' is not installed")
    for mod in m.mods.open_modules:
        if mod.split(".")[0] not in m.mods.installed:
            err(f"open_module '{mod}' is not installed")

    if m.database.mode.value in ("LR", "RR"):
        if "${" in m.database.redis.url:
            err(f"Database mode {m.database.mode.value} requires DB_CONNECTION_URI env var or redis.url")

    if m.nginx.ssl_enabled:
        if not m.nginx.ssl_certificate:
            err("nginx.ssl_enabled is true but ssl_certificate is not set")
        if not m.nginx.ssl_certificate_key:
            err("nginx.ssl_enabled is true but ssl_certificate_key is not set")

    ports: List[int] = []
    for w in m.workers.http:
        if w.port in ports:
            err(f"Duplicate port {w.port} in HTTP workers")
        ports.append(w.port)
    for w in m.workers.websocket:
        if w.port in ports:
            err(f"Duplicate port {w.port} (conflicts with HTTP worker)")
        ports.append(w.port)

    return not any(x.startswith("ERROR:") for x in msgs), msgs
