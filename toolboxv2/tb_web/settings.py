"""Reads the manifest (specs.md §12). No config.yaml, no env of its own."""
import secrets
from types import SimpleNamespace as NS

from toolboxv2.tb_logger import get_logger

from . import _wire


_told = set()


def load() -> NS:
    from toolboxv2 import tb_manifest as tm
    from toolboxv2.tb_manifest.loader import read_raw
    m, raw = tm.get_manifest(), read_raw(tm.manifest_file())        # raw: what the person wrote, no defaults
    for name in ("workers.websocket", "nginx.max_ws_workers", "services.zmq"):
        block, key = name.split(".")
        if key in (raw.get(block) or {}):
            if name not in _told:
                _told.add(name)
                get_logger().warning(f"manifest key {name} is ignored: tb_web serves WS in the web worker")
    http, s = m.workers.http[0], m.auth.session
    return NS(
        environment=m.app.environment.value, app=m.workers.app,
        behind_proxy=m.nginx.enabled,
        session=NS(cookie_secret=s.cookie_secret or _secret(), cookie_name=s.cookie_name,
                   cookie_max_age=s.cookie_max_age, cookie_secure=s.cookie_secure,
                   cookie_httponly=s.cookie_httponly, cookie_samesite=s.cookie_samesite),
        toolbox=NS(instance_id="tb_web", api_prefix="/api", auth_module="CloudM.Auth",
                   verify_session_func="validate_session", open_modules=m.mods.open_modules,
                   admin_modules=m.mods.admin_modules, level_requirements=m.mods.level_requirements),
        http_worker=http, manager=m.services.manager, nginx=m.nginx, background=m.workers.background)


def _secret() -> str:
    """No secret configured: make one once; every worker of this TB_HOME uses the same."""
    ns = _wire.space("web.secret")
    return ns.update_json("cookie", lambda old: old or secrets.token_urlsafe(48))
