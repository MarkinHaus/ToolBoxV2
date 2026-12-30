"""
wizard_api.py - Minimal JSON API for the one onboarding UI (installer.html,
served at 127.0.0.1:8467 "/" on first run and at "/setup").

Endpoints: GET state · POST profile · POST save. First-run state comes from
first_run.onboarding_state() (manifest app.profile) — same source as the CLI.

Route order: register before local_ui's spa_fallback catch-all.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from .local_only import _ensure_local


def _ns():
    from toolboxv2 import get_app, tb_data
    return tb_data.open_store(get_app("wizard_api").id).namespace("wizard")


def _load_session() -> Dict[str, Any]:
    try:
        if data := _ns().get_json("session"):
            return data
    except Exception as e:
        print(f"[wizard_api] session load failed: {e}")
    return {"draft": {}, "env": {}, "profile": None}


def _save_session(sess: Dict[str, Any]) -> None:
    try:
        _ns().set_json("session", sess)
    except Exception as e:
        print(f"[wizard_api] session save failed: {e}")


def _manifest_data() -> Dict[str, Any]:
    """Manifest als editierbares dict (model_dump), default falls nicht vorhanden."""
    from toolboxv2 import tb_manifest as tm
    if tm.manifest_file().exists():
        return tm.get_manifest(reload=True).model_dump()
    return tm.TBManifest().model_dump()


def _current_profile(draft: Dict[str, Any], sess: Dict[str, Any]) -> Optional[str]:
    if sess.get("profile"):
        return sess["profile"]
    app = draft.get("app") or {}
    p = app.get("profile")
    if p is None:
        return None
    if isinstance(p, dict) and "value" in p:
        p = p["value"]
    if hasattr(p, "value"):  # Enum aus model_dump() -> "developer", nicht "ProfileType.DEVELOPER"
        p = p.value
    return str(p) if p else None


def _set_nested(data: Dict[str, Any], dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    node = data
    for k in keys[:-1]:
        if not isinstance(node.get(k), dict):
            node[k] = {}
        node = node[k]
    node[keys[-1]] = value


def _get_nested(data: Dict[str, Any], dotted: str, default: Any = None) -> Any:
    node: Any = data
    for k in dotted.split("."):
        if not isinstance(node, dict) or k not in node:
            return default
        node = node[k]
    return node


# =============================================================================
# Step-Definitionen (Felder abgeleitet aus config_wizard wizard_*-Funktionen)
# =============================================================================

def register_wizard_routes(app) -> None:
    from toolboxv2.tb_core.lang import LANGUAGES, language
    from toolboxv2.tb_web.request import ParsedRequest

    def _json(request: ParsedRequest) -> Dict[str, Any]:
        return request.json_data if isinstance(request.json_data, dict) else {}

    @app.get("/api/wizard/state", auth=False)
    def wizard_state(request: ParsedRequest):
        err = _ensure_local(request)
        if err is not None:
            return err
        from toolboxv2.utils.system.profile import onboarding_state
        inst = onboarding_state()  # same source as CLI: manifest app.profile
        from .hub import tray_settings
        return {"language": language(), "first_run": inst["first_run"], "installed": inst["installed"],
                "tray": tray_settings(),
                "profile": inst["profile"],
                "needs_account": inst.get("needs_account", False),
                "account": inst.get("account")}

    @app.post("/api/wizard/profile", auth=False)
    def wizard_set_profile(request: ParsedRequest):
        err = _ensure_local(request)
        if err is not None:
            return err
        from toolboxv2.utils.system.profile import PROFILE_DEFAULTS, normalize_profile
        data = _json(request)
        try:  # accepts legacy names (consumer/homelab/business) like the manifest
            if not data.get("profile"):
                raise ValueError("missing")
            profile = normalize_profile(data.get("profile"))
        except ValueError:
            return 400, {"error": f"unknown profile '{data.get('profile')}'"}
        if str(data.get("language", "de")) not in LANGUAGES:
            return 400, {"error": f"unknown language '{data['language']}'"}
        sess = _load_session()
        draft = _manifest_data()    # never an older draft: it would undo what was changed in the manifest since
        sess["profile"] = profile
        if "language" in data:
            _set_nested(draft, "app.language", data["language"])
        _set_nested(draft, "app.profile", profile)
        for k, v in PROFILE_DEFAULTS.get(profile, {}).items():
            _set_nested(draft, k, v)
        sess["draft"] = draft
        _save_session(sess)
        return {"ok": True, "profile": profile}

    # --- Save ------------------------------------------------------------------
    @app.post("/api/wizard/save", auth=False)
    def wizard_save(request: ParsedRequest):
        err = _ensure_local(request)
        if err is not None:
            return err
        from toolboxv2 import tb_manifest as tm
        from toolboxv2.utils.clis.config_wizard import save_env_file
        sess = _load_session()
        draft = sess.get("draft") or _manifest_data()
        try:
            manifest = tm.TBManifest(**draft)
        except Exception as e:
            return 400, {"error": f"invalid manifest draft: {e}"}
        manifest_path = tm.save_manifest(manifest)

        env_out = {}
        if sess.get("env"):
            from toolboxv2.utils.clis.config_wizard import load_existing_env
            from toolboxv2.tb_manifest import env_file as _env_file
            _ep = _env_file()
            env_out = load_existing_env(_ep)
            env_out.update(sess["env"])
            save_env_file(_ep, env_out)

        generated: List[str] = []
        skipped: Dict[str, str] = {}
        data = _json(request)
        if data.get("apply", True):
            converter = tm.ConfigConverter(manifest)
            generated = [str(p) for p in converter.apply_all()]
            skipped = dict(converter.skipped)

        # first-run state = manifest app.profile (onboarding_state), nothing else
        profile = _current_profile(draft, sess)
        _save_session({"draft": {}, "env": {}, "profile": None})    # from here on the manifest decides
        return {"ok": True, "manifest": str(manifest_path),
                "env_saved": bool(env_out), "generated": generated,
                "skipped": skipped,
                "profile": profile, "first_run": False}
    # --- Account link (WP1 K3) ------------------------------------------------
    @app.get("/api/account/status", auth=False)
    def account_status(request: ParsedRequest):
        err = _ensure_local(request)
        if err is not None:
            return err
        from toolboxv2.utils.system.profile import account_state
        return account_state()

    @app.post("/api/account/sync", auth=False)
    def account_sync(request: ParsedRequest):
        """Trigger one account sync run (WP1 Teil 10). Loopback only."""
        err = _ensure_local(request)
        if err is not None:
            return err
        from toolboxv2.mods.CloudM.auth.device_account import read_device_owner
        from toolboxv2 import get_app
        app = get_app()
        if not read_device_owner(app):
            return 409, {"error": "no-account"}
        from toolboxv2.mods.CloudM.LiveSync.data_api_sync import run_sync_in_background
        run_sync_in_background(app)
        return 202, {"started": True}

    @app.post("/api/account/start", auth=False)
    def account_start(request: ParsedRequest):
        err = _ensure_local(request)
        if err is not None:
            return err
        from toolboxv2.utils.system.profile import start_account_link_bg, account_state
        data = _json(request)
        method = data.get("method")
        if method is not None and method not in ("discord", "google", "passkey"):
            return 400, {"error": f"unknown method '{method}'"}
        start_account_link_bg(method)
        return 202, account_state()

