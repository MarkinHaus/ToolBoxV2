"""Profile of this ToolBox and state of its account: read and set, without a screen.

The questions of the first start are in tb_core/localCLI/setup.py. Non-interactive (no TTY, CI, AI
assistants): apply_profile(profile) does the same without any prompt.
"""
import sys
from typing import Optional

from toolboxv2.tb_manifest.schema import ProfileType, PROFILE_DEFAULTS, PROFILE_ALIASES

PROFILES = {
    "local":     ("👤 Local",     "Ich nutze die Toolbox für mich auf diesem Rechner."),
    "server":    ("🖥️  Server",    "Ich betreibe ein System / Infrastruktur (headless)."),
    "developer": ("🛠️  Developer", "Ich entwickle Mods, Features oder den Core."),
}


def normalize_profile(profile: Optional[str]) -> str:
    """Map any accepted name (incl. legacy aliases) to a ProfileType value."""
    p = (profile or "local").strip().lower()
    p = PROFILE_ALIASES.get(p, p)
    return ProfileType(p).value  # raises ValueError on unknown names


def _read_device_owner(app=None):
    """Best-effort device owner lookup (WP1 K1 marker, no tokens)."""
    try:
        from toolboxv2.mods.CloudM.auth.device_account import read_device_owner
        if app is None:  # without an app the file would be looked for in the current folder
            from toolboxv2 import get_app
            app = get_app("first_run.device_owner")
        return read_device_owner(app)
    except Exception:
        return None


def _start_account_link(app=None, method=None, timeout=180.0):
    """Run remote login + device link (WP1 K1). Returns owner dict or None."""
    try:
        import asyncio
        if app is None:
            from toolboxv2 import get_app
            app = get_app("first_run.account_link")
        from toolboxv2.utils.clis.cli_oauth import cli_remote_login
        from toolboxv2.mods.CloudM.auth.device_account import link_account, read_device_owner
        payload = asyncio.new_event_loop().run_until_complete(
            cli_remote_login(method, timeout))
        if not payload:
            return None
        asyncio.new_event_loop().run_until_complete(link_account(app, payload))
        return read_device_owner(app)
    except Exception:
        return None


import threading as _threading
_LINK_LOCK = _threading.Lock()
_LINK = {"state": "idle", "error": None}


def start_account_link_bg(method=None) -> dict:
    """Start one background link run (WP1 K3). Never blocks the caller."""
    with _LINK_LOCK:
        if _LINK["state"] == "waiting":
            return dict(_LINK)
        _LINK.update(state="waiting", error=None)

    def _run():
        owner = _start_account_link(None, method=method)
        with _LINK_LOCK:
            if owner:
                _LINK.update(state="linked", error=None)
            else:
                _LINK.update(state="error", error="remote login failed or timed out")

    _threading.Thread(target=_run, daemon=True, name="account-link").start()
    return dict(_LINK)


def account_state(app=None) -> dict:
    """Account-link status for UIs. Identity only - never tokens."""
    owner = _read_device_owner(app)
    if owner:
        try:
            from toolboxv2.mods.CloudM.LiveSync.data_api_sync import _LAST
            last_sync = _LAST.get("finished_at")
            last_sync_error = _LAST.get("error")
        except Exception:
            last_sync = None
            last_sync_error = None
        return {"linked": True,
                "user_id": owner.get("user_id", ""),
                "username": owner.get("username", ""),
                "base_url": owner.get("base_url", ""),
                "migrated_from": owner.get("migrated_from"),
                "state": "linked", "error": None,
                "last_sync": last_sync,
                "last_sync_error": last_sync_error}
    with _LINK_LOCK:
        return {"linked": False,
                "state": _LINK["state"], "error": _LINK["error"]}


def onboarding_state(app=None) -> dict:
    """Single source for "first run?" (CLI, local web UI, wizard API):
    onboarding is done iff the manifest has app.profile.

    WP3 A6: Kontodatei ueber die App bzw. tb_manifest.data_root lesen,
    nie relativ (get_app-Fallback wie in _start_account_link)."""
    if app is None:
        try:
            from toolboxv2 import get_app
            app = get_app("first_run.onboarding")
        except Exception:
            app = None
    from toolboxv2.tb_manifest import ManifestError, get_manifest, manifest_file
    profile = None
    if manifest_file().exists():
        try:
            profile = get_manifest().app.profile
        except ManifestError as e:
            print(f"[profile] manifest unreadable ({manifest_file()}): {e}", file=sys.stderr)
        profile = profile.value if profile is not None else None
    owner = _read_device_owner(app)
    return {"installed": True, "first_run": profile is None, "profile": profile,
            "needs_account": profile in ("local", "developer") and owner is None,
            "account": owner.get("username", "") if owner else None}


def apply_profile(profile: str) -> dict:
    """Persist profile + its manifest defaults. No prompts. Idempotent."""
    from toolboxv2.tb_manifest import ManifestError, manifest_file, save_manifest, set_values
    from toolboxv2.tb_manifest.schema import TBManifest

    chosen = normalize_profile(profile)
    path = manifest_file()
    if not path.exists():
        save_manifest(TBManifest())

    errors = []
    try:  # typed, validated write through tb_manifest (never persists an invalid manifest)
        set_values({**PROFILE_DEFAULTS.get(chosen, {}), "app.profile": chosen})
    except ManifestError as e:
        errors.append(str(e))

    return {"ok": not errors, "profile": chosen, "errors": errors, "manifest": str(path)}


def run_first_run(interactive: Optional[bool] = None) -> dict:
    """First start. Without a terminal: profile local. Returns {"ok", "profile", "llm", "login", "errors", "manifest"}.

    interactive=None → auto (TTY on stdin and stdout).
    """
    if interactive is None:
        interactive = sys.stdin.isatty() and sys.stdout.isatty()
    if interactive:
        from toolboxv2.tb_core.localCLI.setup import ask
        return ask()
    return {**apply_profile("local"), "llm": None, "login": False}
