"""
Environment and configuration for the auth system.
"""

import os
from urllib.parse import urlsplit

# =================== Constants ===================

JWT_ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRY = 15 * 60          # 15 minutes
REFRESH_TOKEN_EXPIRY = 7 * 24 * 3600   # 7 days
STATE_EXPIRY = 10 * 60                 # 10 minutes for OAuth state
CHALLENGE_EXPIRY = 5 * 60              # 5 minutes for WebAuthn challenges
MAGIC_LINK_EXPIRY = 10 * 60            # 10 minutes for magic links
DEVICE_INVITE_EXPIRY = 5 * 60          # 5 minutes for device invites


# =================== Environment Helpers ===================

def is_production() -> bool:
    return os.getenv("TB_ENV", "development").lower() == "production"


def get_jwt_secret() -> str:
    secret = os.getenv("TB_JWT_SECRET") or os.getenv("TB_COOKIE_SECRET")
    if secret:
        return secret
    # ponytail: no secret set -> auto-generate + persist instead of crashing
    # login on a fresh install. Production should still set TB_JWT_SECRET
    # explicitly; in production we refuse the autogen fallback.
    if is_production():
        raise ValueError("TB_JWT_SECRET or TB_COOKIE_SECRET not set")
    from toolboxv2.init_onboarding import ensure_secret
    return ensure_secret()


def get_base_url() -> str:
    if is_production():
        return os.getenv("APP_BASE_URL_PROD", "https://simplecore.app")
    return os.getenv("APP_BASE_URL", "http://localhost:8467")


def get_discord_config() -> dict:
    return {
        "client_id": os.getenv("DISCORD_CLIENT_ID", ""),
        "client_secret": os.getenv("DISCORD_CLIENT_SECRET", ""),
        "redirect_uri": os.getenv("DISCORD_REDIRECT_URI", f"{get_base_url()}/auth/discord/callback"),
        "scopes": ["identify", "email"],
        "authorize_url": "https://discord.com/api/oauth2/authorize",
        "token_url": "https://discord.com/api/oauth2/token",
        "user_url": "https://discord.com/api/users/@me",
    }


def get_google_config() -> dict:
    return {
        "client_id": os.getenv("GOOGLE_CLIENT_ID", ""),
        "client_secret": os.getenv("GOOGLE_CLIENT_SECRET", ""),
        "redirect_uri": os.getenv("GOOGLE_REDIRECT_URI", f"{get_base_url()}/auth/google/callback"),
        "scopes": ["openid", "email", "profile"],
        "authorize_url": "https://accounts.google.com/o/oauth2/v2/auth",
        "token_url": "https://oauth2.googleapis.com/token",
        "user_url": "https://www.googleapis.com/oauth2/v2/userinfo",
    }


def get_passkey_config(host: str = None) -> dict:
    """WebAuthn relying party. `host` is the Host header of the current request.

    The local UI takes the next free port when 8467 is busy, so outside production a
    `localhost` request defines its own origin. An IP address can never be an RP ID
    (WebAuthn spec), therefore 127.0.0.1 is not accepted here.
    """
    rp_id, origin = os.getenv("PASSKEY_RP_ID"), os.getenv("PASSKEY_ORIGIN") or get_base_url()
    name, _, port = (host or "").lower().partition(":")
    # env-template ships localhost:8467 as the default, so "configured for localhost" counts as unset
    if (name == "localhost" and not is_production() and rp_id in (None, "", "localhost")
            and (not os.getenv("PASSKEY_ORIGIN") or urlsplit(origin).hostname == "localhost")):
        rp_id, origin = "localhost", "http://localhost" + (f":{port}" if port else "")
    return {
        "rp_id": rp_id or urlsplit(origin).hostname,
        "rp_name": os.getenv("PASSKEY_RP_NAME", "ToolBoxV2"),
        "origin": origin,
    }

# =================== Local Admin (zero-friction local root) ===================

LOCAL_ADMIN_EMAIL = "local-admin@toolbox.local"
LOCAL_ADMIN_USERNAME = "root"
