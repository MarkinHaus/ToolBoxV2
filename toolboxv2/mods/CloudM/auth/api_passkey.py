"""
API: WebAuthn Passkey registration and authentication.
"""

import time
import base64
import binascii
import json
import secrets

from toolboxv2 import App, Result, get_app, get_logger
from toolboxv2.utils.system.types import ApiResult

from .config import get_passkey_config
from .models import Passkey, UserData
from .state import _store_challenge, _validate_and_consume_challenge
from .user_store import _load_user, _save_user, _find_user_by_provider
from .jwt_tokens import _generate_tokens

Name = "CloudM.Auth"
version = "2.0.0"
export = get_app(f"{Name}.Export").tb


def _signed_in_user_id(request) -> str:
    """User id of the validated session behind this request, else ''."""
    session = getattr(request, "session", None)
    if session is None or not session.validated or session.anonymous:
        return ""
    return session.user_id or ""


def _config_for(request) -> dict:
    headers = getattr(getattr(request, "request", None), "headers", None)
    return get_passkey_config(getattr(headers, "host", None))


def _challenge_of(credential: dict) -> str:
    """The challenge the authenticator signed (clientDataJSON). It is only a lookup key:
    it must match a stored one-time challenge, and the signature is verified against that."""
    raw = (credential.get("response") or {}).get("clientDataJSON") or ""
    try:
        client_data = json.loads(base64.urlsafe_b64decode(raw + "=" * (-len(raw) % 4)))
        return str(client_data.get("challenge") or "").rstrip("=")
    except (ValueError, binascii.Error, AttributeError):
        return ""


@export(mod_name=Name, version=version, api=True, request_as_kwarg=True)
async def passkey_register_start(
    app: App = None, request=None, user_id: str = None, username: str = None, data: dict = None, **kwargs
) -> ApiResult:
    """Start WebAuthn registration - generate challenge and options.

    Signed in: the passkey is added to the own account. Not signed in: a new account is
    created by passkey_register_finish. The account never comes from the request body.
    """
    if app is None:
        app = get_app(f"{Name}.passkey_register_start")
    if data:
        user_id = user_id or data.get("user_id")
        username = username or data.get("username")
    own_id = _signed_in_user_id(request)
    if user_id and user_id != own_id:
        return Result.default_user_error("A passkey can only be added to the signed-in account", exec_code=403)
    user = await _load_user(app, own_id) if own_id else None
    if own_id and user is None:
        return Result.default_user_error("User not found", exec_code=404)
    username = user.username if user else (username or "").strip()[:64]
    if not username:
        return Result.default_user_error("Username required", exec_code=400)
    user_id = own_id or f"usr_{secrets.token_hex(12)}"

    try:
        from webauthn import generate_registration_options, options_to_json
        from webauthn.helpers.structs import (
            PublicKeyCredentialDescriptor,
            AuthenticatorSelectionCriteria,
            UserVerificationRequirement,
            ResidentKeyRequirement,
        )
    except ImportError:
        return Result.default_internal_error("py_webauthn not installed")

    config = _config_for(request)

    # Get existing credentials to exclude
    exclude_credentials = []
    if user:
        for pk in user.passkeys:
            exclude_credentials.append(PublicKeyCredentialDescriptor(
                id=base64.urlsafe_b64decode(pk["credential_id"] + "=="),
            ))

    options = generate_registration_options(
        rp_id=config["rp_id"],
        rp_name=config["rp_name"],
        user_id=user_id.encode(),
        user_name=username,
        user_display_name=username,
        exclude_credentials=exclude_credentials,
        authenticator_selection=AuthenticatorSelectionCriteria(
            user_verification=UserVerificationRequirement.PREFERRED,
            resident_key=ResidentKeyRequirement.PREFERRED,
        ),
    )

    # Store challenge in DB
    challenge_b64 = base64.urlsafe_b64encode(options.challenge).decode().rstrip("=")
    await _store_challenge(app, challenge_b64, {
        "user_id": user_id,
        "username": username,
        "type": "registration",
        "new_account": user is None,
        "rp_id": config["rp_id"],
        "origin": config["origin"],
        "challenge_bytes": base64.b64encode(options.challenge).decode(),
    })

    return Result.ok(json.loads(options_to_json(options)))


@export(mod_name=Name, version=version, api=True)
async def passkey_register_finish(
    app: App = None, challenge: str = None, credential: dict = None, data: dict = None, username: str = None, displayName: str = None, **kwargs
) -> ApiResult:
    """Complete WebAuthn registration - verify attestation and store credential."""
    if app is None:
        app = get_app(f"{Name}.passkey_register_finish")
    if data:
        challenge = challenge or data.get("challenge")
        credential = credential or data.get("credential")
    if not isinstance(credential, dict) or not (challenge := challenge or _challenge_of(credential)):
        return Result.default_user_error("Challenge and credential required", exec_code=400)

    challenge_data = await _validate_and_consume_challenge(app, challenge, "registration")
    if not challenge_data:
        return Result.default_user_error("Invalid or expired challenge", exec_code=400)

    user_id = challenge_data["user_id"]

    try:
        from webauthn import verify_registration_response
        verification = verify_registration_response(
            credential=credential,
            expected_challenge=base64.b64decode(challenge_data["challenge_bytes"]),
            expected_rp_id=challenge_data["rp_id"],
            expected_origin=challenge_data["origin"],
        )
    except ImportError:
        return Result.default_internal_error("py_webauthn not installed")
    except Exception as e:
        get_logger().error(f"[{Name}] WebAuthn registration verification failed: {e}")
        return Result.default_user_error(f"Registration verification failed: {e}", exec_code=400)

    if challenge_data["new_account"]:
        user = UserData(user_id=user_id, username=challenge_data["username"], email="", last_login=time.time())
    else:
        user = await _load_user(app, user_id)
    if not user:
        return Result.default_user_error("User not found", exec_code=404)

    cred_id_b64 = base64.urlsafe_b64encode(verification.credential_id).decode().rstrip("=")
    pub_key_b64 = base64.b64encode(verification.credential_public_key).decode()

    passkey = Passkey(
        credential_id=cred_id_b64,
        public_key=pub_key_b64,
        sign_count=verification.sign_count,
        name=credential.get("name", "Passkey"),
    )
    user.passkeys.append(passkey.to_dict())
    await _save_user(app, user)

    try:
        app.audit_logger.log_action(
            user_id=user_id, action="auth.passkey.register",
            resource="/auth/passkey/register/finish", status="SUCCESS",
            details={"credential_id": cred_id_b64}
        )
    except Exception: pass

    result = {"success": True, "credential_id": cred_id_b64, "user_id": user_id, "username": user.username}
    if challenge_data["new_account"]:  # signed up: the ceremony is the first login
        result.update(authenticated=True, level=user.level, provider="passkey", **_generate_tokens(user, "passkey"))
    return Result.ok(result)


@export(mod_name=Name, version=version, api=True, request_as_kwarg=True)
async def passkey_login_start(app: App = None, request=None, data: dict = None, username: str = None, **kwargs) -> ApiResult:
    """Start WebAuthn authentication - generate challenge."""
    if app is None:
        app = get_app(f"{Name}.passkey_login_start")

    try:
        from webauthn import generate_authentication_options, options_to_json
    except ImportError:
        return Result.default_internal_error("py_webauthn not installed")

    config = _config_for(request)
    options = generate_authentication_options(rp_id=config["rp_id"])

    challenge_b64 = base64.urlsafe_b64encode(options.challenge).decode().rstrip("=")
    await _store_challenge(app, challenge_b64, {
        "type": "authentication",
        "rp_id": config["rp_id"],
        "origin": config["origin"],
        "challenge_bytes": base64.b64encode(options.challenge).decode(),
    })

    return Result.ok(json.loads(options_to_json(options)))


@export(mod_name=Name, version=version, api=True)
async def passkey_login_finish(
    app: App = None, challenge: str = None, credential: dict = None, data: dict = None, username: str = None, **kwargs
) -> ApiResult:
    """Complete WebAuthn authentication - verify assertion."""
    if app is None:
        app = get_app(f"{Name}.passkey_login_finish")
    log = get_logger()
    if data:
        challenge = challenge or data.get("challenge")
        credential = credential or data.get("credential")
    if not isinstance(credential, dict) or not (challenge := challenge or _challenge_of(credential)):
        return Result.default_user_error("Challenge and credential required", exec_code=400)

    challenge_data = await _validate_and_consume_challenge(app, challenge, "authentication")
    if not challenge_data:
        try:
            app.audit_logger.log_action(
                user_id="unknown", action="auth.login.passkey",
                resource="/auth/passkey/login/finish", status="FAILURE",
                details={"reason": "invalid_challenge"}
            )
        except Exception: pass
        return Result.default_user_error("Invalid or expired challenge", exec_code=400)

    # Find user by credential ID
    cred_id = credential.get("id", "")
    user = await _find_user_by_provider(app, "passkey", cred_id)
    if not user:
        return Result.default_user_error("Passkey not registered", exec_code=401)

    # Find the matching stored passkey
    stored_pk = None
    for pk in user.passkeys:
        if pk.get("credential_id") == cred_id:
            stored_pk = pk
            break
    if not stored_pk:
        return Result.default_user_error("Passkey credential not found", exec_code=401)

    try:
        from webauthn import verify_authentication_response
        verification = verify_authentication_response(
            credential=credential,
            expected_challenge=base64.b64decode(challenge_data["challenge_bytes"]),
            expected_rp_id=challenge_data["rp_id"],
            expected_origin=challenge_data["origin"],
            credential_public_key=base64.b64decode(stored_pk["public_key"]),
            credential_current_sign_count=stored_pk.get("sign_count", 0),
        )
    except ImportError:
        return Result.default_internal_error("py_webauthn not installed")
    except Exception as e:
        log.error(f"[{Name}] WebAuthn auth verification failed: {e}")
        try:
            app.audit_logger.log_action(
                user_id="unknown", action="auth.login.passkey",
                resource="/auth/passkey/login/finish", status="FAILURE",
                details={"reason": "verification_failed"}
            )
        except Exception: pass
        return Result.default_user_error(f"Authentication verification failed: {e}", exec_code=401)

    # Update sign count
    stored_pk["sign_count"] = verification.new_sign_count
    user.last_login = time.time()
    await _save_user(app, user)

    jwt_tokens = _generate_tokens(user, "passkey")
    log.info(f"[{Name}] Passkey login: {user.user_id}")

    try:
        app.audit_logger.log_action(
            user_id=user.user_id, action="auth.login.passkey",
            resource="/auth/passkey/login/finish", status="SUCCESS",
            details={"credential_id": cred_id}
        )
    except Exception: pass

    return Result.ok({
        "authenticated": True,
        "user_id": user.user_id,
        "username": user.username,
        "email": user.email,
        "level": user.level,
        "provider": "passkey",
        **jwt_tokens,
    })
