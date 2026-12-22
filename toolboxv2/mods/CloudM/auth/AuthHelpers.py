"""
ToolBox V2 - Legacy Auth Manager

@deprecated Use CloudM.Auth and CloudM.UserAccountManager instead.
This module is kept for backward compatibility and will be removed in v2.1.0.

For new code, use:
- CloudM.Auth for authentication (OAuth, Passkeys, Magic Links)
- CloudM.UserAccountManager for user management
"""

import os
from dataclasses import asdict
from urllib.parse import quote

from toolboxv2 import App, Result, get_app, get_logger
from toolboxv2.utils.security.cryp import Code
from toolboxv2.utils.system.types import ToolBoxInterfaces

from toolboxv2.mods.CloudM.email_services import send_magic_link_email
from toolboxv2.mods.CloudM.types import User, UserCreator
from toolboxv2.mods.CloudM.auth import db_helpers as db

version = "0.0.3"  # incremented for deprecation notice
Name = 'CloudM.AuthHelper'
export = get_app(f"{Name}.Export").tb
default_export = export(mod_name=Name, test=False)
test_only = export(mod_name=Name, test_only=True)

# Deprecation warning
_deprecation_shown = False

def _show_deprecation_warning():
    global _deprecation_shown
    if not _deprecation_shown:
        get_logger().warning(
            f"[{Name}] DEPRECATED: Use CloudM.Auth and CloudM.UserAccountManager instead. "
            "This module will be removed in v2.1.0"
        )
        _deprecation_shown = True

# app Helper functions interaction with the db

def db_helper_test_exist(app: App, username: str):
    b = bool(db.scan(app, f"USER::{username}::"))
    get_logger().info(f"TEST IF USER EXIST : {username} {b}")
    return b


def db_delete_invitation(app: App, invitation: str):
    return db.remove(app, f"invitation::{invitation}")


def db_valid_invitation(app: App, invitation: str):
    inv_key = db.get(app, f"invitation::{invitation}")
    if not isinstance(inv_key, str):
        return False
    return Code.decrypt_symmetric(inv_key, invitation) == invitation


def db_crate_invitation(app: App):
    invitation = Code.generate_symmetric_key()
    inv_key = Code.encrypt_symmetric(invitation, invitation)
    db.put(app, f"invitation::{invitation}", inv_key)
    return invitation


def db_helper_save_user(app: App, user_data: dict) -> Result:
    db.put(app, f"USER::{user_data['name']}::{user_data['uid']}", user_data)
    return Result.ok()


def db_helper_get_user(app: App, username: str, uid: str = '*'):
    """Legacy user dict (first match for uid '*'), else None."""
    if uid != '*':
        return db._parse_db_result(db.get(app, f"USER::{username}::{uid}"))
    found = db.scan(app, f"USER::{username}::")
    return db._parse_db_result(found[0][1]) if found else None


def db_helper_delete_user(app: App, username: str, uid: str, matching=False):
    key = f"USER::{username}::{uid}"
    keys = [k for k, _ in db.scan(app, key.rstrip('*'))] if matching else [key]
    deleted = [k for k in keys if db.remove(app, k)]
    if not deleted:
        return Result.default_user_error(info=f"{key} not in database")
    return Result.ok(data=deleted)


@export(mod_name=Name, state=True, interface=ToolBoxInterfaces.api, api=True, test=False)
async def get_magic_link_email(app: App, username=None):
    if app is None:
        app = get_app(Name + '.get_magic_link_email')

    if not db_helper_test_exist(app, username):
        return Result.default_user_error(info=f"Username '{username}' not known", interface=ToolBoxInterfaces.remote)

    user_r: Result = get_user_by_name(app, username=username)
    user: User = user_r.get()

    if user.challenge == '':
        user = UserCreator(**asdict(user))
        db_helper_save_user(app, asdict(user))

    invitation = "01#" + Code.one_way_hash(user.user_pass_sync, "CM", "get_magic_link_email")
    res = send_magic_link_email(app, user.email, os.getenv("APP_BASE_URL", "http://localhost:8467")+f"/web/assets/m_log_in.html?key={quote(invitation)}&name={user.name}", user.name)
    return res


# Export functions

@export(mod_name=Name, state=True, test=False, interface=ToolBoxInterfaces.future)
def get_user_by_name(app: App, username: str, uid: str = '*') -> Result:
    """
    Get user by name - supports both Legacy and Clerk users.
    First tries Legacy database (USER::), then Clerk database (CLERK_USER::).

    @deprecated Use CloudM.Auth.user_store.get_user_by_name() instead.
    """
    _show_deprecation_warning()

    if app is None:
        app = get_app(Name + '.get_user_by_name')

    # Try CloudM.Auth first (modern path)
    try:
        from .user_store import get_user_by_name as auth_get_user
        from .user_store import get_user_by_username

        user_data = get_user_by_username(app, username)
        if user_data:
            # Convert to legacy User format
            legacy_user = User(
                name=user_data.username,
                email=user_data.email,
                uid=user_data.user_id,
                user_pass_sync='',
                challenge='',
                level=user_data.level
            )
            return Result.ok(data=legacy_user)
    except Exception as e:
        get_logger().debug(f"[{Name}] CloudM.Auth lookup failed: {e}, trying legacy...")

    # Legacy user (USER::<name>::<uid>)
    user_data = db_helper_get_user(app, username, uid)
    if user_data:
        return Result.ok(data=User(**user_data))

    # Clerk user (CLERK_USER::<id>): by username, else by id if uid looks like a Clerk id
    clerk = [v for _, v in db.scan(app, "CLERK_USER::")
             if isinstance(v, dict) and username in (v.get('username'), v.get('name'))]
    if not clerk and uid != '*' and uid.startswith('user_'):
        clerk = [v for v in [db.get(app, f"CLERK_USER::{uid}")] if isinstance(v, dict)]
    if clerk:
        return Result.ok(data=User(
            name=clerk[0].get('username', username),
            email=clerk[0].get('email', ''),
            uid=clerk[0].get('cloudm_user_id', '' if uid == '*' else uid),
            user_pass_sync='',
            challenge='',
            level=clerk[0].get('level', 1),
        ))

    return Result.default_user_error(
        info=f"User {username} (UID: {uid}) not found. to use calrk and legay users loock up."
    )
