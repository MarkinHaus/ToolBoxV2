"""Prefix -> namespace (specs.md §17 P1). The one place for this table.

Used by `tb data migrate`, the Mod DB adapter (E45) and every caller that moved to tb_data:
a key lands in the same namespace whichever way it was written. First match wins, case
matters; any other key goes to `legacy.db`.
"""
from __future__ import annotations

LEGACY_NS = "legacy.db"
PREFIX_NS = (
    (("AUTH_", "USER::", "CLERK_USER::", "invitation::"), "cloudm.auth"),
    (("User::Instance::", "CLI::Session::", "user_instances::"), "cloudm.userinstances"),
    (("Session::", "email_waiting_list"), "cloudm.dashboard"),
    (("CONTAINER",), "containermanager"),
    (("LIVE_UI::",), "tray_api"),
    (("verification_",), "codeverification"),
)
NAMESPACES = tuple(ns for _, ns in PREFIX_NS) + (LEGACY_NS,)


def target_ns(key: str) -> str:
    for prefixes, ns in PREFIX_NS:
        if key.startswith(prefixes):
            return ns
    return LEGACY_NS
