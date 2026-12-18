"""Anonymization before anything is written (specs.md §5, E7, E18, P4-P6).

Pure, stdlib only. ``Anonymizer(salt, secret_values).apply(obj)`` returns an
anonymized copy of a str / dict / list tree; the input is never changed.

Order (P4): secrets (key, pattern, literal value) -> home paths -> e-mail -> IP.
"""
from __future__ import annotations

import hashlib
import hmac
import ipaddress
import re
from pathlib import Path
from typing import Any, Iterable

REDACTED = "[REDACTED]"

# -- keys ---------------------------------------------------------------------

_USER_KEYS = {"userid", "uid", "user", "username", "email", "sub"}
_SECRET_PARTS = {"password", "passwd", "pwd", "secret", "secrets", "credential",
                 "credentials", "authorization", "cookie", "cookies"}
_SECRET_PAIRS = {"apikey", "privatekey", "accesskey", "secretkey"}
_SECRET_LAST = {"token", "session", "sessionid"}

_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_SPLIT = re.compile(r"[_\-. ]+")


def _parts(key: str) -> list:
    return [p.lower() for p in _SPLIT.split(_CAMEL.sub("_", key)) if p]


def is_secret_key(key: str) -> bool:
    """P5: word parts of the key decide, so max_tokens/session_count/secretary stay."""
    parts = _parts(str(key))
    if not parts:
        return False
    if any(p in _SECRET_PARTS for p in parts):
        return True
    if any(p in _SECRET_PAIRS for p in parts):
        return True
    if any(a + b in _SECRET_PAIRS for a, b in zip(parts, parts[1:])):
        return True
    return parts[-1] in _SECRET_LAST


def is_user_key(key: str) -> bool:
    return str(key).lower().replace("_", "").replace("-", "") in _USER_KEYS


# -- text patterns (P6) ---------------------------------------------------------

_B = r"(?<![A-Za-z0-9_-])"            # token start
_E = r"(?![A-Za-z0-9_-])"             # token end
_PATTERNS = [
    # (regex, group to redact)
    (re.compile(_B + r"(eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+)"), 1),
    (re.compile(_B + r"(o2oi_[A-Za-z0-9_-]{3,})" + _E), 1),
    (re.compile(_B + r"(sk-[A-Za-z0-9_-]{17,})" + _E), 1),
    (re.compile(_B + r"(ghp_[A-Za-z0-9]{16,})" + _E), 1),
    (re.compile(_B + r"(xox[abposr]-[A-Za-z0-9-]{5,})" + _E), 1),
    (re.compile(r"(://[^/\s:@]+:)([^/\s@]+)(@)"), 2),
]
# F41 (owner review 2026-12-17): auth schemes are case-insensitive (RFC 9110), so `bearer x`
# must go too. Exact `Bearer`/`Basic` keep the P6 rule (>= 8); other spellings and `token`
# only when the value looks like a credential, so prose like "basic configuration" stays.
_SCHEME = re.compile(r"(?i)(?<![A-Za-z0-9_-])(bearer|basic|token)(\s+)([A-Za-z0-9._~+/=-]{8,})")
# Header style `Authorization: <scheme> <value>` (the key rules only knew `k=v` and JSON).
_HEADER = re.compile(r"(?i)(?<![A-Za-z0-9_-])((?:proxy-)?authorization|x-api-key|api-key|"
                     r"x-auth-token|x-access-token)(\s*:\s*)((?:bearer|basic|token|digest|negotiate|"
                     r"apikey|key|hmac)\s+)?([^\s,;\"']+)")


def _scheme_sub(m: re.Match) -> str:
    scheme, value = m.group(1), m.group(3)
    looks = len(value) >= 20 or any(c.isdigit() or c in "+/=._~-" for c in value)
    if scheme in ("Bearer", "Basic") or looks:
        return _replace_group(m, 3)
    return m.group(0)

_KV = re.compile(r"(?<![A-Za-z0-9_.-])([A-Za-z0-9_.-]+)(=)([^\s&;,\"']+)")
_JSON_KV = re.compile(r"\"([^\"\\]+)\"(\s*:\s*)\"((?:[^\"\\]|\\.)*)\"")

_EMAIL = re.compile(r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*"
                    r"\.[A-Za-z]{2,}(?![A-Za-z0-9-])")
_IPV4 = re.compile(r"(?<![\w.])\d{1,3}(?:\.\d{1,3}){3}(?![\w.])")
_IPV6 = re.compile(r"(?<![\w:.])(?:[0-9A-Fa-f]{0,4}:){2,7}[0-9A-Fa-f]{0,4}(?![\w:])")

_PATH_END = r"(?=[\\/\s\"']|$)"
_HOMES = [                            # Windows first: "C:/Users/x" also contains "/Users/x"
    re.compile(r"(?<![\w/.\\~-])[A-Za-z]:[\\/]Users[\\/][^/\\\s\"']+" + _PATH_END),
    re.compile(r"(?<![\w/.\\~-])/home/[^/\\\s\"']+" + _PATH_END),
    re.compile(r"(?<![\w/.\\~-])/Users/[^/\\\s\"']+" + _PATH_END),
]


def _home_pattern():
    try:
        home = str(Path.home())
    except (RuntimeError, KeyError, OSError):      # no home directory known
        return None
    if len(home) <= 1:
        return None
    return re.compile(r"(?<![\w/.\\~-])" + re.escape(home) + _PATH_END)


def _ipv4(m: re.Match) -> str:
    try:
        ip = ipaddress.IPv4Address(m.group(0))
    except ValueError:
        return m.group(0)
    return str(ipaddress.IPv4Network(f"{ip}/24", strict=False).network_address)


def _ipv6(m: re.Match) -> str:
    try:
        ip = ipaddress.IPv6Address(m.group(0))
    except ValueError:
        return m.group(0)
    return ipaddress.IPv6Network(f"{ip}/48", strict=False).network_address.compressed


class Anonymizer:
    """Salted pseudonyms, truncated IPs, ``~`` for home paths, redacted secrets."""

    def __init__(self, salt: str, secret_values: Iterable[str] = ()):
        self._salt = str(salt).encode()
        values = {str(v) for v in secret_values if v and len(str(v)) >= 8}
        self._values = sorted(values, key=len, reverse=True)
        self._home = _home_pattern()

    def pseudonym(self, value: Any) -> str:
        return "u_" + hmac.new(self._salt, str(value).encode(), hashlib.sha256).hexdigest()[:16]

    # -- public ------------------------------------------------------------------
    def apply(self, obj: Any) -> Any:
        if isinstance(obj, str):
            return self.text(obj)
        if isinstance(obj, dict):
            out = {}
            for k, v in obj.items():
                if is_secret_key(k):
                    out[k] = REDACTED
                elif is_user_key(k) and v is not None and not isinstance(v, (dict, list, tuple)):
                    out[k] = self.pseudonym(v)
                else:
                    out[k] = self.apply(v)
            return out
        if isinstance(obj, (list, tuple)):
            return [self.apply(v) for v in obj]
        return obj

    def text(self, s: str) -> str:
        if not s:
            return s
        s = self._secrets(s)
        for rx in ([self._home] if self._home else []) + _HOMES:
            s = rx.sub("~", s)
        s = _EMAIL.sub(lambda m: self.pseudonym(m.group(0)), s)
        s = _IPV4.sub(_ipv4, s)
        if ":" in s:
            s = _IPV6.sub(_ipv6, s)
        return s

    def secrets(self, s: str) -> str:
        """Only the secret rules (key, pattern, value): for the terminal (D10)."""
        return self._secrets(s) if s else s

    # -- secrets -----------------------------------------------------------------
    def _secrets(self, s: str) -> str:
        if ":" in s:
            s = _HEADER.sub(lambda m: _replace_group(m, 4), s)    # scheme stays readable
        s = _SCHEME.sub(_scheme_sub, s)
        for rx, group in _PATTERNS:
            s = rx.sub(lambda m, g=group: _replace_group(m, g), s)
        if "=" in s:
            s = _KV.sub(lambda m: m.group(1) + m.group(2) + REDACTED
                        if is_secret_key(m.group(1)) else m.group(0), s)
        if '"' in s:
            s = _JSON_KV.sub(lambda m: f'"{m.group(1)}"{m.group(2)}"{REDACTED}"'
                             if is_secret_key(m.group(1)) else m.group(0), s)
        for v in self._values:
            if v in s:
                s = s.replace(v, REDACTED)
        return s


def _replace_group(m: re.Match, group: int) -> str:
    start, end = m.span(group)
    base = m.start(0)
    whole = m.group(0)
    return whole[:start - base] + REDACTED + whole[end - base:]
