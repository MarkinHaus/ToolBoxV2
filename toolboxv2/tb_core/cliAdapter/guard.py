"""One check for all tools and jobs: rights, confirmation, secrets."""
from __future__ import annotations

import re

from ..lang import T
from . import ToolError, load, names

_WORDS = {"secret", "key", "token", "password", "salt"}
_CMD_WORDS = {"secret", "key", "token", "rotate", "rekey"}
_KNOWN = {("data", "export"), ("manifest", "show")}
MASK = "•••"


def _parts(name):
    return [p for p in re.split(r"[^a-z0-9]+", re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", str(name)).lower()) if p]


def is_secret(name) -> bool:
    from toolboxv2.tb_logger.anonymize import is_secret_key
    parts = _parts(name)
    return is_secret_key(name) or bool(_WORDS & set(parts)) or ("access", "code") in zip(parts, parts[1:])


def terminal_only(argv) -> bool:
    """True if the output of `tb <argv>` holds, or by its name may hold, a secret."""
    words = [a for a in argv if not a.startswith("-")]
    if not words:
        return False
    if words[0] in names():
        try:
            if set(words[1:2]) & load(words[0]).secret_output:
                return True
        except ToolError:
            pass
    if "-c" in argv:
        i = list(argv).index("-c")
        words = list(argv)[i + 2:i + 3]
        return any(set(_parts(w)) & _CMD_WORDS for w in words)
    if tuple(words[:2]) in _KNOWN:
        return True
    if words[:2] == ["manifest", "get"]:
        return any(map(is_secret, words[2:3]))
    return any(set(_parts(w)) & _CMD_WORDS for w in words[:2])


def _check(field, value):
    name = field["dest"]
    if value in (None, ""):
        if field.get("required"):
            raise ToolError(T("{0} fehlt", name))
        return
    if field.get("choices") and value not in field["choices"]:
        raise ToolError(T("{0}: erlaubt sind {1}", name, ', '.join(field['choices'])))
    if field.get("kind") in ("int", "float"):
        try:
            float(value) if field["kind"] == "float" else int(value)
        except (TypeError, ValueError):
            raise ToolError(T("{0}: Zahl erwartet", name)) from None


def run(tool, path, key, row_id, values, *, admin, confirm=None):
    """The only way an action runs: rights, typed word, row and fields first, then the tool."""
    action = next((a for a in tool.actions(tuple(path)) if a.key == key), None)
    if action is None:
        raise ToolError(T("Die Taste {0!r} gibt es hier nicht", key))
    if action.needs_row and row_id is None:
        raise ToolError(T("{0}: keine Zeile gewählt", action.label))
    if action.admin and not admin:
        raise ToolError(T("{0}: dafür brauchst du Admin-Rechte", action.label))
    if action.confirm is not None:
        want = action.confirm.replace("{id}", str(row_id))
        if confirm != want:
            raise ToolError(T("{0}: zur Bestätigung eintippen: {1}", action.label, want))
    for f in action.fields:
        _check(f, values.get(f["dest"]))
    return action.run(tuple(path), row_id, **values)
